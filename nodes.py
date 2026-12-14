"""Unified ComfyUI Video Super-Resolution node supporting FlashVSR+ and NVIDIA RTX VSR.

Backends:
- ``flashvsr_plus`` *(default)*: FlashVSR+ streaming diffusion VSR (Turbo + Wavelet
  Color-Fix + Triton block-sparse attention with automatic SDPA fallback).
- ``nvidia_vfx_highbitrate_ultra``: Official NVIDIA RTX Video Super Resolution
  (``HIGHBITRATE_ULTRA``) via zero-copy DLPack on GPU.
- ``nvidia_vfx_ultra``: Official NVIDIA RTX Video Super Resolution (``ULTRA``).
- ``lanczos``: Fast deterministic Lanczos/bicubic PyTorch fallback.

Designed to work seamlessly with ``VHS_LoadVideo`` + ``VHS_BatchManager`` +
``VHS_VideoCombine`` so arbitrarily long videos upscale piecemeal without OOM
while preserving original audio losslessly.
"""

from __future__ import annotations

import gc
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import comfy.model_management as model_management
except Exception:  # pragma: no cover - standalone import outside ComfyUI
    model_management = None

logger = logging.getLogger("ComfyUI-CineVSR")

BACKENDS = [
    "flashvsr_plus",
    "nvidia_vfx_highbitrate_ultra",
    "nvidia_vfx_ultra",
    "lanczos",
]

# Cached FlashVSR+ pipeline across VHS_BatchManager batches so weights load once per scene
_FLASHVSR_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _ensure_nvvfx_importable() -> None:
    try:
        import nvvfx  # noqa: F401
        return
    except ImportError:
        pass
    for cand in (
        os.environ.get("CINEVSR_NVVFX_PYDEPS"),
        os.environ.get("CINEMATRIX_NVVFX_PYDEPS"),
        "/wrk/genai/vsr/pydeps",
    ):
        if cand and os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
            try:
                import nvvfx  # noqa: F401
                return
            except ImportError:
                continue


def _resolve_flashvsr_dir() -> Path:
    candidates = [
        os.environ.get("CINEVSR_FLASHVSR_DIR"),
        os.environ.get("CINEMATRIX_FLASHVSR_DIR"),
        "/wrk/genai/vsr/FlashVSR_Plus",
        str(Path(__file__).resolve().parent / "FlashVSR_Plus"),
    ]
    for cand in candidates:
        if cand and os.path.isdir(cand):
            return Path(cand)
    raise FileNotFoundError(
        "FlashVSR_Plus directory not found. Clone OpenImagingLab/FlashVSR_Plus and set "
        "CINEVSR_FLASHVSR_DIR (or place it at /wrk/genai/vsr/FlashVSR_Plus)."
    )


def _ensure_flashvsr_on_path(repo_dir: Path) -> None:
    paths = [str(repo_dir), str(repo_dir / "operators" / "flashvsr_attn")]
    for p in reversed(paths):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _compute_flashvsr_dims(in_w: int, in_h: int, scale: int) -> Tuple[int, int]:
    """Exact scale rounded to nearest multiple of 128 (required by FlashVSR+)."""
    out_w = max(128, ((in_w * scale + 64) // 128) * 128)
    out_h = max(128, ((in_h * scale + 64) // 128) * 128)
    return out_w, out_h


def _clear_flashvsr_cache() -> None:
    _FLASHVSR_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model_management is not None:
        model_management.soft_empty_cache()


def _run_nvvfx_batch(
    images: torch.Tensor,
    *,
    quality_name: str,
    scale: int,
) -> torch.Tensor:
    _ensure_nvvfx_importable()
    from nvvfx import VideoSuperRes

    b, in_h, in_w, _ = images.shape
    out_w = in_w * scale
    out_h = in_h * scale
    quality = getattr(VideoSuperRes.QualityLevel, quality_name)

    vsr = VideoSuperRes(quality=quality)
    vsr.output_width = out_w
    vsr.output_height = out_h
    vsr.load()

    outputs = []
    try:
        for i in range(b):
            frame = (
                images[i]
                .to(device="cuda", dtype=torch.float32)
                .clamp_(0.0, 1.0)
                .permute(2, 0, 1)
                .contiguous()
            )
            res = vsr.run(frame)
            out = (
                torch.from_dlpack(res.image)
                .clone()
                .clamp_(0.0, 1.0)
                .permute(1, 2, 0)
                .contiguous()
                .cpu()
            )
            outputs.append(out)
    finally:
        vsr.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.stack(outputs, dim=0)


def _run_flashvsr_plus_batch(
    images: torch.Tensor,
    *,
    scale: int,
    mode: str,
    color_fix: bool,
    attn_kernel: str,
    decode_every: int,
    cache_offload_mode: str,
    seed: int,
    unload_after: bool,
) -> torch.Tensor:
    repo_dir = _resolve_flashvsr_dir()
    _ensure_flashvsr_on_path(repo_dir)

    from inference import InferenceRequest, build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    b, in_h, in_w, _ = images.shape
    out_w, out_h = _compute_flashvsr_dims(in_w, in_h, scale)

    # Free ComfyUI's other cached models before loading FlashVSR+ if not already warm
    cache_key = (mode, attn_kernel, bool(color_fix), int(decode_every), cache_offload_mode, int(seed))
    if cache_key not in _FLASHVSR_CACHE:
        _clear_flashvsr_cache()
        if model_management is not None:
            model_management.unload_all_models()
            model_management.soft_empty_cache()

    def _get_or_build(kernel: str):
        key = (mode, kernel, bool(color_fix), int(decode_every), cache_offload_mode, int(seed))
        pipe = _FLASHVSR_CACHE.get(key)
        if pipe is None:
            _FLASHVSR_CACHE.clear()
            cfg = stream_config_for_mode(
                mode,
                device="cuda:0",
                seed=int(seed),
                decode_every=str(int(decode_every)),
                tiny_decoder_mode="auto",
                tiny_decoder_channels_last=True,
                cache_offload_mode=cache_offload_mode,
                attn_kernel=kernel,
                hardware_profile="auto",
                color_correction=bool(color_fix),
            )
            paths = model_paths_for_mode(repo_dir, mode, None)
            pipe = build_inference_pipeline(cfg, paths)
            _FLASHVSR_CACHE[key] = pipe
        return pipe

    with tempfile.TemporaryDirectory(prefix="cinevsr_fvp_") as td:
        in_mp4 = Path(td) / "in.mp4"
        out_mp4 = Path(td) / "out.mp4"

        # Encode batch cleanly with ffmpeg (near-lossless CRF 10) for FlashVSR+ streaming reader
        enc_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{in_w}x{in_h}", "-r", "24",
            "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p",
            str(in_mp4),
        ]
        proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(b):
                frame_u8 = (
                    images[i].clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
                )
                proc.stdin.write(frame_u8.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Failed to write temporary input video for FlashVSR+")

        req = InferenceRequest(
            input_path=str(in_mp4),
            output_path=out_mp4,
            height=out_h,
            width=out_w,
            max_frames=None,
        )

        try:
            pipe = _get_or_build(attn_kernel)
            pipe.infer(req, video_preset="veryfast")
        except Exception as exc:
            if attn_kernel != "sdpa":
                logger.warning(
                    "[CineVSR] FlashVSR+ kernel '%s' failed (%s); retrying with 'sdpa'",
                    attn_kernel,
                    exc,
                )
                _clear_flashvsr_cache()
                pipe = _get_or_build("sdpa")
                pipe.infer(req, video_preset="veryfast")
            else:
                raise

        # Read upscaled frames back as [B, out_H, out_W, 3] float32 [0..1]
        cap = cv2.VideoCapture(str(out_mp4))
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(rgb).float().div_(255.0))
        finally:
            cap.release()

    if unload_after:
        _clear_flashvsr_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not frames:
        raise RuntimeError("FlashVSR+ produced 0 output frames")

    # Preserve exact input batch length (FlashVSR+ pads/trims by <=4 frames on temporal boundary)
    while len(frames) < b:
        frames.append(frames[-1].clone())
    if len(frames) > b:
        frames = frames[:b]

    return torch.stack(frames, dim=0)


def _run_lanczos_batch(images: torch.Tensor, *, scale: int) -> torch.Tensor:
    _, in_h, in_w, _ = images.shape
    out_h, out_w = in_h * scale, in_w * scale
    x = images.permute(0, 3, 1, 2).contiguous()
    y = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True)
    return y.clamp_(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu()


class CineVSRUpscale:
    """Unified Video Super-Resolution node (FlashVSR+ / NVIDIA RTX VSR / Lanczos)."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "backend": (BACKENDS, {"default": "flashvsr_plus"}),
                "scale": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "mode": (["turbo", "base", "v1"], {"default": "turbo"}),
                "color_fix": ("BOOLEAN", {"default": True}),
                "attn_kernel": (
                    ["triton_block_sparse", "auto", "sdpa", "block_sparse"],
                    {"default": "triton_block_sparse"},
                ),
                "decode_every": ("INT", {"default": 16, "min": 4, "max": 128, "step": 4}),
                "cache_offload_mode": (["auto", "never", "always"], {"default": "auto"}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
                "unload_after": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "upscale"
    CATEGORY = "video/upscaling"

    def upscale(
        self,
        images: torch.Tensor,
        backend: str = "flashvsr_plus",
        scale: int = 2,
        mode: str = "turbo",
        color_fix: bool = True,
        attn_kernel: str = "triton_block_sparse",
        decode_every: int = 16,
        cache_offload_mode: str = "auto",
        seed: int = 1,
        unload_after: bool = False,
    ) -> Tuple[torch.Tensor]:
        if scale <= 1:
            return (images,)

        if backend == "flashvsr_plus":
            out = _run_flashvsr_plus_batch(
                images,
                scale=scale,
                mode=mode,
                color_fix=color_fix,
                attn_kernel=attn_kernel,
                decode_every=decode_every,
                cache_offload_mode=cache_offload_mode,
                seed=seed,
                unload_after=unload_after,
            )
        elif backend == "nvidia_vfx_highbitrate_ultra":
            out = _run_nvvfx_batch(images, quality_name="HIGHBITRATE_ULTRA", scale=scale)
        elif backend == "nvidia_vfx_ultra":
            out = _run_nvvfx_batch(images, quality_name="ULTRA", scale=scale)
        elif backend == "lanczos":
            out = _run_lanczos_batch(images, scale=scale)
        else:
            raise ValueError(f"Unsupported CineVSR backend: {backend}")

        return (out,)


NODE_CLASS_MAPPINGS = {
    "CineVSRUpscale": CineVSRUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CineVSRUpscale": "CineVSR Video Super-Resolution",
}
