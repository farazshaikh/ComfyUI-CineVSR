"""Unified ComfyUI Video Super-Resolution node supporting FlashVSR+ and NVIDIA RTX VSR.

Backends:
- ``flashvsr_plus`` *(default)*: FlashVSR+ streaming diffusion VSR (Turbo + Wavelet
  Color-Fix + Triton block-sparse attention with automatic SDPA fallback).
- ``nvidia_vfx_highbitrate_ultra``: Official NVIDIA RTX Video Super Resolution
  (``HIGHBITRATE_ULTRA``) via zero-copy DLPack on GPU.
- ``nvidia_vfx_ultra``: Official NVIDIA RTX Video Super Resolution (``ULTRA``).
- ``lanczos``: Fast deterministic Lanczos fallback.

Supports TWO modes in one unified node:
1. **OOM-proof streaming ``video_path`` mode** (single ComfyUI prompt, <1 GB RAM
   even for multi-hour videos): processes in bounded ``chunk_frames`` pieces with
   ``decode_every`` streaming, concats losslessly, preserves original audio
   (``-c:a copy``), and saves directly to ComfyUI's output directory.
2. **Standard ``IMAGE`` batch mode** for custom ComfyUI graphs.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import torch
import torch.nn.functional as F

try:
    import comfy.model_management as model_management
    import folder_paths
except Exception:  # pragma: no cover - standalone import outside ComfyUI
    model_management = None
    folder_paths = None

logger = logging.getLogger("ComfyUI-CineVSR")

BACKENDS = [
    "flashvsr_plus",
    "nvidia_vfx_highbitrate_ultra",
    "nvidia_vfx_ultra",
    "lanczos",
]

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
    for p in reversed([str(repo_dir), str(repo_dir / "operators" / "flashvsr_attn")]):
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


def _resolve_input_video(video_path: str) -> Path:
    p = Path(video_path)
    if p.is_file():
        return p
    if folder_paths is not None:
        in_dir = Path(folder_paths.get_input_directory())
        cand = in_dir / video_path
        if cand.is_file():
            return cand
        cand_base = in_dir / p.name
        if cand_base.is_file():
            return cand_base
    raise FileNotFoundError(f"Input video not found: {video_path}")


def _probe_video(video_path: Path) -> Tuple[int, int, float, int]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json",
            str(video_path),
        ],
        text=True,
    )
    stream = json.loads(out)["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    fr = str(stream.get("r_frame_rate", "24/1"))
    if "/" in fr:
        num, den = fr.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(fr)
    nbf = stream.get("nb_frames")
    frames = int(nbf) if (nbf and str(nbf).isdigit()) else 0
    return w, h, fps, frames


def _get_flashvsr_pipeline(
    *,
    mode: str,
    attn_kernel: str,
    color_fix: bool,
    decode_every: str,
    cache_offload_mode: str,
    seed: int,
):
    repo_dir = _resolve_flashvsr_dir()
    _ensure_flashvsr_on_path(repo_dir)
    from inference import build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    # On 32GB+ GPUs, Turbo fits completely in VRAM with zero CPU KV offload
    effective_offload = cache_offload_mode
    if effective_offload == "auto" and mode == "turbo" and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gib >= 30.0:
            effective_offload = "never"

    key = (mode, attn_kernel, bool(color_fix), str(decode_every), effective_offload, int(seed))
    pipe = _FLASHVSR_CACHE.get(key)
    if pipe is None:
        _clear_flashvsr_cache()
        if model_management is not None:
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        cfg = stream_config_for_mode(
            mode,
            device="cuda:0",
            seed=int(seed),
            decode_every=str(decode_every),
            tiny_decoder_mode="serial" if str(decode_every) == "auto" else "auto",
            tiny_decoder_channels_last=True,
            cache_offload_mode=effective_offload,
            attn_kernel=attn_kernel,
            hardware_profile="auto",
            color_correction=bool(color_fix),
        )
        paths = model_paths_for_mode(repo_dir, mode, None)
        pipe = build_inference_pipeline(cfg, paths)
        _FLASHVSR_CACHE[key] = pipe
    return pipe


def _upscale_video_flashvsr_plus(
    src_path: Path,
    dst_path: Path,
    *,
    scale: int,
    mode: str,
    color_fix: bool,
    attn_kernel: str,
    decode_every: int,
    cache_offload_mode: str,
    chunk_frames: int,
    seed: int,
    crf: int,
    unload_after: bool,
) -> None:
    repo_dir = _resolve_flashvsr_dir()
    _ensure_flashvsr_on_path(repo_dir)
    from inference import InferenceRequest

    try:
        from inference.fast import infer_fast
        has_fast = True
    except ImportError:
        infer_fast = None
        has_fast = False

    in_w, in_h, fps, _ = _probe_video(src_path)
    out_w, out_h = _compute_flashvsr_dims(in_w, in_h, scale)

    if has_fast and infer_fast is not None:
        # Fast PR #3 path: zero temp MP4s, resident CUDA buffers, GPU bicubic,
        # Triton wavelet color-fix, and direct pipe into NVENC with lossless audio copy.
        import numpy as np

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {src_path}")

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-i", str(src_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(dst_path),
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        used_kernel = attn_kernel

        try:
            while True:
                buf = []
                for _ in range(max(16, int(chunk_frames))):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if not buf:
                    break
                chunk_rgb8 = np.stack(buf, axis=0)
                req = InferenceRequest(
                    input_path=str(src_path),
                    output_path=None,
                    height=out_h,
                    width=out_w,
                    fps=fps,
                )
                try:
                    pipe = _get_flashvsr_pipeline(
                        mode=mode,
                        attn_kernel=used_kernel,
                        color_fix=color_fix,
                        decode_every="auto",
                        cache_offload_mode=cache_offload_mode,
                        seed=seed,
                    )
                    res = infer_fast(
                        pipe,
                        req,
                        rgb8=chunk_rgb8,
                        tensor_resize=True,
                        triton_wavelet=bool(color_fix),
                        resident_budget_gib=8.0,
                    )
                except Exception as exc:
                    if used_kernel != "sdpa":
                        logger.warning("[CineVSR] Kernel '%s' failed (%s); falling back to 'sdpa'", used_kernel, exc)
                        used_kernel = "sdpa"
                        _clear_flashvsr_cache()
                        pipe = _get_flashvsr_pipeline(
                            mode=mode,
                            attn_kernel=used_kernel,
                            color_fix=color_fix,
                            decode_every="auto",
                            cache_offload_mode=cache_offload_mode,
                            seed=seed,
                        )
                        res = infer_fast(
                            pipe,
                            req,
                            rgb8=chunk_rgb8,
                            tensor_resize=True,
                            triton_wavelet=bool(color_fix),
                            resident_budget_gib=8.0,
                        )
                    else:
                        raise

                proc.stdin.write(np.ascontiguousarray(res.frames_rgb8).tobytes())
                del chunk_rgb8, res
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            cap.release()
            proc.stdin.close()
            ret = proc.wait()

        if ret != 0:
            raise RuntimeError(f"ffmpeg nvenc failed (rc={ret})")
        if unload_after:
            _clear_flashvsr_cache()
        return

    # Fallback path for stock FlashVSR_Plus without PR #3 inference.fast
    chunk_s = max(2.0, float(chunk_frames) / max(fps, 1.0))

    with tempfile.TemporaryDirectory(prefix="cinevsr_stream_") as td:
        tdir = Path(td)
        chunk_pattern = str(tdir / "in_%04d.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(src_path),
                "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p",
                "-force_key_frames", f"expr:gte(t,n_forced*{chunk_s:.3f})",
                "-f", "segment", "-segment_time", f"{chunk_s:.3f}", "-reset_timestamps", "1",
                chunk_pattern,
            ],
            check=True,
        )
        in_chunks = sorted(tdir.glob("in_*.mp4"))
        if not in_chunks:
            raise RuntimeError(f"Failed to segment input video {src_path}")

        used_kernel = attn_kernel
        out_chunks: List[Path] = []
        for idx, c_in in enumerate(in_chunks):
            c_out = tdir / f"out_{idx:04d}.mp4"
            req = InferenceRequest(
                input_path=str(c_in),
                output_path=c_out,
                height=out_h,
                width=out_w,
                max_frames=None,
            )
            try:
                pipe = _get_flashvsr_pipeline(
                    mode=mode,
                    attn_kernel=used_kernel,
                    color_fix=color_fix,
                    decode_every=str(decode_every),
                    cache_offload_mode=cache_offload_mode,
                    seed=seed,
                )
                pipe.infer(req, video_preset="fast")
            except Exception as exc:
                if used_kernel != "sdpa":
                    logger.warning("[CineVSR] Kernel '%s' failed (%s); falling back to 'sdpa'", used_kernel, exc)
                    used_kernel = "sdpa"
                    _clear_flashvsr_cache()
                    pipe = _get_flashvsr_pipeline(
                        mode=mode,
                        attn_kernel=used_kernel,
                        color_fix=color_fix,
                        decode_every=str(decode_every),
                        cache_offload_mode=cache_offload_mode,
                        seed=seed,
                    )
                    pipe.infer(req, video_preset="fast")
                else:
                    raise

            out_chunks.append(c_out)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        concat_list = tdir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in out_chunks) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-i", str(src_path),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "copy",
                "-movflags", "+faststart",
                str(dst_path),
            ],
            check=True,
        )

    if unload_after:
        _clear_flashvsr_cache()


def _upscale_video_nvvfx(
    src_path: Path,
    dst_path: Path,
    *,
    quality_name: str,
    scale: int,
    crf: int,
) -> None:
    _ensure_nvvfx_importable()
    from nvvfx import VideoSuperRes

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src_path}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    out_w, out_h = in_w * scale, in_h * scale

    quality = getattr(VideoSuperRes.QualityLevel, quality_name)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-i", str(src_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(dst_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    vsr = VideoSuperRes(quality=quality)
    vsr.output_width = out_w
    vsr.output_height = out_h
    vsr.load()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inp = (
                torch.from_numpy(rgb)
                .to(device="cuda", dtype=torch.float32)
                .permute(2, 0, 1)
                .contiguous()
                / 255.0
            )
            res = vsr.run(inp)
            out_u8 = (
                torch.from_dlpack(res.image)
                .clone()
                .clamp_(0.0, 1.0)
                .mul_(255.0)
                .byte()
                .permute(1, 2, 0)
                .contiguous()
                .cpu()
                .numpy()
            )
            proc.stdin.write(out_u8.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        ret = proc.wait()
        vsr.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if ret != 0:
        raise RuntimeError(f"ffmpeg nvenc failed (rc={ret})")


def _upscale_video_lanczos(src_path: Path, dst_path: Path, *, scale: int, crf: int) -> None:
    in_w, in_h, _, _ = _probe_video(src_path)
    out_w, out_h = in_w * scale, in_h * scale
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src_path),
            "-vf", f"scale={out_w}:{out_h}:flags=lanczos",
            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(dst_path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(src_path),
                "-vf", f"scale={out_w}:{out_h}:flags=lanczos",
                "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(dst_path),
            ],
            check=True,
        )


def _run_nvvfx_batch(images: torch.Tensor, *, quality_name: str, scale: int) -> torch.Tensor:
    _ensure_nvvfx_importable()
    from nvvfx import VideoSuperRes

    b, in_h, in_w, _ = images.shape
    vsr = VideoSuperRes(quality=getattr(VideoSuperRes.QualityLevel, quality_name))
    vsr.output_width = in_w * scale
    vsr.output_height = in_h * scale
    vsr.load()
    outputs = []
    try:
        for i in range(b):
            frame = images[i].to(device="cuda", dtype=torch.float32).clamp_(0.0, 1.0).permute(2, 0, 1).contiguous()
            out = torch.from_dlpack(vsr.run(frame).image).clone().clamp_(0.0, 1.0).permute(1, 2, 0).contiguous().cpu()
            outputs.append(out)
    finally:
        vsr.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.stack(outputs, dim=0)


def _run_lanczos_batch(images: torch.Tensor, *, scale: int) -> torch.Tensor:
    _, in_h, in_w, _ = images.shape
    x = images.permute(0, 3, 1, 2).contiguous()
    y = F.interpolate(x, size=(in_h * scale, in_w * scale), mode="bicubic", align_corners=False, antialias=True)
    return y.clamp_(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu()


class CineVSRUpscale:
    """Unified Video Super-Resolution node (FlashVSR+ / NVIDIA RTX VSR / Lanczos).

    Pass ``video_path`` for OOM-proof single-prompt streaming video upscaling (with
    lossless audio copy and ComfyUI output registration), OR connect ``images``
    for standard in-graph tensor upscaling.
    """

    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "backend": (BACKENDS, {"default": "flashvsr_plus"}),
                "scale": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1}),
            },
            "optional": {
                "video_path": ("STRING", {"default": ""}),
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "cinevsr"}),
                "mode": (["turbo", "base", "v1"], {"default": "turbo"}),
                "color_fix": ("BOOLEAN", {"default": True}),
                "attn_kernel": (
                    ["triton_block_sparse", "auto", "sdpa", "block_sparse"],
                    {"default": "triton_block_sparse"},
                ),
                "decode_every": ("INT", {"default": 16, "min": 4, "max": 128, "step": 4}),
                "chunk_frames": ("INT", {"default": 128, "min": 16, "max": 512, "step": 16}),
                "cache_offload_mode": (["auto", "never", "always"], {"default": "auto"}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
                "crf": ("INT", {"default": 18, "min": 10, "max": 32, "step": 1}),
                "unload_after": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "output_video_path")
    FUNCTION = "upscale"
    CATEGORY = "video/upscaling"

    def upscale(
        self,
        backend: str = "flashvsr_plus",
        scale: int = 2,
        video_path: str = "",
        images: Optional[torch.Tensor] = None,
        filename_prefix: str = "cinevsr",
        mode: str = "turbo",
        color_fix: bool = True,
        attn_kernel: str = "triton_block_sparse",
        decode_every: int = 16,
        chunk_frames: int = 128,
        cache_offload_mode: str = "auto",
        seed: int = 1,
        crf: int = 18,
        unload_after: bool = False,
    ) -> Dict[str, Any]:
        if video_path and video_path.strip():
            src = _resolve_input_video(video_path.strip())
            out_dir = Path(folder_paths.get_output_directory()) if folder_paths is not None else src.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_prefix = Path(filename_prefix or "cinevsr").name
            out_name = f"{safe_prefix}_00001-audio.mp4"
            dst = out_dir / out_name

            if backend == "flashvsr_plus":
                _upscale_video_flashvsr_plus(
                    src,
                    dst,
                    scale=scale,
                    mode=mode,
                    color_fix=color_fix,
                    attn_kernel=attn_kernel,
                    decode_every=decode_every,
                    cache_offload_mode=cache_offload_mode,
                    chunk_frames=chunk_frames,
                    seed=seed,
                    crf=crf,
                    unload_after=unload_after,
                )
            elif backend == "nvidia_vfx_highbitrate_ultra":
                _upscale_video_nvvfx(src, dst, quality_name="HIGHBITRATE_ULTRA", scale=scale, crf=crf)
            elif backend == "nvidia_vfx_ultra":
                _upscale_video_nvvfx(src, dst, quality_name="ULTRA", scale=scale, crf=crf)
            elif backend == "lanczos":
                _upscale_video_lanczos(src, dst, scale=scale, crf=crf)
            else:
                raise ValueError(f"Unsupported CineVSR backend: {backend}")

            dummy = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
            return {
                "ui": {
                    "videos": [
                        {
                            "filename": out_name,
                            "subfolder": "",
                            "type": "output",
                            "format": "video/h264-mp4",
                        }
                    ]
                },
                "result": (dummy, str(dst)),
            }

        if images is None:
            raise ValueError("CineVSRUpscale requires either 'video_path' or 'images'.")
        if scale <= 1:
            return {"result": (images, "")}

        if backend == "nvidia_vfx_highbitrate_ultra":
            out = _run_nvvfx_batch(images, quality_name="HIGHBITRATE_ULTRA", scale=scale)
        elif backend == "nvidia_vfx_ultra":
            out = _run_nvvfx_batch(images, quality_name="ULTRA", scale=scale)
        elif backend == "lanczos":
            out = _run_lanczos_batch(images, scale=scale)
        elif backend == "flashvsr_plus":
            with tempfile.TemporaryDirectory(prefix="cinevsr_img_") as td:
                in_mp4 = Path(td) / "in.mp4"
                out_mp4 = Path(td) / "out.mp4"
                b, in_h, in_w, _ = images.shape
                proc = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-vcodec", "rawvideo",
                        "-pix_fmt", "rgb24", "-s", f"{in_w}x{in_h}", "-r", "24",
                        "-i", "-",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p",
                        str(in_mp4),
                    ],
                    stdin=subprocess.PIPE,
                )
                assert proc.stdin is not None
                for i in range(b):
                    proc.stdin.write(images[i].clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy().tobytes())
                proc.stdin.close()
                proc.wait()
                _upscale_video_flashvsr_plus(
                    in_mp4, out_mp4,
                    scale=scale, mode=mode, color_fix=color_fix, attn_kernel=attn_kernel,
                    decode_every=decode_every, cache_offload_mode=cache_offload_mode,
                    chunk_frames=chunk_frames, seed=seed, crf=crf, unload_after=unload_after,
                )
                cap = cv2.VideoCapture(str(out_mp4))
                frames = []
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames.append(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().div_(255.0))
                cap.release()
                while len(frames) < b:
                    frames.append(frames[-1].clone())
                out = torch.stack(frames[:b], dim=0)
        else:
            raise ValueError(f"Unsupported CineVSR backend: {backend}")

        return {"result": (out, "")}


NODE_CLASS_MAPPINGS = {
    "CineVSRUpscale": CineVSRUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CineVSRUpscale": "CineVSR Video Super-Resolution",
}
