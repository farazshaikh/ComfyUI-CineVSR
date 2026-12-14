# ComfyUI-CineVSR

Unified ComfyUI Video Super-Resolution custom node (`CineVSRUpscale`) supporting:

- **`flashvsr_plus`** *(default)* — FlashVSR+ one-step diffusion streaming VSR (`turbo` / `base` / `v1`, wavelet color-fix, Triton block-sparse attention with SDPA fallback, incremental `--decode-every` OOM-safe streaming).
- **`nvidia_vfx_highbitrate_ultra`** — Official NVIDIA RTX Video Super Resolution (`HIGHBITRATE_ULTRA`, zero-copy DLPack on GPU).
- **`nvidia_vfx_ultra`** — Official NVIDIA RTX Video Super Resolution (`ULTRA`).
- **`lanczos`** — Deterministic antialias fallback.

Designed for `VHS_LoadVideo` + `VHS_BatchManager` + `VHS_VideoCombine` pipelines so arbitrarily long videos upscale piecemeal without OOM while preserving audio losslessly.

## Environment Variables (optional)

- `CINEVSR_FLASHVSR_DIR`: Path to `OpenImagingLab/FlashVSR_Plus` checkout (default: `/wrk/genai/vsr/FlashVSR_Plus` or `./FlashVSR_Plus`).
- `CINEVSR_NVVFX_PYDEPS`: Optional extra `sys.path` directory containing `nvidia-vfx` if not installed directly in the ComfyUI venv.
