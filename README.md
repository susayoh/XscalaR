# XscalaR

AI image upscaler workstation for Windows. Built with Electron, React, TypeScript, Vite, and Tailwind CSS — styled in a warm charcoal, editorial FrameTrace-Pro palette.

Supports **two local GPU engines** side-by-side in a unified model picker:
- **ONNX Runtime + DirectML** (`onnxruntime-node` + `sharp`): Runs modern OpenModelDB models (`RealPLKSR`, `DAT2`) on AMD, Intel, and NVIDIA DirectX 12 GPUs — with automatic CPU fallback if DirectML initialization fails.
- **Real-ESRGAN NCNN/Vulkan**: Runs classic `realesrgan-ncnn-vulkan` models on AMD, NVIDIA, and Intel GPUs with zero Python or CUDA required.

> Engine binaries and model weights are **never** committed to this repository. ONNX models download automatically on first use (or from **Settings**) into `userData/models/onnx/`, verified by size and SHA-256.

## Screenshots

| Main Workstation (Before/After Slider) | Circular 5x Loupe Magnifier | Side-by-Side (Synced Zoom/Pan) |
| --- | --- | --- |
| ![XscalaR workstation with before/after slider](docs/screenshot-main.png) | ![XscalaR 5x loupe magnifier over split](docs/screenshot-loupe.png) | ![XscalaR side-by-side comparison](docs/screenshot-side-by-side.png) |

## Features (v1)

- **Automatic Engine Detection & In-App Download**: Automatically searches `userData/engine`, `./engine/`, system `PATH`, `Downloads`, and common drive-root `realesrgan-ncnn-vulkan-*` folders on first run. Still lets you override manually or click **Download engine** in Settings to fetch the official Windows release zip directly into `userData/engine` with progress and cancel support.
- **Zero-Internal-Tiling Overlapped Engine & Quality Mode**: Keeps each cropped tile `≤` the exe `-t` size (default `crop=tile=256`, `64px` overlap, `-j 1:1:1`) so `realesrgan-ncnn-vulkan.exe` **never** slices crops into un-feathered internal sub-tiles (eliminating hard `128×128` boundary jumps and dark/blurry patches on AMD RDNA2 GPUs). Runs tiles in directory batch mode so model weights load once per job (~`1.2 s`/tile on RX 6500 XT), then cosine-feather-blends every seam. **Quality Mode** adds `TTA (-x)` and optional **Shifted Pass 2** (offset grid blended 50/50). Verifies every tile exists, is non-zero, matches exact `crop × scale` dimensions, isn't near-black/grey, and emits no `vkAllocateMemory`/`vkQueueSubmit` errors (even on exit `0`). Failed tiles retry individually halving `256 → 128 → 64 → 32`, preserving `manifest.json` + temp tiles for **Resume failed tiles** if exhausted. Persists last successful tile size per GPU/model. Post-stitch **Laplacian variance & overlap disagreement audit** reruns blurry/divergent tiles with TTA, restitches, and rechecks.
- **Dedicated Settings View (`Ctrl+,`)**: Configure engine path, default model/scale/format, **post-downscale (`4x → 2x`)**, **JPG quality (`50–100%`)**, tile presets (`Auto`, `64`, `100`, `128`, `200`, `256`, `512`), thread count (`-j`), **Quality Mode**, overlapped tiling (`64/96/128px`), **Shifted Pass 2**, TTA (`-x`), saved GPU/model tile sizes, output folder, naming templates, skip-existing behavior, and UI density (`Comfortable` / `Compact`). All settings persist automatically to `userData/settings.json`.
- **Live Progress, ETA & Per-Item Cancel**: Parses Real-ESRGAN NCNN stderr progress percentages, computes live ETA, and lets you cancel individual queued/running items without aborting the entire queue (or **Cancel All** via `Esc`).
- **Instant Before/After Compare Viewer & Loupe**: Clean circular center-handle slider (no arrows — dragging elsewhere pans the image), `←` / `→` keyboard nudge (`Shift` for 10% steps), **Side-by-side** mode rendering before/after at identical displayed height with synced GPU-composited zoom & pan, `Fit` by default, double-click zoom centered on the cursor (double-click again to return to `Fit`), native `100%` zoom, solid charcoal `#141311` background (checkerboard only when the image actually contains transparency), and a preloaded canvas-backed circular **`2x–8x` Loupe magnifier** (default `5x`, **`Z`** to toggle, **`Esc`** to close, `cursor-none` with zero crosshair, crisp `B`/`A` labels, `<10ms` instant) with matching before/after split inside the lens in both Slider and Side-by-side modes.
- **Persistent Queue**: Drag-and-drop rows to reorder, remove individual items, **Remove done**, and automatically persist/restore queue state across restarts (`userData/queue.json`).
- **Output Naming Templates & Skip Existing**: Customize filenames with `{name}`, `{scale}`, `{model}`, `{format}` / `{ext}` (default `{name}_x{scale}_{model}`), with live preview and optional skip-existing toggle.
- **Recent Jobs Panel**: Browse past runs with completion counts and click **Re-open** to reload a batch into the queue and preview.
- **Portable Windows Build**: Packaged via `electron-builder --win portable`.

## Setup

### 1. Install dependencies

```powershell
npm install
npm run build
npm start
```

### Windows Note: If Electron Install Scripts Are Blocked

Some Windows environments block npm lifecycle scripts or fail inside Electron's default installer, leaving `node_modules/electron/dist/electron.exe` missing.

**Automatic helper (included):** XscalaR ships `scripts/ensure-electron.js` wired to `postinstall`. If you skipped scripts during `npm install`, run:

```powershell
npm run setup:electron
```

It checks your local Electron cache first (falling back to downloading the matching release zip from GitHub), extracts it into `node_modules/electron/dist`, and writes `node_modules/electron/path.txt`.

**Manual fix:**
1. Check the installed Electron version in `node_modules/electron/package.json` (e.g. `33.4.11`).
2. Download `electron-v<version>-win32-x64.zip` from https://github.com/electron/electron/releases (or grab it from `%LOCALAPPDATA%\electron\Cache`).
3. Extract the zip contents into `node_modules/electron/dist/`.
4. Create `node_modules/electron/path.txt` containing the single line:
   ```text
   electron.exe
   ```
5. Verify `node_modules/electron/dist/electron.exe` exists, then run `npm start`.

### 2. Configure Real-ESRGAN Engine

On first launch, XscalaR automatically checks common locations for `realesrgan-ncnn-vulkan.exe`. If none is found, open **Settings** (`Ctrl+,`) and pick one of:
- **Download engine**: Downloads `realesrgan-ncnn-vulkan-20220424-windows.zip` (`v0.2.5.0`) into `userData/engine` and configures the path automatically.
- **Auto-detect**: Re-scans `userData/engine`, `./engine/`, `PATH`, `Downloads`, and drive roots.
- **Browse exe…**: Point manually to your `realesrgan-ncnn-vulkan.exe` (keep the `models/` folder in the same directory).

### 3. ONNX Models (DirectML / CPU)

ONNX models require Windows 10/11 with a **DirectX 12-compatible GPU driver** (AMD, Intel, or NVIDIA) for DirectML acceleration; if DirectML session creation fails, XscalaR automatically falls back to CPU and logs which provider actually ran.

Models download on first use (or via **Settings → ONNX Models**) with resume support, progress bar, cancel, and size/SHA-256 verification into:

```text
%APPDATA%\xscalar\models\onnx\
```

| Model | Arch | Scale / Precision | Size | License | Source |
| --- | --- | --- | --- | --- | --- |
| **4x PurePhoto RealPLKSR** *(default ONNX)* | RealPLKSR | 4x fp32 (opset 17) | ~29.9 MB | CC-BY-SA-4.0 | `huggingworld/onnx-image-models` (Hugging Face) |
| **4x UltraSharpV2 Lite** | RealPLKSR | 4x fp32 (opset 17) | ~29.9 MB | **CC-BY-NC-SA-4.0** (Non-commercial) | `Kim2091/UltraSharpV2` (Hugging Face) |
| **4x UltraSharpV2** | DAT2 | 4x fp32 (opset 17) | ~51.8 MB | **CC-BY-NC-SA-4.0** (Non-commercial) | `Kim2091/UltraSharpV2` (Hugging Face) |
| **4x Nomos2 HQ DAT2** | DAT2 | 4x fp32 | ~52.9 MB | CC-BY-4.0 | `Phhofm/models` (GitHub Release) |

- **Alpha handling (ONNX):** Alpha channels are **passed through** — RGB is upscaled by the ONNX model, any non-opaque alpha plane is resized separately with `sharp` Lanczos3, and then rejoined onto the output. Opaque images output RGB directly.
- **FP32 default & FP16 gate:** Built-in ONNX models are fp32 only. FP16 DAT2/SR graphs are gated behind an explicit **Allow FP16 ONNX** warning toggle in Settings because fp16 can produce `NaN`/drift; all outputs are checked for non-finite values before writing.
- **Custom `.onnx` models:** Open **Settings → ONNX Models → Add custom .onnx model…**, pick your file, select scale (`2x`/`3x`/`4x`), and it is copied and SHA-256 indexed inside `userData/models/onnx/`.
- **Presets & retries:** **Quality** sets `tile 256 / overlap 32px`; **Fast** sets `tile 384 / overlap 16px`. On DirectML OOM or invalid/black output, failed tiles automatically retry at half tile size (`512 → 256 → 128 → 64`) before failing and preserving completed tiles for resume.

### 4. Face & Eye Restore (GFPGAN v1.4 / CodeFormer)

Enable **Protect / restore faces** in **Quick Preset** (works both globally under **All images** and per image under **This image**) or in **Settings → Face & Eye Restore** to run a dedicated face/eye restoration post-pass after **either** NCNN or ONNX upscaling. Models download on demand into `%APPDATA%\xscalar\models\face\` with SHA-256 verification:

| Model | Role | Size | License | Source |
| --- | --- | --- | --- | --- |
| **YuNet (`2023mar`)** | 5-point landmark face detector & alignment | ~227 KB | MIT | `opencv/opencv_zoo` (GitHub) |
| **GFPGAN v1.4** *(default)* | Natural eyes, skin & portrait restoration | ~324.5 MB | Apache-2.0 | `facefusion/models-3.0.0` (HF) |
| **CodeFormer** | Fidelity-tunable restoration (`w`: `0` max restore → `1` max original) | ~359.5 MB | **S-Lab-1.0** (Non-commercial) | `facefusion/models-3.0.0` (HF) |

- Detected faces are similarity-aligned to the canonical `512×512` FFHQ template, restored on DirectML (CPU fallback if unavailable), checked for `NaN`/black output, and cosine-feather-blended back with the **Strength** slider (`0–100%`). Images with no detected faces are left untouched.

## Usage

- Drag images or folders into the window, click **Open images** / **Open folder**, press `Ctrl+O`, or paste an image from the clipboard with `Ctrl+V`.
- Choose model (`realesrgan-x4plus` for photos, `realesrnet-x4plus` for smoother faithful detail, `realesrgan-x4plus-anime` for anime/illustrations), scale (`2x`/`3x`/`4x`), format (`png`/`jpg`/`webp`), and optional tile size (try `128`–`256` on lower-VRAM GPUs).
- Click **Upscale All** (`Ctrl+Enter`) to process the queue sequentially. Hover any item to cancel or remove it individually; **Cancel All** (`Esc`) stops the queue.
- Click a finished item to compare before/after with the slider or side-by-side mode, check output dimensions/file sizes, copy the output path, or open it in Explorer.

### Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` | Open images |
| `Ctrl+Enter` | Upscale queue |
| `Ctrl+V` | Paste image from clipboard |
| `Ctrl+,` | Toggle Settings view |
| `←` / `→` | Nudge before/after slider by 2% (`Shift` = 10%) |
| `Z` | Toggle instant circular loupe magnifier (`2x–8x`) |
| `Double-click` | Zoom in centered on cursor / return to Fit |
| `Esc` | Close loupe / Settings, or cancel running queue |

## Development

```powershell
npm run dev             # Vite renderer only (no Electron bridge)
npm run setup:electron  # Ensure Electron binary is extracted on Windows
npm run typecheck       # Type-check renderer and Electron main
npm test                # Run Vitest unit tests
npm run build           # Build renderer + Electron main
npm run dist            # Build portable Windows exe via electron-builder
```

## Credits & License

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al. (BSD-3-Clause). NCNN/Vulkan port based on Tencent ncnn.
- [ONNX Runtime](https://onnxruntime.ai/) (`onnxruntime-node`, MIT) with DirectML execution provider, and [sharp](https://sharp.pixelplumbing.com/) (Apache-2.0) for image decode/encode.
- ONNX models (downloaded on demand, never bundled): `4xPurePhoto-RealPLSKR` (CC-BY-SA-4.0, mirrored by `huggingworld/onnx-image-models`), `4x-UltraSharpV2` & `4x-UltraSharpV2_Lite` by Kim2091 (CC-BY-NC-SA-4.0, non-commercial), `4xNomos2_hq_dat2` by Phhofm (CC-BY-4.0).
- Face restoration models (downloaded on demand, never bundled): YuNet (`opencv/opencv_zoo`, MIT), GFPGAN v1.4 (Apache-2.0, `facefusion/models-3.0.0`), CodeFormer (S-Lab-1.0, non-commercial, `facefusion/models-3.0.0`).
- XscalaR: MIT License. Model binaries and the NCNN executable are **not** bundled in this repository.
