# XscalaR

AI image upscaler workstation for Windows. Electron + React + TypeScript + Vite + Tailwind, UI styled after FrameTrace-Pro (warm charcoal, terracotta accent, Plus Jakarta Sans / IBM Plex Mono).

Powered by [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) NCNN/Vulkan — runs on AMD/NVIDIA/Intel GPUs, no CUDA or Python needed.

## Setup

1. Download the portable Windows executable zip from Real-ESRGAN releases (`realesrgan-ncnn-vulkan-*-windows.zip`) and extract it. It contains `realesrgan-ncnn-vulkan.exe` plus a `models/` folder — keep them together.
2. Install and run XscalaR:
   ```
   npm install
   npm run build
   npm start
   ```
3. On first run, click **Select exe…** (right panel) and point it at `realesrgan-ncnn-vulkan.exe`. The path is saved in app settings, never committed.

## Usage

- Drag images or folders into the window, **Open images/folder**, Ctrl+O, or paste an image with Ctrl+V.
- Pick model (`realesrgan-x4plus` for photos, `realesrnet-x4plus` for less hallucinated detail, `realesrgan-x4plus-anime` for anime), scale 2x/3x/4x, format png/jpg/webp, optional tile size (lower it, e.g. 128–256, on low-VRAM GPUs), and output folder (default: next to the input, named `<name>_x<scale>.<format>`).
- **Upscale All** (Ctrl+Enter) processes the queue sequentially; **Cancel** (Esc) kills the running job. Per-item errors don't stop the queue.
- Click a finished item for the before/after slider (drag), side-by-side toggle, zoom, dimensions/sizes, copy output path, or show in Explorer.
- Recent job runs are persisted locally.

## Development

```
npm run dev        # Vite renderer only (no Electron bridge)
npm run typecheck
npm test           # engine arg-building / queue unit tests
npm run build      # renderer + Electron main
npm run dist       # portable Windows exe via electron-builder
```

## Credits & license

- Real-ESRGAN by Xintao Wang et al., BSD-3-Clause. NCNN/Vulkan port based on Tencent ncnn.
- XscalaR itself: MIT. Model binaries and the NCNN exe are **not** included in this repo; download them from the Real-ESRGAN releases page.
