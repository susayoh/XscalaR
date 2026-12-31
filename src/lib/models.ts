export type EngineKind = 'ncnn' | 'onnx';
export type OnnxProvider = 'dml' | 'cpu';

export interface ModelSpec {
  id: string;
  displayName: string;
  engine: EngineKind;
  scale: 2 | 3 | 4;
  architecture: string;
  license: string;
  nonCommercial?: boolean;
  description: string;
  precision?: 'fp32' | 'fp16';
  opset?: number;
  inputName?: string;
  outputName?: string;
  fileName?: string;
  downloadUrl?: string;
  sourceLabel?: string;
  expectedBytes?: number;
  sha256?: string;
  isCustom?: boolean;
  customPath?: string;
  slowWarning?: string;
}

export const ONNX_TILE_OPTIONS = [128, 192, 256, 384, 512] as const;
export const ONNX_OVERLAP_OPTIONS = [16, 32, 48, 64] as const;
export const ONNX_PRESETS = {
  quality: { tileSize: 256, overlap: 32 },
  fast: { tileSize: 384, overlap: 16 },
} as const;

export const DEFAULT_ONNX_MODEL_ID = '4xPurePhoto-RealPLSKR';

export const NCNN_MODELS: readonly ModelSpec[] = [
  {
    id: 'realesrgan-x4plus',
    displayName: 'Real-ESRGAN x4+ (Photo)',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'BSD-3-Clause',
    description: 'General photos & sharp textures',
    precision: 'fp16',
  },
  {
    id: 'ultramix-balanced-4x',
    displayName: 'UltraMix Balanced 4x',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'Balanced sharpness & natural detail (non-commercial)',
    precision: 'fp16',
  },
  {
    id: 'high-fidelity-4x',
    displayName: 'High Fidelity 4x',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'HFA2k — smooth textures, paintings & illustrations',
    precision: 'fp16',
  },
  {
    id: 'remacri-4x',
    displayName: 'Remacri 4x',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'Natural photo detail & sharpness (non-commercial)',
    precision: 'fp16',
  },
  {
    id: 'ultrasharp-4x',
    displayName: 'UltraSharp 4x',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'Maximum sharpness, can over-sharpen (non-commercial)',
    precision: 'fp16',
  },
  {
    id: '4xNomos8kSC',
    displayName: '4x Nomos8kSC',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-4.0',
    description: 'Photo model for JPEG compression & slight blur (CC BY 4.0)',
    precision: 'fp16',
  },
  {
    id: '4xLSDIRplusC',
    displayName: '4x LSDIRplusC',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'CC-BY-4.0',
    description: 'Photo restoration for compression artifacts (CC BY 4.0)',
    precision: 'fp16',
  },
  {
    id: 'realesrnet-x4plus',
    displayName: 'Real-ESRNet x4+ (Faithful)',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet',
    license: 'BSD-3-Clause',
    description: 'Smoother, less hallucinated detail',
    precision: 'fp16',
  },
  {
    id: 'realesrgan-x4plus-anime',
    displayName: 'Real-ESRGAN x4+ Anime',
    engine: 'ncnn',
    scale: 4,
    architecture: 'RRDBNet-Anime',
    license: 'BSD-3-Clause',
    description: 'Anime, line art & illustrations',
    precision: 'fp16',
  },
] as const;

export const ONNX_MODELS: readonly ModelSpec[] = [
  {
    id: '4xPurePhoto-RealPLSKR',
    displayName: '4x PurePhoto RealPLKSR',
    engine: 'onnx',
    scale: 4,
    architecture: 'RealPLKSR',
    license: 'CC-BY-SA-4.0',
    description: 'Portrait/photo specialist — default ONNX pick (hair, skin, natural texture)',
    precision: 'fp32',
    opset: 17,
    inputName: 'image',
    outputName: 'output',
    fileName: '4xPurePhoto-RealPLSKR.onnx',
    downloadUrl: 'https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xPurePhoto-RealPLSKR.onnx',
    sourceLabel: 'huggingworld/onnx-image-models (HF)',
    expectedBytes: 29943222,
    sha256: 'c03da555c9c7ff58425fb9e6f812b7c23c40e06efc31c13145fab78e44b8aad8',
  },
  {
    id: '4x-UltraSharpV2_Lite',
    displayName: '4x UltraSharpV2 Lite',
    engine: 'onnx',
    scale: 4,
    architecture: 'RealPLKSR',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'Faster sharp detail variant of UltraSharpV2 (Non-commercial)',
    precision: 'fp32',
    opset: 17,
    inputName: 'input',
    outputName: 'output',
    fileName: '4x-UltraSharpV2_Lite_fp32_op17.onnx',
    downloadUrl: 'https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite_fp32_op17.onnx',
    sourceLabel: 'Kim2091/UltraSharpV2 (HF)',
    expectedBytes: 29911078,
    sha256: 'ba692ad6c7b59bdebbaa9951c9ef5295a6d69e7444f1c46824c3cafdaab067a8',
  },
  {
    id: '4x-UltraSharpV2',
    displayName: '4x UltraSharpV2',
    engine: 'onnx',
    scale: 4,
    architecture: 'DAT2',
    license: 'CC-BY-NC-SA-4.0',
    nonCommercial: true,
    description: 'High-detail transformer upscaler, slower & heavier VRAM (Non-commercial)',
    precision: 'fp32',
    opset: 17,
    inputName: 'input',
    outputName: 'output',
    fileName: '4x-UltraSharpV2_fp32_op17.onnx',
    downloadUrl: 'https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_fp32_op17.onnx',
    sourceLabel: 'Kim2091/UltraSharpV2 (HF)',
    expectedBytes: 51800517,
    sha256: '6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5',
    slowWarning: 'Very slow on 4GB GPUs (~2.5 min per 256×256 tile)',
  },
  {
    id: '4xNomos2_hq_dat2',
    displayName: '4x Nomos2 HQ DAT2',
    engine: 'onnx',
    scale: 4,
    architecture: 'DAT2',
    license: 'CC-BY-4.0',
    description: 'Clean, non-degraded high-fidelity photography transformer upscaler',
    precision: 'fp32',
    inputName: 'input',
    outputName: 'output',
    fileName: '4xNomos2_hq_dat2_fp32.onnx',
    downloadUrl: 'https://github.com/Phhofm/models/releases/download/4xNomos2_hq_dat2/4xNomos2_hq_dat2_fp32.onnx',
    sourceLabel: 'Phhofm/models (GitHub Release)',
    expectedBytes: 52855546,
    slowWarning: 'Very slow on 4GB GPUs (~2.5 min per 256×256 tile)',
  },
] as const;

export const BUILTIN_MODELS: readonly ModelSpec[] = [...NCNN_MODELS, ...ONNX_MODELS];

export type ModelGuideCategory = 'photo' | 'compressed' | 'anime' | 'heavy';
export type ModelGuideSpeed = 'fast' | 'balanced' | 'slow';

export interface ModelGuideEntry {
  modelId: string;
  category: ModelGuideCategory;
  bestFor: string;
  summary: string;
  watchOut?: string;
  speed: ModelGuideSpeed;
  recommended?: boolean;
}

export const MODEL_GUIDE: readonly ModelGuideEntry[] = [
  {
    modelId: '4xPurePhoto-RealPLSKR',
    category: 'photo',
    bestFor: 'Portraits & everyday photos',
    summary: 'Best all-round ONNX pick. Natural skin, hair, and fabric without harsh halos.',
    speed: 'fast',
    recommended: true,
  },
  {
    modelId: '4x-UltraSharpV2_Lite',
    category: 'photo',
    bestFor: 'Crisp detail & textures',
    summary: 'Fast sharp variant of UltraSharpV2 — great for architecture, nature, and product shots.',
    watchOut: 'Non-commercial license (NC).',
    speed: 'fast',
    recommended: true,
  },
  {
    modelId: 'realesrgan-x4plus',
    category: 'photo',
    bestFor: 'General photos (NCNN)',
    summary: 'Reliable classic upscaler with strong texture recovery and broad hardware support.',
    speed: 'fast',
    recommended: true,
  },
  {
    modelId: 'remacri-4x',
    category: 'photo',
    bestFor: 'Natural crisp photography',
    summary: 'Balances sharpness and realism well without looking overly synthetic.',
    watchOut: 'Non-commercial license (NC).',
    speed: 'balanced',
  },
  {
    modelId: 'ultramix-balanced-4x',
    category: 'photo',
    bestFor: 'Balanced photo & web graphics',
    summary: 'Middle ground between smooth natural detail and extra edge punch.',
    watchOut: 'Non-commercial license (NC).',
    speed: 'balanced',
  },
  {
    modelId: 'high-fidelity-4x',
    category: 'photo',
    bestFor: 'Soft textures & paintings',
    summary: 'Keeps smooth gradients, skin, and painted strokes cleaner with less artificial sharpening.',
    watchOut: 'Non-commercial license (NC).',
    speed: 'balanced',
  },
  {
    modelId: 'ultrasharp-4x',
    category: 'photo',
    bestFor: 'Maximum NCNN sharpness',
    summary: 'Pushes crisp edges very hard — useful for soft scans or distant subjects.',
    watchOut: 'Can over-sharpen skin or introduce ringing. Non-commercial (NC).',
    speed: 'balanced',
  },
  {
    modelId: 'realesrnet-x4plus',
    category: 'photo',
    bestFor: 'Faithful, minimal hallucination',
    summary: 'Stays closer to the original pixels with smoother, less invented texture.',
    watchOut: 'Looks softer than Real-ESRGAN x4+.',
    speed: 'fast',
  },
  {
    modelId: '4xNomos8kSC',
    category: 'compressed',
    bestFor: 'Old JPEGs & slight blur',
    summary: 'Cleans compression artifacts and mild blur on saved web photos and old camera shots.',
    speed: 'fast',
    recommended: true,
  },
  {
    modelId: '4xLSDIRplusC',
    category: 'compressed',
    bestFor: 'Heavily compressed photos',
    summary: 'Stronger restoration model built for blocky social-media or messaging-app images.',
    speed: 'balanced',
  },
  {
    modelId: 'realesrgan-x4plus-anime',
    category: 'anime',
    bestFor: 'Anime, line art & cartoons',
    summary: 'Keeps flat colors clean and ink lines razor-sharp without noisy photo textures.',
    watchOut: 'Avoid on real-life photos (makes skin look painted).',
    speed: 'fast',
    recommended: true,
  },
  {
    modelId: '4x-UltraSharpV2',
    category: 'heavy',
    bestFor: 'Best possible detail (slow)',
    summary: 'Transformer model that recovers extraordinary fine detail on clean, important photos.',
    watchOut: 'Very slow on 4 GB GPUs (~2.5 min per 256×256 tile). Non-commercial (NC).',
    speed: 'slow',
  },
  {
    modelId: '4xNomos2_hq_dat2',
    category: 'heavy',
    bestFor: 'Clean HQ studio photography',
    summary: 'High-fidelity transformer model meant for already-clean, sharp source images.',
    watchOut: 'Very slow on 4 GB GPUs (~2.5 min per 256×256 tile).',
    speed: 'slow',
  },
] as const;

export function getModelGuideEntry(modelId: string): ModelGuideEntry | undefined {
  return MODEL_GUIDE.find((e) => e.modelId === modelId);
}

export function listAllModels(customModels: ModelSpec[] = []): ModelSpec[] {
  return [...BUILTIN_MODELS, ...customModels];
}

export function resolveModel(modelId: string, customModels: ModelSpec[] = []): ModelSpec | undefined {
  return listAllModels(customModels).find((m) => m.id === modelId);
}

export function engineForModel(modelId: string, customModels: ModelSpec[] = []): EngineKind {
  return resolveModel(modelId, customModels)?.engine ?? 'ncnn';
}

export function isLikelyFp16Model(spec: Pick<ModelSpec, 'id' | 'fileName' | 'precision'>): boolean {
  if (spec.precision === 'fp16') return true;
  return /fp16/i.test(spec.id) || /fp16/i.test(spec.fileName || '');
}

export function nextOnnxFallbackTileSize(currentTileSize: number): number | null {
  if (currentTileSize > 384) return 256;
  if (currentTileSize > 256) return 192;
  if (currentTileSize > 192) return 128;
  if (currentTileSize > 128) return 128;
  if (currentTileSize > 64) return 64;
  return null;
}

/** Converts HWC RGBA Uint8Array/Buffer [0..255] to NCHW Float32Array RGB [0..1]. */
export function rgbaToNchwFloat32(rgba: Uint8Array | Buffer, width: number, height: number): Float32Array {
  const area = width * height;
  const out = new Float32Array(3 * area);
  const gOff = area;
  const bOff = area * 2;
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    out[i] = rgba[p] / 255;
    out[gOff + i] = rgba[p + 1] / 255;
    out[bOff + i] = rgba[p + 2] / 255;
  }
  return out;
}

/** Converts NCHW Float32Array RGB [0..1] back to HWC RGBA Buffer [0..255], flagging any NaN/Infinity. */
export function nchwFloat32ToRgba(
  chw: Float32Array,
  width: number,
  height: number,
): { buffer: Buffer; hasNonFinite: boolean; nonFiniteCount: number } {
  const area = width * height;
  const gOff = area;
  const bOff = area * 2;
  const buffer = Buffer.alloc(area * 4);
  let nonFiniteCount = 0;

  for (let i = 0; i < area; i++) {
    const r = chw[i];
    const g = chw[gOff + i];
    const b = chw[bOff + i];
    const p = i * 4;

    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      nonFiniteCount++;
      buffer[p] = 0;
      buffer[p + 1] = 0;
      buffer[p + 2] = 0;
      buffer[p + 3] = 255;
      continue;
    }

    buffer[p] = r <= 0 ? 0 : r >= 1 ? 255 : Math.round(r * 255);
    buffer[p + 1] = g <= 0 ? 0 : g >= 1 ? 255 : Math.round(g * 255);
    buffer[p + 2] = b <= 0 ? 0 : b >= 1 ? 255 : Math.round(b * 255);
    buffer[p + 3] = 255;
  }

  return { buffer, hasNonFinite: nonFiniteCount > 0, nonFiniteCount };
}
