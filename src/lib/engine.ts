import type { QualityScorecard } from './auto-mode';
import type { FaceRestoreModelId } from './face-restore';
import { clampPct, hasPostPolish, hasPreProcess } from './image-ops';
import { engineForModel, ONNX_PRESETS, resolveModel } from './models';
import type { EngineKind, ModelSpec, OnnxProvider } from './models';

export const MODELS = ['realesrgan-x4plus', 'ultramix-balanced-4x', 'high-fidelity-4x', 'remacri-4x', 'ultrasharp-4x', '4xNomos8kSC', '4xLSDIRplusC', 'realesrnet-x4plus', 'realesrgan-x4plus-anime'] as const;
export type Model = string;
export type Format = 'png' | 'jpg' | 'webp';
export type Density = 'comfortable' | 'compact';

/** Ensemble-ready target contract so multiple NCNN/ONNX models can be run and blended later. */
export interface ModelRunTarget {
  modelId: string;
  weight?: number;
}

export interface CropPreviewVariant {
  id: string;
  label?: string;
  model: Model;
  faceRestore: boolean;
  faceRestoreModel: FaceRestoreModelId;
  faceRestoreStrength: number;
  codeformerFidelity: number;
}

export function clampCropRect(
  x: number,
  y: number,
  size: number,
  imgWidth: number,
  imgHeight: number,
): { left: number; top: number; width: number; height: number } {
  const safeW = Math.max(1, Math.round(imgWidth));
  const safeH = Math.max(1, Math.round(imgHeight));
  const safeSize = Math.max(16, Math.round(size));
  const width = Math.min(safeW, safeSize);
  const height = Math.min(safeH, safeSize);
  const maxLeft = Math.max(0, safeW - width);
  const maxTop = Math.max(0, safeH - height);
  const left = Math.max(0, Math.min(maxLeft, Number.isFinite(x) ? Math.round(x) : Math.floor(maxLeft / 2)));
  const top = Math.max(0, Math.min(maxTop, Number.isFinite(y) ? Math.round(y) : Math.floor(maxTop / 2)));
  return { left, top, width, height };
}

export type ComparisonExportMode = 'slider' | 'sbs';

export interface ComparisonExportLayout {
  mode: ComparisonExportMode;
  width: number;
  height: number;
  headerHeight: number;
  gap: number;
  splitX: number;
  beforeRect: { x: number; y: number; w: number; h: number };
  afterRect: { x: number; y: number; w: number; h: number };
}

/**
 * Computes exact pixel dimensions and placements for exporting a Slider or Side-by-side
 * comparison image while capping maximum edge size so exports stay fast and crisp.
 */
export function computeComparisonExportLayout(params: {
  mode: ComparisonExportMode;
  beforeW: number;
  beforeH: number;
  afterW: number;
  afterH: number;
  splitPct: number;
  includeLabels?: boolean;
  maxDimension?: number;
}): ComparisonExportLayout {
  const bw = Math.max(1, params.beforeW);
  const bh = Math.max(1, params.beforeH);
  const aw = Math.max(1, params.afterW);
  const ah = Math.max(1, params.afterH);
  const maxDim = Math.max(256, params.maxDimension ?? 4096);
  const clampedSplit = Math.max(0, Math.min(100, Number.isFinite(params.splitPct) ? params.splitPct : 50));

  if (params.mode === 'slider') {
    const scale = Math.min(1, maxDim / Math.max(aw, ah));
    const width = Math.max(1, Math.round(aw * scale));
    const height = Math.max(1, Math.round(ah * scale));
    const rect = { x: 0, y: 0, w: width, h: height };
    return {
      mode: 'slider',
      width,
      height,
      headerHeight: 0,
      gap: 0,
      splitX: Math.round((clampedSplit / 100) * width),
      beforeRect: rect,
      afterRect: rect,
    };
  }

  // Side-by-side: match heights using after image height, keep proportional aspect ratios
  const bAspect = bw / bh;
  const aAspect = aw / ah;
  const baseH = ah;
  const rawBW = baseH * bAspect;
  const rawAW = baseH * aAspect;
  const rawGap = Math.max(16, Math.round(baseH * 0.015));
  const rawHeader = params.includeLabels !== false ? Math.max(48, Math.round(baseH * 0.048)) : 0;
  const rawTotalW = rawBW + rawGap + rawAW;
  const rawTotalH = rawHeader + baseH;
  const scale = Math.min(1, maxDim / Math.max(rawTotalW, rawTotalH));

  const outH = Math.max(1, Math.round(baseH * scale));
  const outBW = Math.max(1, Math.round(rawBW * scale));
  const outAW = Math.max(1, Math.round(rawAW * scale));
  const gap = Math.max(8, Math.round(rawGap * scale));
  const headerHeight = params.includeLabels !== false ? Math.max(40, Math.round(rawHeader * scale)) : 0;
  const width = outBW + gap + outAW;
  const height = headerHeight + outH;

  return {
    mode: 'sbs',
    width,
    height,
    headerHeight,
    gap,
    splitX: outBW,
    beforeRect: { x: 0, y: headerHeight, w: outBW, h: outH },
    afterRect: { x: outBW + gap, y: headerHeight, w: outAW, h: outH },
  };
}

export const DEFAULT_NAME_TEMPLATE = '{name}_x{scale}_{model}';
export const NAME_TEMPLATE_PRESETS = [
  '{name}_x{scale}_{model}',
  '{name}_x{scale}',
  '{name}_{model}_x{scale}',
  '{name}',
] as const;

export const TILE_PRESETS = [0, 64, 100, 128, 200, 256, 512] as const;
export const OVERLAP_PRESETS = [64, 96, 128] as const;
export const THREAD_PRESETS = ['1:1:1', '1:2:2', '2:2:2', '4:4:4'] as const;

export type UpscaleMode = 'fast' | 'quality' | 'auto' | 'custom';

export const FAST_MODE_PRESET = {
  tileSize: 256,
  tileOverlap: 32,
  threads: '1:1:1',
  tta: false,
  overlappedTiling: true,
  shiftedPass: false,
  qualityMode: false,
  ensembleEnabled: false,
  autoMode: false,
  onnxTileSize: ONNX_PRESETS.fast.tileSize,
  onnxOverlap: ONNX_PRESETS.fast.overlap,
} as const;

export const QUALITY_MODE_PRESET = {
  cropSize: 256,
  tileOverlap: 64,
  tileSize: 256,
  threads: '1:1:1',
  tta: true,
} as const;

export const UPSCALE_MODE_INFO: Record<
  Exclude<UpscaleMode, 'custom'>,
  { label: string; summary: string }
> = {
  fast: {
    label: 'Fast',
    summary: 'Quick single pass with smaller overlap and no TTA — best for speed and 4 GB GPUs.',
  },
  quality: {
    label: 'Quality',
    summary: 'Higher detail with deeper overlap and TTA (or smaller ONNX tiles) — slower.',
  },
  auto: {
    label: 'Auto',
    summary: 'Analyzes each image & faces, smart-blends two models, and scores the output.',
  },
};

export function getUpscaleModePatch(mode: Exclude<UpscaleMode, 'custom'>): JobConfigOverride {
  if (mode === 'auto') {
    return {
      autoMode: true,
      qualityMode: false,
      overlappedTiling: true,
      tileOverlap: FAST_MODE_PRESET.tileOverlap,
      tileSize: FAST_MODE_PRESET.tileSize,
      threads: FAST_MODE_PRESET.threads,
      tta: false,
      shiftedPass: false,
      ensembleEnabled: false,
      onnxTileSize: ONNX_PRESETS.fast.tileSize,
      onnxOverlap: ONNX_PRESETS.fast.overlap,
    };
  }
  if (mode === 'quality') {
    return {
      autoMode: false,
      qualityMode: true,
      overlappedTiling: true,
      tileOverlap: QUALITY_MODE_PRESET.tileOverlap,
      tileSize: QUALITY_MODE_PRESET.tileSize,
      threads: QUALITY_MODE_PRESET.threads,
      tta: QUALITY_MODE_PRESET.tta,
      shiftedPass: false,
      ensembleEnabled: false,
      onnxTileSize: ONNX_PRESETS.quality.tileSize,
      onnxOverlap: ONNX_PRESETS.quality.overlap,
    };
  }
  return {
    autoMode: false,
    qualityMode: false,
    overlappedTiling: FAST_MODE_PRESET.overlappedTiling,
    tileOverlap: FAST_MODE_PRESET.tileOverlap,
    tileSize: FAST_MODE_PRESET.tileSize,
    threads: FAST_MODE_PRESET.threads,
    tta: FAST_MODE_PRESET.tta,
    shiftedPass: FAST_MODE_PRESET.shiftedPass,
    ensembleEnabled: FAST_MODE_PRESET.ensembleEnabled,
    onnxTileSize: FAST_MODE_PRESET.onnxTileSize,
    onnxOverlap: FAST_MODE_PRESET.onnxOverlap,
  };
}

export function detectUpscaleMode(
  s: Pick<
    Settings,
    | 'autoMode'
    | 'qualityMode'
    | 'tta'
    | 'shiftedPass'
    | 'ensembleEnabled'
    | 'overlappedTiling'
    | 'tileOverlap'
    | 'onnxTileSize'
    | 'onnxOverlap'
  >,
  engine: EngineKind,
): UpscaleMode {
  if (s.autoMode) return 'auto';
  if (s.ensembleEnabled || s.shiftedPass) return 'custom';
  if (engine === 'onnx') {
    if (
      !s.qualityMode &&
      s.onnxTileSize === ONNX_PRESETS.fast.tileSize &&
      s.onnxOverlap === ONNX_PRESETS.fast.overlap
    ) {
      return 'fast';
    }
    if (
      s.qualityMode &&
      s.onnxTileSize === ONNX_PRESETS.quality.tileSize &&
      s.onnxOverlap === ONNX_PRESETS.quality.overlap
    ) {
      return 'quality';
    }
    return 'custom';
  }
  if (s.qualityMode) return 'quality';
  if (!s.tta && (!s.overlappedTiling || s.tileOverlap <= FAST_MODE_PRESET.tileOverlap)) {
    return 'fast';
  }
  return 'custom';
}

export interface Settings {
  exePath: string;
  model: Model;
  scale: 2 | 3 | 4;
  format: Format;
  outputDir: string;
  tileSize: number;
  nameTemplate: string;
  skipExisting: boolean;
  density: Density;
  postDownscale: boolean;
  jpgQuality: number;
  tta: boolean;
  threads: string;
  overlappedTiling: boolean;
  tileOverlap: number;
  qualityMode: boolean;
  shiftedPass: boolean;
  lastTileByGpuModel: Record<string, number>;
  onnxTileSize: number;
  onnxOverlap: number;
  onnxProvider: OnnxProvider;
  onnxAllowFp16: boolean;
  customOnnxModels: ModelSpec[];
  lastOnnxTileByProviderModel: Record<string, number>;
  faceRestore: boolean;
  faceRestoreModel: FaceRestoreModelId;
  faceRestoreStrength: number;
  codeformerFidelity: number;
  ensembleEnabled: boolean;
  ensembleSecondaryModel: Model;
  ensembleWeight: number;
  autoMode: boolean;
  notifyOnComplete: boolean;
  autoOpenOutputOnComplete: boolean;
  floatingProgressHud: boolean;
  taskbarProgress: boolean;
  systemTray: boolean;
  watchFolderPath: string;
  watchFolderEnabled: boolean;
  watchFolderAutoRun: boolean;
  preDenoise: number;
  preDeblock: boolean;
  preDeblur: number;
  postColorMatch: boolean;
  postSharpen: number;
  postGrain: number;
  customRecipes: RecipePreset[];
}

export interface RecipePreset {
  id: string;
  name: string;
  description: string;
  builtin?: boolean;
  patch: JobConfigOverride;
}

export const BUILTIN_RECIPES: readonly RecipePreset[] = [
  {
    id: 'builtin-portrait',
    name: 'Portrait',
    description: 'Natural skin, freckles & hair with PurePhoto, color match, and subtle grain (face restore off).',
    builtin: true,
    patch: {
      autoMode: false,
      qualityMode: false,
      tta: false,
      shiftedPass: false,
      ensembleEnabled: false,
      model: '4xPurePhoto-RealPLSKR',
      onnxTileSize: ONNX_PRESETS.fast.tileSize,
      onnxOverlap: ONNX_PRESETS.fast.overlap,
      faceRestore: false,
      faceRestoreModel: 'codeformer',
      faceRestoreStrength: 0.35,
      codeformerFidelity: 0.85,
      preDenoise: 0,
      preDeblock: false,
      preDeblur: 0,
      postColorMatch: true,
      postSharpen: 0,
      postGrain: 12,
    },
  },
  {
    id: 'builtin-photo-clean',
    name: 'Photo Clean',
    description: 'Light denoise before upscaling, color match, and crisp finish.',
    builtin: true,
    patch: {
      autoMode: false,
      qualityMode: false,
      tta: false,
      shiftedPass: false,
      ensembleEnabled: false,
      model: 'realesrgan-x4plus',
      overlappedTiling: true,
      tileOverlap: FAST_MODE_PRESET.tileOverlap,
      faceRestore: false,
      preDenoise: 25,
      preDeblock: false,
      preDeblur: 0,
      postColorMatch: true,
      postSharpen: 15,
      postGrain: 0,
    },
  },
  {
    id: 'builtin-old-jpeg',
    name: 'Old JPEG',
    description: 'De-blocks compressed JPEGs and reduces noise before restoring detail.',
    builtin: true,
    patch: {
      autoMode: false,
      qualityMode: false,
      tta: false,
      shiftedPass: false,
      ensembleEnabled: false,
      model: '4xNomos8kSC',
      overlappedTiling: true,
      tileOverlap: FAST_MODE_PRESET.tileOverlap,
      faceRestore: false,
      preDenoise: 30,
      preDeblock: true,
      preDeblur: 0,
      postColorMatch: true,
      postSharpen: 10,
      postGrain: 0,
    },
  },
  {
    id: 'builtin-anime',
    name: 'Anime',
    description: 'Sharp line art & clean flat colors without face restoration.',
    builtin: true,
    patch: {
      autoMode: false,
      qualityMode: false,
      tta: false,
      shiftedPass: false,
      ensembleEnabled: false,
      model: 'realesrgan-x4plus-anime',
      overlappedTiling: true,
      tileOverlap: FAST_MODE_PRESET.tileOverlap,
      scale: 4,
      postDownscale: false,
      faceRestore: false,
      preDenoise: 0,
      preDeblock: false,
      preDeblur: 0,
      postColorMatch: false,
      postSharpen: 0,
      postGrain: 0,
    },
  },
  {
    id: 'builtin-print-4x',
    name: 'Print 4x',
    description: 'Quality mode (TTA + 64px overlap), lossless PNG, color match & light sharpen.',
    builtin: true,
    patch: {
      autoMode: false,
      qualityMode: true,
      overlappedTiling: true,
      tileOverlap: QUALITY_MODE_PRESET.tileOverlap,
      tileSize: QUALITY_MODE_PRESET.tileSize,
      threads: QUALITY_MODE_PRESET.threads,
      tta: QUALITY_MODE_PRESET.tta,
      shiftedPass: false,
      ensembleEnabled: false,
      onnxTileSize: ONNX_PRESETS.quality.tileSize,
      onnxOverlap: ONNX_PRESETS.quality.overlap,
      scale: 4,
      postDownscale: false,
      format: 'png',
      postColorMatch: true,
      postSharpen: 10,
      postGrain: 0,
    },
  },
] as const;

export function createCustomRecipe(name: string, settings: Settings, id?: string): RecipePreset {
  const cleanName = name.trim().slice(0, 32) || 'My Recipe';
  return {
    id: id || `recipe-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: cleanName,
    description: `${settings.model} · ${effectiveScale(settings)}x · ${settings.format.toUpperCase()}`,
    builtin: false,
    patch: pickJobConfigOverride(settings),
  };
}

export function isRecipeActive(recipe: RecipePreset, settings: Settings): boolean {
  const entries = Object.entries(recipe.patch) as [keyof JobConfigOverride, unknown][];
  if (!entries.length) return false;
  return entries.every(([k, v]) => settings[k] === v);
}

export const DEFAULT_SETTINGS: Settings = {
  exePath: '',
  model: 'realesrgan-x4plus',
  scale: 4,
  format: 'png',
  outputDir: '',
  tileSize: 256,
  nameTemplate: DEFAULT_NAME_TEMPLATE,
  skipExisting: false,
  density: 'comfortable',
  postDownscale: false,
  jpgQuality: 92,
  tta: false,
  threads: '1:1:1',
  overlappedTiling: true,
  tileOverlap: 32,
  qualityMode: false,
  shiftedPass: false,
  lastTileByGpuModel: {},
  onnxTileSize: ONNX_PRESETS.fast.tileSize,
  onnxOverlap: ONNX_PRESETS.fast.overlap,
  onnxProvider: 'dml',
  onnxAllowFp16: false,
  customOnnxModels: [],
  lastOnnxTileByProviderModel: {},
  faceRestore: false,
  faceRestoreModel: 'gfpgan-1.4',
  faceRestoreStrength: 0.65,
  codeformerFidelity: 0.7,
  ensembleEnabled: false,
  ensembleSecondaryModel: 'realesrgan-x4plus',
  ensembleWeight: 0.5,
  autoMode: false,
  notifyOnComplete: true,
  autoOpenOutputOnComplete: false,
  floatingProgressHud: true,
  taskbarProgress: true,
  systemTray: true,
  watchFolderPath: '',
  watchFolderEnabled: false,
  watchFolderAutoRun: true,
  preDenoise: 0,
  preDeblock: false,
  preDeblur: 0,
  postColorMatch: false,
  postSharpen: 0,
  postGrain: 0,
  customRecipes: [],
};

export function parseGpuName(line: string): string | null {
  const m = line.match(/^\[\d+\s+([^\]]+)\]/);
  return m ? m[1].trim() : null;
}

export function gpuModelKey(gpuName: string, model: string): string {
  return `${gpuName.trim().toLowerCase()}::${model.trim().toLowerCase()}`;
}

export function resolveEffectiveTileSize(
  settings: Pick<Settings, 'tileSize' | 'model' | 'lastTileByGpuModel' | 'qualityMode'>,
  gpuName?: string | null,
): number {
  const base = settings.qualityMode ? QUALITY_MODE_PRESET.tileSize : settings.tileSize;
  if (!gpuName) return base;
  const key = gpuModelKey(gpuName, settings.model);
  const persisted = settings.lastTileByGpuModel?.[key];
  if (!persisted || !Number.isFinite(persisted) || persisted <= 0) return base;
  if (base === 0) return persisted;
  return Math.min(base, persisted);
}

export function normalizeThreads(threads?: string): string {
  const trimmed = (threads || '').trim();
  return /^\d+:\d+:\d+$/.test(trimmed) ? trimmed : DEFAULT_SETTINGS.threads;
}

export function clampOverlap(overlap: number): number {
  if (!Number.isFinite(overlap)) return DEFAULT_SETTINGS.tileOverlap;
  return Math.max(32, Math.min(128, Math.round(overlap)));
}

/** Keeps crop size <= tile size so realesrgan-ncnn-vulkan never performs un-feathered internal sub-tiling. */
export function resolveCropSizeForTile(tileSize: number, requestedOverlap: number): { cropSize: number; overlap: number } {
  const safeTile = tileSize > 0 ? Math.min(256, Math.max(64, Math.round(tileSize))) : 256;
  const maxOverlap = Math.max(32, Math.floor(safeTile / 2));
  const overlap = Math.min(clampOverlap(requestedOverlap), maxOverlap);
  return { cropSize: safeTile, overlap };
}

export interface TileSpec {
  col: number;
  row: number;
  x: number;
  y: number;
  width: number;
  height: number;
  overlapLeft: number;
  overlapTop: number;
  overlapRight: number;
  overlapBottom: number;
}

export function computeTileGrid(
  imgWidth: number,
  imgHeight: number,
  cropSize: number,
  overlap: number,
): TileSpec[] {
  const safeW = Math.max(1, Math.round(imgWidth));
  const safeH = Math.max(1, Math.round(imgHeight));
  const rawCrop = Math.max(64, Math.round(cropSize));
  const safeOverlap = Math.min(Math.max(0, Math.round(overlap)), Math.max(16, Math.floor(rawCrop / 2)));
  const safeCrop = rawCrop;

  if (safeW <= safeCrop && safeH <= safeCrop) {
    return [
      {
        col: 0,
        row: 0,
        x: 0,
        y: 0,
        width: safeW,
        height: safeH,
        overlapLeft: 0,
        overlapTop: 0,
        overlapRight: 0,
        overlapBottom: 0,
      },
    ];
  }

  const buildStarts = (total: number): number[] => {
    if (total <= safeCrop) return [0];
    const stride = safeCrop - safeOverlap;
    const starts: number[] = [];
    let pos = 0;
    while (pos + safeCrop < total) {
      starts.push(pos);
      pos += stride;
    }
    const last = Math.max(0, total - safeCrop);
    if (starts[starts.length - 1] !== last) starts.push(last);
    return starts;
  };

  const xs = buildStarts(safeW);
  const ys = buildStarts(safeH);
  const tiles: TileSpec[] = [];

  for (let row = 0; row < ys.length; row++) {
    const y = ys[row];
    const h = Math.min(safeCrop, safeH - y);
    const prevBottom = row > 0 ? ys[row - 1] + Math.min(safeCrop, safeH - ys[row - 1]) : 0;
    const nextTop = row < ys.length - 1 ? ys[row + 1] : y + h;
    for (let col = 0; col < xs.length; col++) {
      const x = xs[col];
      const w = Math.min(safeCrop, safeW - x);
      const prevRight = col > 0 ? xs[col - 1] + Math.min(safeCrop, safeW - xs[col - 1]) : 0;
      const nextLeft = col < xs.length - 1 ? xs[col + 1] : x + w;
      tiles.push({
        col,
        row,
        x,
        y,
        width: w,
        height: h,
        overlapLeft: col > 0 ? Math.max(0, prevRight - x) : 0,
        overlapTop: row > 0 ? Math.max(0, prevBottom - y) : 0,
        overlapRight: col < xs.length - 1 ? Math.max(0, x + w - nextLeft) : 0,
        overlapBottom: row < ys.length - 1 ? Math.max(0, y + h - nextTop) : 0,
      });
    }
  }

  return tiles;
}

export function computeShiftedTileGrid(
  imgWidth: number,
  imgHeight: number,
  cropSize: number,
  overlap: number,
): TileSpec[] {
  const safeW = Math.max(1, Math.round(imgWidth));
  const safeH = Math.max(1, Math.round(imgHeight));
  const rawCrop = Math.max(64, Math.round(cropSize));
  const safeOverlap = Math.min(Math.max(0, Math.round(overlap)), Math.max(16, Math.floor(rawCrop / 2)));
  const safeCrop = rawCrop;
  if (safeW <= safeCrop && safeH <= safeCrop) {
    return computeTileGrid(safeW, safeH, safeCrop, safeOverlap);
  }

  const stride = Math.max(32, safeCrop - safeOverlap);
  const buildShiftedStarts = (total: number): number[] => {
    if (total <= safeCrop) return [0];
    const starts = [0];
    let pos = Math.max(32, Math.floor(stride / 2));
    while (pos + safeCrop < total) {
      if (pos - starts[starts.length - 1] >= 32) starts.push(pos);
      pos += stride;
    }
    const last = Math.max(0, total - safeCrop);
    if (starts[starts.length - 1] !== last) starts.push(last);
    return starts;
  };

  const xs = buildShiftedStarts(safeW);
  const ys = buildShiftedStarts(safeH);
  const tiles: TileSpec[] = [];
  for (let row = 0; row < ys.length; row++) {
    const y = ys[row];
    const h = Math.min(safeCrop, safeH - y);
    const prevBottom = row > 0 ? ys[row - 1] + Math.min(safeCrop, safeH - ys[row - 1]) : 0;
    const nextTop = row < ys.length - 1 ? ys[row + 1] : y + h;
    for (let col = 0; col < xs.length; col++) {
      const x = xs[col];
      const w = Math.min(safeCrop, safeW - x);
      const prevRight = col > 0 ? xs[col - 1] + Math.min(safeCrop, safeW - xs[col - 1]) : 0;
      const nextLeft = col < xs.length - 1 ? xs[col + 1] : x + w;
      tiles.push({
        col,
        row,
        x,
        y,
        width: w,
        height: h,
        overlapLeft: col > 0 ? Math.max(0, prevRight - x) : 0,
        overlapTop: row > 0 ? Math.max(0, prevBottom - y) : 0,
        overlapRight: col < xs.length - 1 ? Math.max(0, x + w - nextLeft) : 0,
        overlapBottom: row < ys.length - 1 ? Math.max(0, y + h - nextTop) : 0,
      });
    }
  }
  return tiles;
}

export function laplacianVariance(
  pixels: Uint8Array | Buffer,
  width: number,
  height: number,
  format: 'rgba' | 'bgra' = 'rgba',
): number {
  if (width < 3 || height < 3) return 0;
  const step = Math.max(1, Math.floor(Math.sqrt((width * height) / 16384)));
  const lumaAt = (x: number, y: number) => {
    const o = (y * width + x) * 4;
    const r = format === 'bgra' ? pixels[o + 2] : pixels[o];
    const g = pixels[o + 1];
    const b = format === 'bgra' ? pixels[o] : pixels[o + 2];
    return 0.299 * r + 0.587 * g + 0.114 * b;
  };
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += step) {
    for (let x = 1; x < width - 1; x += step) {
      const lap = 4 * lumaAt(x, y) - lumaAt(x - 1, y) - lumaAt(x + 1, y) - lumaAt(x, y - 1) - lumaAt(x, y + 1);
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count <= 0) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

export function meanAbsLumaDiff(a: Uint8Array | Buffer, b: Uint8Array | Buffer, format: 'rgba' | 'bgra' = 'rgba'): number {
  const len = Math.min(Math.floor(a.length / 4), Math.floor(b.length / 4));
  if (len <= 0) return 0;
  const step = Math.max(1, Math.floor(len / 8192));
  let diffSum = 0;
  let samples = 0;
  for (let i = 0; i < len; i += step) {
    const o = i * 4;
    const la =
      format === 'bgra'
        ? 0.299 * a[o + 2] + 0.587 * a[o + 1] + 0.114 * a[o]
        : 0.299 * a[o] + 0.587 * a[o + 1] + 0.114 * a[o + 2];
    const lb =
      format === 'bgra'
        ? 0.299 * b[o + 2] + 0.587 * b[o + 1] + 0.114 * b[o]
        : 0.299 * b[o] + 0.587 * b[o + 1] + 0.114 * b[o + 2];
    diffSum += Math.abs(la - lb);
    samples++;
  }
  return diffSum / Math.max(1, samples);
}

function median(values: number[]): number {
  if (!values.length) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export interface TileAuditMetric {
  index: number;
  col: number;
  row: number;
  inLapVar: number;
  outLapVar: number;
  maxOverlapDiff: number;
}

export interface TileAuditFlag {
  index: number;
  reasons: string[];
}

export function auditTileSharpness(metrics: TileAuditMetric[]): TileAuditFlag[] {
  if (metrics.length < 2) return [];
  const gains = metrics
    .filter((m) => m.inLapVar >= 4)
    .map((m) => m.outLapVar / Math.max(1, m.inLapVar));
  const medianGain = median(gains);
  const flags: TileAuditFlag[] = [];

  for (const m of metrics) {
    const reasons: string[] = [];
    const neighbors = metrics.filter(
      (n) =>
        n.index !== m.index &&
        Math.abs(n.col - m.col) + Math.abs(n.row - m.row) === 1 &&
        n.inLapVar >= 4,
    );
    const tileGain = m.inLapVar >= 4 ? m.outLapVar / Math.max(1, m.inLapVar) : null;
    if (m.inLapVar >= 12 && neighbors.length > 0 && tileGain !== null) {
      const nMed = median(neighbors.map((n) => n.outLapVar));
      // Require a genuine gain shortfall too so smooth backdrop/skin next to sharp eyes isn't falsely flagged
      const gainShortfall = medianGain < 0.4 || tileGain < medianGain * 0.75;
      if (nMed >= 12 && m.outLapVar < nMed * 0.45 && gainShortfall) {
        reasons.push(`sharpness drop (${m.outLapVar.toFixed(1)} vs neighbors ${nMed.toFixed(1)})`);
      }
    }
    if (m.inLapVar >= 4 && medianGain >= 0.4 && tileGain !== null) {
      if (tileGain < medianGain * 0.42) {
        reasons.push(`gain drop (${tileGain.toFixed(2)} vs median ${medianGain.toFixed(2)})`);
      }
    }
    if (m.maxOverlapDiff > 14) {
      reasons.push(`overlap disagreement (${m.maxOverlapDiff.toFixed(1)})`);
    }
    if (reasons.length > 0) {
      flags.push({ index: m.index, reasons });
    }
  }
  return flags;
}

/** Cosine-eased feather weight in [0, 1] across an overlap strip. */
export function featherAlpha(distance: number, overlapSize: number): number {
  if (overlapSize <= 0) return 1;
  const t = Math.max(0, Math.min(1, (distance + 0.5) / overlapSize));
  return 0.5 - 0.5 * Math.cos(Math.PI * t);
}

const VULKAN_ERROR_RE =
  /vkAllocateMemory\s+failed|vkQueueSubmit\s+failed|vkWaitForFences\s+failed|out\s+of\s+device\s+memory|vulkan\s+error|failed\s+to\s+allocate/i;

export function detectVulkanError(text: string): string | null {
  const match = text.match(VULKAN_ERROR_RE);
  return match ? match[0] : null;
}

export function nextFallbackTileSize(currentTileSize: number): number | null {
  if (currentTileSize === 0) return 256;
  if (currentTileSize > 256) return 256;
  if (currentTileSize > 128) return 128;
  if (currentTileSize > 64) return 64;
  if (currentTileSize > 32) return 32;
  return null;
}

export interface PixelStats {
  meanLuma: number;
  stdLuma: number;
  allTransparent: boolean;
}

export function computePixelStats(pixels: Uint8Array | Buffer, format: 'rgba' | 'bgra' = 'rgba'): PixelStats {
  const count = Math.floor(pixels.length / 4);
  if (count <= 0) return { meanLuma: 0, stdLuma: 0, allTransparent: true };
  const stride = Math.max(1, Math.floor(count / 8192));
  let sum = 0;
  let sumSq = 0;
  let samples = 0;
  let opaqueFound = false;

  for (let i = 0; i < count; i += stride) {
    const o = i * 4;
    const r = format === 'bgra' ? pixels[o + 2] : pixels[o];
    const g = pixels[o + 1];
    const b = format === 'bgra' ? pixels[o] : pixels[o + 2];
    const a = pixels[o + 3];
    if (a > 0) opaqueFound = true;
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    sum += luma;
    sumSq += luma * luma;
    samples++;
  }

  const meanLuma = sum / Math.max(1, samples);
  const variance = Math.max(0, sumSq / Math.max(1, samples) - meanLuma * meanLuma);
  return {
    meanLuma,
    stdLuma: Math.sqrt(variance),
    allTransparent: !opaqueFound,
  };
}

export function validateOutputStats(output: PixelStats, input?: PixelStats | null): string | null {
  if (output.allTransparent && (!input || !input.allTransparent)) {
    return 'Output image is completely transparent (possible GPU failure).';
  }
  const inputHasContrast = !input || input.stdLuma > 10;
  if (output.meanLuma < 6 && output.stdLuma < 6 && (!input || input.meanLuma > 15)) {
    return `Near-black output detected (mean luminance ${output.meanLuma.toFixed(1)}, std ${output.stdLuma.toFixed(1)}).`;
  }
  if (output.stdLuma < 2.5 && inputHasContrast) {
    return `Near-uniform grey/flat output detected (mean luminance ${output.meanLuma.toFixed(1)}, std ${output.stdLuma.toFixed(1)}).`;
  }
  return null;
}

export function clampJpgQuality(q: number): number {
  if (!Number.isFinite(q)) return DEFAULT_SETTINGS.jpgQuality;
  return Math.max(1, Math.min(100, Math.round(q)));
}

export function clampEnsembleWeight(w: number): number {
  if (!Number.isFinite(w)) return DEFAULT_SETTINGS.ensembleWeight;
  return Math.max(0, Math.min(1, w));
}

export function isEnsembleActive(
  s: Pick<Settings, 'ensembleEnabled' | 'model' | 'ensembleSecondaryModel'>,
): boolean {
  return Boolean(
    s.ensembleEnabled &&
      s.ensembleSecondaryModel &&
      s.ensembleSecondaryModel.trim() !== '' &&
      s.ensembleSecondaryModel !== s.model,
  );
}

export function effectiveModelLabel(
  s: Pick<Settings, 'model' | 'ensembleEnabled' | 'ensembleSecondaryModel' | 'autoMode'>,
): string {
  if (s.autoMode) return 'auto';
  return isEnsembleActive(s) ? `${s.model}+${s.ensembleSecondaryModel}` : s.model;
}

/**
 * Linearly blends two equal-size RGBA pixel buffers: out = primary * w + secondary * (1 - w).
 */
export function blendRgbaBuffers(
  primary: Uint8Array | Buffer,
  secondary: Uint8Array | Buffer,
  primaryWeight: number,
): Buffer {
  const len = Math.min(primary.length, secondary.length);
  const wA = clampEnsembleWeight(primaryWeight);
  const wB = 1 - wA;
  const out = Buffer.allocUnsafe(len);
  for (let i = 0; i < len; i++) {
    const v = Math.round(primary[i] * wA + secondary[i] * wB);
    out[i] = v <= 0 ? 0 : v >= 255 ? 255 : v;
  }
  return out;
}

export function effectiveScale(s: Pick<Settings, 'scale' | 'postDownscale'>): 2 | 3 | 4 {
  return s.postDownscale ? 2 : s.scale;
}

export function needsPostProcess(
  s: Partial<Pick<Settings, 'postDownscale' | 'format' | 'postColorMatch' | 'postSharpen' | 'postGrain'>>,
): boolean {
  return Boolean(s.postDownscale) || s.format === 'jpg' || hasPostPolish(s);
}

export function downscaleHalfSize(width: number, height: number): { width: number; height: number } {
  return {
    width: Math.max(1, Math.round(width / 2)),
    height: Math.max(1, Math.round(height / 2)),
  };
}

export function computeTargetOutputSize(
  inWidth: number,
  inHeight: number,
  targetScale: 2 | 3 | 4,
): { width: number; height: number } {
  return {
    width: Math.max(1, Math.round(inWidth * targetScale)),
    height: Math.max(1, Math.round(inHeight * targetScale)),
  };
}

export type JobStatus = 'queued' | 'running' | 'done' | 'skipped' | 'error' | 'cancelled';

export interface ImageStat {
  path?: string;
  bytes?: number;
  width?: number;
  height?: number;
}

export type JobConfigOverride = Partial<
  Pick<
    Settings,
    | 'model'
    | 'scale'
    | 'format'
    | 'outputDir'
    | 'nameTemplate'
    | 'skipExisting'
    | 'postDownscale'
    | 'jpgQuality'
    | 'tileSize'
    | 'threads'
    | 'overlappedTiling'
    | 'tileOverlap'
    | 'qualityMode'
    | 'shiftedPass'
    | 'tta'
    | 'onnxTileSize'
    | 'onnxOverlap'
    | 'onnxProvider'
    | 'faceRestore'
    | 'faceRestoreModel'
    | 'faceRestoreStrength'
    | 'codeformerFidelity'
    | 'ensembleEnabled'
    | 'ensembleSecondaryModel'
    | 'ensembleWeight'
    | 'autoMode'
    | 'preDenoise'
    | 'preDeblock'
    | 'preDeblur'
    | 'postColorMatch'
    | 'postSharpen'
    | 'postGrain'
  >
>;

export const JOB_OVERRIDE_KEYS: readonly (keyof JobConfigOverride)[] = [
  'model',
  'scale',
  'format',
  'outputDir',
  'nameTemplate',
  'skipExisting',
  'postDownscale',
  'jpgQuality',
  'tileSize',
  'threads',
  'overlappedTiling',
  'tileOverlap',
  'qualityMode',
  'shiftedPass',
  'tta',
  'onnxTileSize',
  'onnxOverlap',
  'onnxProvider',
  'faceRestore',
  'faceRestoreModel',
  'faceRestoreStrength',
  'codeformerFidelity',
  'ensembleEnabled',
  'ensembleSecondaryModel',
  'ensembleWeight',
  'autoMode',
  'preDenoise',
  'preDeblock',
  'preDeblur',
  'postColorMatch',
  'postSharpen',
  'postGrain',
] as const;

export function pickJobConfigOverride(patch: Partial<Settings>): JobConfigOverride {
  const out: JobConfigOverride = {};
  for (const key of JOB_OVERRIDE_KEYS) {
    if (Object.prototype.hasOwnProperty.call(patch, key) && patch[key] !== undefined) {
      (out as Record<string, unknown>)[key] = patch[key];
    }
  }
  return out;
}

export function hasJobConfigOverride(job?: Pick<Job, 'configOverride'> | null): boolean {
  return Boolean(job?.configOverride && Object.keys(job.configOverride).length > 0);
}

export function resolveJobSettings(base: Settings, job?: Pick<Job, 'configOverride'> | null): Settings {
  const ov = job?.configOverride;
  if (!ov || !Object.keys(ov).length) return base;
  const merged: Settings = { ...base, ...ov };
  return {
    ...merged,
    threads: normalizeThreads(merged.threads),
    tileOverlap: clampOverlap(merged.tileOverlap),
    jpgQuality: clampJpgQuality(merged.jpgQuality),
    ensembleWeight: clampEnsembleWeight(merged.ensembleWeight),
    preDenoise: clampPct(merged.preDenoise),
    preDeblur: clampPct(merged.preDeblur),
    postSharpen: clampPct(merged.postSharpen),
    postGrain: clampPct(merged.postGrain),
  };
}

export interface Job {
  id: string;
  input: string;
  output: string;
  status: JobStatus;
  error?: string;
  progress?: number;
  etaSeconds?: number;
  elapsedMs?: number;
  inStat?: ImageStat;
  outStat?: ImageStat;
  resumeDir?: string;
  failedTileIndex?: number;
  flaggedTiles?: number[];
  rerunTiles?: number[];
  usedTileSize?: number;
  engine?: EngineKind;
  provider?: string;
  configOverride?: JobConfigOverride;
  qualityScore?: QualityScorecard;
  autoSummary?: string;
}

export interface HistoryItemSnapshot {
  input: string;
  output: string;
  status: JobStatus;
  inStat?: ImageStat;
  outStat?: ImageStat;
  elapsedMs?: number;
}

export interface PreRunEtaEstimate {
  seconds: number;
  lowSeconds: number;
  highSeconds: number;
  tiles: number;
  label: string;
  basis: 'calibrated' | 'estimated';
  sampleCount: number;
}

function estimateSingleModelSeconds(
  width: number,
  height: number,
  modelId: string,
  settings: Settings,
  opts: {
    customOnnxModels?: ModelSpec[];
    history?: HistoryEntry[];
    gpuName?: string | null;
  },
): { seconds: number; tiles: number; calibrated: boolean; sampleCount: number } {
  const custom = opts.customOnnxModels || settings.customOnnxModels || [];
  const engine = engineForModel(modelId, custom);
  const spec = resolveModel(modelId, custom);
  const mp = Math.max(0.05, (width * height) / 1_000_000);

  let tiles = 1;
  let secPerMp = 7.5;
  let overheadSec = 2.5;
  let tileOverheadSec = 0;
  let overlapFactor = 1;
  let multiplier = 1;

  if (engine === 'onnx') {
    const arch = (spec?.architecture || '').toUpperCase();
    if (arch.includes('DAT')) {
      secPerMp = 38;
      overheadSec = 5;
    } else if (arch.includes('PLKSR')) {
      secPerMp = 6.5;
      overheadSec = 2.5;
    } else {
      secPerMp = 11;
      overheadSec = 3;
    }
    if (settings.onnxProvider === 'cpu') {
      secPerMp *= 6.5;
      overheadSec += 1;
    }
    const grid = computeTileGrid(width, height, settings.onnxTileSize || 256, settings.onnxOverlap || 16);
    tiles = grid.length;
    if (tiles > 1) {
      const totalTilePx = grid.reduce((acc, t) => acc + t.width * t.height, 0);
      overlapFactor = Math.max(1, Math.min(2.2, totalTilePx / Math.max(1, width * height)));
      tileOverheadSec = tiles * 0.04;
    }
  } else {
    secPerMp = 7.5;
    overheadSec = 2.5;
    let effTile = resolveEffectiveTileSize(
      { ...settings, model: modelId },
      opts.gpuName,
    );
    // When GPU name isn't known yet (cold launch before first NCNN run), use the most conservative
    // saved safe tile size for this model so pre-run ETA reflects actual RX 6500 XT tile splitting.
    if (!opts.gpuName && settings.lastTileByGpuModel) {
      const suffix = `::${modelId.trim().toLowerCase()}`;
      for (const [k, v] of Object.entries(settings.lastTileByGpuModel)) {
        if (k.toLowerCase().endsWith(suffix) && Number.isFinite(v) && v > 0) {
          effTile = effTile === 0 ? v : Math.min(effTile, v);
        }
      }
    }
    const reqOverlap = settings.qualityMode ? QUALITY_MODE_PRESET.tileOverlap : settings.tileOverlap;
    if (settings.overlappedTiling || settings.qualityMode) {
      const rawCrop = resolveCropSizeForTile(effTile, reqOverlap);
      const cropSize = rawCrop.cropSize;
      const overlap = cropSize <= 128 ? Math.min(rawCrop.overlap, 32) : rawCrop.overlap;
      const grid = computeTileGrid(width, height, cropSize, overlap);
      tiles = grid.length;
      if (tiles > 1) {
        const totalTilePx = grid.reduce((acc, t) => acc + t.width * t.height, 0);
        overlapFactor = Math.max(1, Math.min(4.5, totalTilePx / Math.max(1, width * height)));
        const perTileOverhead = settings.tta || settings.qualityMode ? 0.72 : 0.25;
        tileOverheadSec = tiles * perTileOverhead;
      }
    }
    if (settings.tta || settings.qualityMode) {
      // NCNN TTA (-x) runs 8 augmented passes per tile (~5.8x wall time on 4 GB GPUs)
      multiplier *= 5.8;
    }
    if (settings.shiftedPass) {
      multiplier *= 1.85;
    }
  }

  // Calibrate base rate from recent completed runs with recorded elapsedMs + matching engine/model
  let calibrated = false;
  let sampleCount = 0;
  if (opts.history && opts.history.length > 0) {
    const rates: number[] = [];
    for (const entry of opts.history) {
      if (entry.engine && entry.engine !== engine) continue;
      if (engine === 'onnx' && entry.provider && !entry.provider.toLowerCase().includes(settings.onnxProvider)) {
        continue;
      }
      const sameModel =
        entry.model === modelId ||
        entry.model.toLowerCase() === (spec?.displayName || '').toLowerCase();
      if (!sameModel) continue;
      for (const it of entry.items || []) {
        if (it.status !== 'done' || !it.elapsedMs || it.elapsedMs < 1500) continue;
        if (!it.inStat?.width || !it.inStat?.height) continue;
        const itemMp = Math.max(0.05, (it.inStat.width * it.inStat.height) / 1_000_000);
        const netSec = Math.max(0.5, it.elapsedMs / 1000 - overheadSec);
        rates.push(netSec / (itemMp * overlapFactor * multiplier));
      }
      if (rates.length >= 6) break;
    }
    if (rates.length > 0) {
      rates.sort((a, b) => a - b);
      const mid = Math.floor(rates.length / 2);
      const median = rates.length % 2 === 0 ? (rates[mid - 1] + rates[mid]) / 2 : rates[mid];
      if (Number.isFinite(median) && median > 0.2 && median < 600) {
        const trust = Math.min(0.85, 0.4 + rates.length * 0.15);
        secPerMp = secPerMp * (1 - trust) + median * trust;
        calibrated = true;
        sampleCount = rates.length;
      }
    }
  }

  const seconds = Math.max(1.5, overheadSec + mp * overlapFactor * secPerMp * multiplier + tileOverheadSec);
  return { seconds, tiles, calibrated, sampleCount };
}

/**
 * Estimates wall-clock duration for upscaling a single image BEFORE starting,
 * combining exact tile counts, model/mode multipliers, and optional history calibration.
 */
export function estimateJobDuration(
  inStat: Pick<ImageStat, 'width' | 'height' | 'bytes'> | undefined,
  settings: Settings,
  opts: {
    customOnnxModels?: ModelSpec[];
    history?: HistoryEntry[];
    gpuName?: string | null;
  } = {},
): PreRunEtaEstimate {
  const width = inStat?.width && inStat.width > 0 ? inStat.width : 1280;
  const height = inStat?.height && inStat.height > 0 ? inStat.height : 960;

  let seconds = 0;
  let tiles = 0;
  let calibrated = false;
  let sampleCount = 0;

  if (settings.autoMode) {
    const passA = estimateSingleModelSeconds(
      width,
      height,
      '4xPurePhoto-RealPLSKR',
      { ...settings, autoMode: false, qualityMode: false, tta: false, shiftedPass: false, ensembleEnabled: false },
      opts,
    );
    const passB = estimateSingleModelSeconds(
      width,
      height,
      '4x-UltraSharpV2_Lite',
      { ...settings, autoMode: false, qualityMode: false, tta: false, shiftedPass: false, ensembleEnabled: false },
      opts,
    );
    seconds = passA.seconds + passB.seconds + 2.0;
    tiles = passA.tiles + passB.tiles;
    calibrated = passA.calibrated || passB.calibrated;
    sampleCount = passA.sampleCount + passB.sampleCount;
  } else {
    const primary = estimateSingleModelSeconds(width, height, settings.model, settings, opts);
    seconds = primary.seconds;
    tiles = primary.tiles;
    calibrated = primary.calibrated;
    sampleCount = primary.sampleCount;

    if (isEnsembleActive(settings)) {
      const secondary = estimateSingleModelSeconds(width, height, settings.ensembleSecondaryModel, settings, opts);
      seconds += secondary.seconds + 1.5;
      tiles += secondary.tiles;
      calibrated = calibrated && secondary.calibrated;
      sampleCount = Math.min(sampleCount, secondary.sampleCount);
    }
  }

  if (settings.faceRestore) {
    seconds += 2.8;
  }
  const mp = Math.max(0.05, (width * height) / 1_000_000);
  if (hasPreProcess(settings)) {
    seconds += 0.8 + mp * 0.45;
  }
  if (hasPostPolish(settings)) {
    seconds += 0.9 + mp * (settings.postColorMatch || settings.postGrain > 0 ? 0.65 : 0.25);
  }

  const rounded = Math.max(2, Math.round(seconds));
  const lowSeconds = Math.max(1, Math.round(rounded * 0.78));
  const highSeconds = Math.max(lowSeconds + 1, Math.round(rounded * 1.28));

  return {
    seconds: rounded,
    lowSeconds,
    highSeconds,
    tiles,
    label: `~${formatDuration(rounded)}`,
    basis: calibrated ? 'calibrated' : 'estimated',
    sampleCount,
  };
}

/** Sums pre-run duration estimates across all queued jobs (respecting per-image overrides). */
export function estimateQueueDuration(
  jobs: Pick<Job, 'inStat' | 'configOverride'>[],
  globalSettings: Settings,
  opts: {
    customOnnxModels?: ModelSpec[];
    history?: HistoryEntry[];
    gpuName?: string | null;
  } = {},
): PreRunEtaEstimate | null {
  if (!jobs.length) return null;
  let totalSec = 0;
  let totalLow = 0;
  let totalHigh = 0;
  let totalTiles = 0;
  let allCalibrated = true;
  let totalSamples = 0;

  for (const job of jobs) {
    const effective = resolveJobSettings(globalSettings, job);
    const est = estimateJobDuration(job.inStat, effective, opts);
    totalSec += est.seconds;
    totalLow += est.lowSeconds;
    totalHigh += est.highSeconds;
    totalTiles += est.tiles;
    if (est.basis !== 'calibrated') allCalibrated = false;
    totalSamples += est.sampleCount;
  }

  return {
    seconds: totalSec,
    lowSeconds: totalLow,
    highSeconds: totalHigh,
    tiles: totalTiles,
    label: `~${formatDuration(totalSec)}`,
    basis: allCalibrated ? 'calibrated' : 'estimated',
    sampleCount: totalSamples,
  };
}

export interface HistoryEntry {
  id?: string;
  at: string;
  count: number;
  completed?: number;
  failed?: number;
  skipped?: number;
  model: Model;
  engine?: EngineKind;
  provider?: string;
  scale: 2 | 3 | 4;
  format?: Format;
  nameTemplate?: string;
  items?: HistoryItemSnapshot[];
}

export function sanitizeFilename(name: string): string {
  return name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/^\.+|\.+$/g, '').trim() || 'image';
}

export function formatOutputName(
  baseName: string,
  template: string,
  options: { model: string; scale: number; format: Format },
): string {
  const rawTemplate = (template || '').trim() || DEFAULT_NAME_TEMPLATE;
  const hasExplicitExt = /\{(format|ext)\}/i.test(rawTemplate);
  const replaced = rawTemplate
    .replace(/\{name\}/gi, baseName)
    .replace(/\{scale\}/gi, String(options.scale))
    .replace(/\{model\}/gi, options.model)
    .replace(/\{format\}/gi, options.format)
    .replace(/\{ext\}/gi, options.format);
  const clean = sanitizeFilename(replaced);
  if (hasExplicitExt) return clean;
  const suffix = `.${options.format}`;
  return clean.toLowerCase().endsWith(suffix.toLowerCase()) ? clean : `${clean}${suffix}`;
}

export function outputPath(
  input: string,
  outputDir: string,
  format: Format,
  scale: number,
  options?: { model?: string; nameTemplate?: string },
): string {
  const sep = input.includes('\\') || (outputDir && outputDir.includes('\\')) ? '\\' : '/';
  const name = input.split(/[\\/]/).pop() || 'image';
  const base = name.replace(/\.[^.]+$/, '');
  const dir = outputDir || input.slice(0, Math.max(0, input.length - name.length - 1));
  const joiner = !dir || dir.endsWith('\\') || dir.endsWith('/') ? '' : sep;
  const tpl = options?.nameTemplate || (options?.model ? DEFAULT_NAME_TEMPLATE : '{name}_x{scale}');
  const fileName = formatOutputName(base, tpl, {
    model: options?.model || DEFAULT_SETTINGS.model,
    scale,
    format,
  });
  return `${dir}${joiner}${fileName}`;
}

export function computeJobOutputPath(
  input: string,
  base: Settings,
  job?: Pick<Job, 'configOverride'> | null,
): string {
  const resolved = resolveJobSettings(base, job);
  return outputPath(input, resolved.outputDir, resolved.format, effectiveScale(resolved), {
    model: effectiveModelLabel(resolved),
    nameTemplate: resolved.nameTemplate,
  });
}

export function buildArgs(
  job: Pick<Job, 'input' | 'output'>,
  s: Settings,
  overrides?: { scale?: 2 | 3 | 4; format?: Format; tileSize?: number; threads?: string },
): string[] {
  const runScale = overrides?.scale ?? (s.postDownscale ? 4 : s.scale);
  const runFormat = overrides?.format ?? s.format;
  const runTile = overrides?.tileSize ?? s.tileSize;
  const runThreads = normalizeThreads(overrides?.threads ?? s.threads);
  const args = [
    '-i',
    job.input,
    '-o',
    job.output,
    '-n',
    s.model,
    '-s',
    String(runScale),
    '-f',
    runFormat,
    '-j',
    runThreads,
  ];
  if (runTile > 0) args.push('-t', String(runTile));
  if (s.tta) args.push('-x');
  return args;
}

export function isImagePath(p: string): boolean {
  return /\.(png|jpe?g|webp|bmp)$/i.test(p);
}

function normalizeCmpPath(p: string): string {
  return p.replace(/[\\/]+/g, '/').replace(/\/+$/, '').toLowerCase();
}

export function isLikelyGeneratedOutputName(fileName: string): boolean {
  const base = fileName.split(/[\\/]/).pop() || fileName;
  // Match XscalaR's default templates:
  //   name_x4.png, name_x4_model.png, name_model_x4.png, name_x4_modelA+modelB.png
  return /_x[234](?:_[a-z0-9.+-]+)?\.(?:png|jpe?g|webp)$/i.test(base);
}

/**
 * Guards Watch Folder mode against non-image files, duplicates, and infinite
 * re-upscaling loops on XscalaR's own outputs.
 */
export function shouldSkipWatchFile(params: {
  filePath: string;
  watchDir: string;
  outputDir?: string;
  existingInputs?: ReadonlySet<string> | readonly string[];
  knownOutputs?: ReadonlySet<string> | readonly string[];
}): boolean {
  if (!isImagePath(params.filePath)) return true;
  const cmpFile = normalizeCmpPath(params.filePath);
  const cmpWatch = normalizeCmpPath(params.watchDir);
  const cmpOut = params.outputDir ? normalizeCmpPath(params.outputDir) : '';

  if (params.existingInputs) {
    const arr = Array.isArray(params.existingInputs) ? params.existingInputs : [...params.existingInputs];
    if (arr.some((p) => normalizeCmpPath(p) === cmpFile)) return true;
  }
  if (params.knownOutputs) {
    const arr = Array.isArray(params.knownOutputs) ? params.knownOutputs : [...params.knownOutputs];
    if (arr.some((p) => normalizeCmpPath(p) === cmpFile)) return true;
  }

  // If outputDir is a dedicated subfolder inside watchDir, ignore everything written into it
  if (cmpOut && cmpOut !== cmpWatch && cmpFile.startsWith(`${cmpOut}/`)) {
    return true;
  }
  // If outputs go back into the watched folder (same folder or unset outputDir), skip generated _x2/_x3/_x4 names
  if ((!cmpOut || cmpOut === cmpWatch) && isLikelyGeneratedOutputName(params.filePath)) {
    return true;
  }
  return false;
}

export function nextQueued(jobs: Job[]): Job | undefined {
  return jobs.find((j) => j.status === 'queued');
}

export function parseProgress(chunk: string): number | null {
  const matches = [...chunk.matchAll(/(\d{1,3}(?:\.\d{1,2})?)\s*%/g)];
  if (!matches.length) return null;
  for (let i = matches.length - 1; i >= 0; i--) {
    const val = Number(matches[i][1]);
    if (Number.isFinite(val) && val >= 0 && val <= 100) {
      return val;
    }
  }
  return null;
}

export function estimateEtaSeconds(progress: number | undefined, elapsedMs: number): number | null {
  if (progress == null || !Number.isFinite(progress) || !Number.isFinite(elapsedMs)) return null;
  if (progress < 2 || progress >= 100 || elapsedMs < 400) return null;
  const remainingMs = (elapsedMs / progress) * (100 - progress);
  if (!Number.isFinite(remainingMs) || remainingMs < 0) return null;
  return Math.max(0, Math.round(remainingMs / 1000));
}

export function computeOverallBatchProgress(
  completedJobs: number,
  totalJobs: number,
  currentJobPercent = 0,
): number {
  if (!Number.isFinite(totalJobs) || totalJobs <= 0) return 0;
  const safeDone = Math.max(0, Math.min(totalJobs, completedJobs));
  const safePct = Math.max(0, Math.min(100, Number.isFinite(currentJobPercent) ? currentJobPercent : 0));
  return Math.max(0, Math.min(100, ((safeDone + safePct / 100) / totalJobs) * 100));
}

/**
 * Ensures reported job progress never jumps backward across retries,
 * audit reruns, multi-pass ensembles, or face restoration stages.
 */
export function clampMonotonicProgress(previous: number, next: number, max = 99): number {
  if (!Number.isFinite(next)) return previous;
  const safePrev = Number.isFinite(previous) ? Math.max(0, Math.min(100, previous)) : 0;
  const safeNext = Math.max(0, Math.min(max, next));
  return Math.max(safePrev, safeNext);
}

export interface EtaSample {
  timeMs: number;
  progress: number;
}

export interface RollingEtaOptions {
  windowMs?: number;
  minWarmupMs?: number;
  minProgressDelta?: number;
  emaAlpha?: number;
  maxSamples?: number;
}

/**
 * Estimates remaining time from a rolling post-cold-start progress rate window,
 * ignoring initial shader/model-load warmup spikes so ETA stays accurate and smooth.
 */
export class RollingEtaEstimator {
  private samples: EtaSample[] = [];
  private smoothedEta: number | null = null;
  private readonly windowMs: number;
  private readonly minWarmupMs: number;
  private readonly minProgressDelta: number;
  private readonly emaAlpha: number;
  private readonly maxSamples: number;

  constructor(opts: RollingEtaOptions = {}) {
    this.windowMs = opts.windowMs ?? 60_000;
    this.minWarmupMs = opts.minWarmupMs ?? 500;
    this.minProgressDelta = opts.minProgressDelta ?? 0.5;
    this.emaAlpha = opts.emaAlpha ?? 0.35;
    this.maxSamples = opts.maxSamples ?? 32;
  }

  reset(): void {
    this.samples = [];
    this.smoothedEta = null;
  }

  update(progress: number | undefined, timeMs: number): number | null {
    if (progress == null || !Number.isFinite(progress) || !Number.isFinite(timeMs)) {
      return this.smoothedEta != null ? Math.max(0, Math.round(this.smoothedEta)) : null;
    }
    if (progress <= 0) {
      return null;
    }
    if (progress >= 100) {
      this.smoothedEta = null;
      return null;
    }

    const last = this.samples[this.samples.length - 1];
    if (last) {
      // Progress regressed (e.g., retry or restart) — start a fresh rate window
      if (progress + 0.5 < last.progress) {
        this.samples = [{ timeMs, progress }];
        this.smoothedEta = null;
        return null;
      }
      // Coalesce duplicate progress values without advancing noise, or timestamps out of order
      if (timeMs < last.timeMs) {
        return this.smoothedEta != null ? Math.max(0, Math.round(this.smoothedEta)) : null;
      }
      if (progress <= last.progress) {
        return this.smoothedEta != null ? Math.max(0, Math.round(this.smoothedEta)) : null;
      }
    }

    // First positive progress tick establishes the post-cold-start baseline
    this.samples.push({ timeMs, progress });

    const cutoff = timeMs - this.windowMs;
    while (this.samples.length > 2 && this.samples[1].timeMs < cutoff) {
      this.samples.shift();
    }
    while (this.samples.length > this.maxSamples) {
      this.samples.shift();
    }

    if (this.samples.length < 2) {
      return null;
    }

    const oldest = this.samples[0];
    const newest = this.samples[this.samples.length - 1];
    const dtMs = newest.timeMs - oldest.timeMs;
    const dp = newest.progress - oldest.progress;

    if (dtMs < this.minWarmupMs || dp < this.minProgressDelta) {
      return this.smoothedEta != null ? Math.max(0, Math.round(this.smoothedEta)) : null;
    }

    const ratePctPerMs = dp / dtMs;
    if (!Number.isFinite(ratePctPerMs) || ratePctPerMs <= 0) {
      return null;
    }

    const rawEtaSec = (100 - newest.progress) / ratePctPerMs / 1000;
    if (!Number.isFinite(rawEtaSec) || rawEtaSec < 0) {
      return null;
    }

    this.smoothedEta =
      this.smoothedEta == null
        ? rawEtaSec
        : this.emaAlpha * rawEtaSec + (1 - this.emaAlpha) * this.smoothedEta;

    return Math.max(0, Math.round(this.smoothedEta));
  }
}

export function formatDuration(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) return `${hrs}h ${String(mins).padStart(2, '0')}m`;
  return `${mins}m ${String(secs).padStart(2, '0')}s`;
}

export function formatBytes(n?: number): string {
  if (n == null) return '—';
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

export function reorderItems<T>(list: T[], fromIndex: number, toIndex: number): T[] {
  if (
    fromIndex < 0 ||
    toIndex < 0 ||
    fromIndex >= list.length ||
    toIndex >= list.length ||
    fromIndex === toIndex
  ) {
    return list;
  }
  const next = list.slice();
  const [moved] = next.splice(fromIndex, 1);
  next.splice(toIndex, 0, moved);
  return next;
}

export function removeCompleted<T extends { status: JobStatus }>(list: T[]): T[] {
  return list.filter((item) => item.status !== 'done' && item.status !== 'skipped');
}

export function normalizeRestoredJobs(jobs: Job[]): Job[] {
  return jobs.map((job) =>
    job.status === 'running'
      ? { ...job, status: 'queued', progress: undefined, etaSeconds: undefined }
      : { ...job, etaSeconds: undefined },
  );
}

export function isProgressOnlyLine(line: string): boolean {
  const trimmed = line.trim();
  return !trimmed || /^\d{1,3}(?:\.\d{1,2})?\s*%$/.test(trimmed);
}
