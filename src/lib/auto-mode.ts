import type { FaceRestoreModelId } from './face-restore';
import type { ModelSpec } from './models';

export type AutoImageCategory = 'portrait' | 'photo' | 'compressed' | 'illustration';

export interface AutoFaceInfo {
  count: number;
  smallestFacePx: number;
  largestFacePx: number;
}

export interface AutoImageProfile {
  category: AutoImageCategory;
  width: number;
  height: number;
  hasFaces: boolean;
  faceCount: number;
  smallestFacePx: number;
  edgeDensity: number;
  flatRatio: number;
  jpegBlockiness: number;
  noiseLevel: number;
  saturationMean: number;
  uniqueColorRatio: number;
}

export interface AutoBlendWeights {
  flatDetailWeight: number;
  edgeDetailWeight: number;
  maxDelta: number;
}

export interface AutoPlan {
  category: AutoImageCategory;
  primaryModel: string;
  secondaryModel: string;
  blendWeights: AutoBlendWeights;
  faceRestore: boolean;
  faceRestoreModel: FaceRestoreModelId;
  faceRestoreStrength: number;
  codeformerFidelity: number;
  reason: string;
}

export interface QualityScorecard {
  overall: number;
  sharpness: number;
  faithfulness: number;
  artifactSafety: number;
  colorDrift: number;
  smoothNoiseDelta: number;
  edgeHaloRatio: number;
  verdict: 'excellent' | 'good' | 'rebalanced';
  notes: string[];
  category?: AutoImageCategory;
  modelsUsed?: string;
}

function luma(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function clamp10(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(10, Math.round(v * 10) / 10));
}

function computeLumaPlane(rgba: Uint8Array | Buffer, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    out[i] = luma(rgba[p], rgba[p + 1], rgba[p + 2]);
  }
  return out;
}

function computeNoiseAndFlatRatio(lumaPlane: Float32Array, w: number, h: number): {
  flatRatio: number;
  noiseLevel: number;
} {
  if (w < 4 || h < 4) return { flatRatio: 0.5, noiseLevel: 0 };
  let flatCount = 0;
  let totalCount = 0;
  let flatNoiseSum = 0;
  let flatNoiseCount = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const c = lumaPlane[row + x];
      const gx = Math.abs(lumaPlane[row + x + 1] - lumaPlane[row + x - 1]);
      const gy = Math.abs(lumaPlane[row + w + x] - lumaPlane[row - w + x]);
      const grad = 0.5 * (gx + gy);
      totalCount++;
      if (grad < 7.5) {
        flatCount++;
        const lap = Math.abs(
          4 * c - lumaPlane[row + x - 1] - lumaPlane[row + x + 1] - lumaPlane[row - w + x] - lumaPlane[row + w + x],
        );
        flatNoiseSum += lap;
        flatNoiseCount++;
      }
    }
  }

  const flatRatio = totalCount > 0 ? flatCount / totalCount : 0;
  const meanFlatLap = flatNoiseCount > 0 ? flatNoiseSum / flatNoiseCount : 0;
  return {
    flatRatio: clamp01(flatRatio),
    noiseLevel: clamp01(meanFlatLap / 24),
  };
}

/**
 * Estimates 8x8 JPEG block boundary discontinuity relative to interior pixel steps.
 * Returns normalized score in [0..1]; >= ~0.22 indicates noticeable JPEG compression.
 */
function computeJpegBlockiness(lumaPlane: Float32Array, w: number, h: number): number {
  if (w < 24 || h < 24) return 0;
  let boundarySum = 0;
  let boundaryCnt = 0;
  let interiorSum = 0;
  let interiorCnt = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    const isRowBoundary = y % 8 === 0;
    for (let x = 1; x < w - 1; x++) {
      const dx = Math.abs(lumaPlane[row + x] - lumaPlane[row + x - 1]);
      const dy = Math.abs(lumaPlane[row + x] - lumaPlane[row - w + x]);
      if (x % 8 === 0) {
        boundarySum += dx;
        boundaryCnt++;
      } else {
        interiorSum += dx;
        interiorCnt++;
      }
      if (isRowBoundary) {
        boundarySum += dy;
        boundaryCnt++;
      } else {
        interiorSum += dy;
        interiorCnt++;
      }
    }
  }

  const bMean = boundaryCnt > 0 ? boundarySum / boundaryCnt : 0;
  const iMean = interiorCnt > 0 ? interiorSum / interiorCnt : 0;
  if (bMean <= iMean + 0.35 || iMean < 0.25) return 0;
  const ratio = bMean / iMean;
  // Ratio ~1.0 = clean, ~1.2+ = noticeable blocking, ~1.6+ = heavy blocking
  return clamp01((ratio - 1.03) / 0.55);
}

/** Analyzes a downscaled RGBA sample (e.g. <=512px) plus optional YuNet face detection metadata. */
export function analyzeImagePixels(
  rgba: Uint8Array | Buffer,
  width: number,
  height: number,
  faces?: AutoFaceInfo | null,
): AutoImageProfile {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const lumaPlane = computeLumaPlane(rgba, safeW, safeH);
  const { flatRatio, noiseLevel } = computeNoiseAndFlatRatio(lumaPlane, safeW, safeH);
  const jpegBlockiness = computeJpegBlockiness(lumaPlane, safeW, safeH);

  let strongEdges = 0;
  let edgeSamples = 0;
  for (let y = 1; y < safeH - 1; y++) {
    const row = y * safeW;
    for (let x = 1; x < safeW - 1; x++) {
      const gx =
        -lumaPlane[row - safeW + x - 1] +
        lumaPlane[row - safeW + x + 1] -
        2 * lumaPlane[row + x - 1] +
        2 * lumaPlane[row + x + 1] -
        lumaPlane[row + safeW + x - 1] +
        lumaPlane[row + safeW + x + 1];
      const gy =
        -lumaPlane[row - safeW + x - 1] -
        2 * lumaPlane[row - safeW + x] -
        lumaPlane[row - safeW + x + 1] +
        lumaPlane[row + safeW + x - 1] +
        2 * lumaPlane[row + safeW + x] +
        lumaPlane[row + safeW + x + 1];
      const mag = Math.sqrt(gx * gx + gy * gy) * 0.25;
      if (mag > 22) strongEdges++;
      edgeSamples++;
    }
  }
  const edgeDensity = edgeSamples > 0 ? clamp01(strongEdges / edgeSamples) : 0;

  // Quantized palette diversity + mean saturation (for illustration/anime detection)
  const palette = new Set<number>();
  const totalPx = safeW * safeH;
  const stride = Math.max(1, Math.floor(totalPx / 4096));
  let satSum = 0;
  let satSamples = 0;
  for (let i = 0; i < totalPx; i += stride) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const q = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
    palette.add(q);
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    satSum += maxC > 0 ? (maxC - minC) / maxC : 0;
    satSamples++;
  }
  const uniqueColorRatio = clamp01(palette.size / Math.max(1, satSamples));
  const saturationMean = satSamples > 0 ? clamp01(satSum / satSamples) : 0;

  const faceCount = faces?.count ?? 0;
  const hasFaces = faceCount > 0;
  const smallestFacePx = faces?.smallestFacePx ?? 0;

  let category: AutoImageCategory = 'photo';
  if (flatRatio >= 0.58 && uniqueColorRatio <= 0.22 && saturationMean >= 0.18 && edgeDensity >= 0.05) {
    category = 'illustration';
  } else if (hasFaces) {
    category = 'portrait';
  } else if (jpegBlockiness >= 0.22 || noiseLevel >= 0.36) {
    category = 'compressed';
  }

  return {
    category,
    width: safeW,
    height: safeH,
    hasFaces,
    faceCount,
    smallestFacePx,
    edgeDensity,
    flatRatio,
    jpegBlockiness,
    noiseLevel,
    saturationMean,
    uniqueColorRatio,
  };
}

/**
 * Picks two complementary fast models (always skipping slow DAT2 on 4GB GPUs)
 * and content-aware blend settings tailored to the detected image profile.
 */
export function planAutoPipeline(
  profile: AutoImageProfile,
  installedNcnnIds: string[] | null,
  availableOnnxIds?: readonly string[],
  _customOnnxModels?: readonly ModelSpec[],
): AutoPlan {
  const hasNcnn = (id: string) => installedNcnnIds === null || installedNcnnIds.includes(id);
  const hasOnnx = (id: string) => !availableOnnxIds || availableOnnxIds.includes(id);

  const pickFirst = (candidates: string[], fallback: string): string => {
    for (const id of candidates) {
      if (id.startsWith('4xPurePhoto') || id.startsWith('4x-UltraSharpV2_Lite')) {
        if (hasOnnx(id)) return id;
      } else if (hasNcnn(id)) {
        return id;
      }
    }
    return fallback;
  };

  if (profile.category === 'illustration') {
    const primary = pickFirst(['high-fidelity-4x', 'realesrgan-x4plus-anime', '4xPurePhoto-RealPLSKR'], '4xPurePhoto-RealPLSKR');
    const secondary = pickFirst(['realesrgan-x4plus-anime', 'ultramix-balanced-4x', '4x-UltraSharpV2_Lite'], primary);
    return {
      category: 'illustration',
      primaryModel: primary,
      secondaryModel: secondary,
      blendWeights: { flatDetailWeight: 0.35, edgeDetailWeight: 0.72, maxDelta: 48 },
      faceRestore: false,
      faceRestoreModel: 'gfpgan-1.4',
      faceRestoreStrength: 0.5,
      codeformerFidelity: 0.7,
      reason: 'Clean illustration/anime tones & strong line art detected — blending smooth base with crisp line-art detail.',
    };
  }

  if (profile.category === 'portrait') {
    const primary = pickFirst(['4xPurePhoto-RealPLSKR', 'remacri-4x', 'realesrnet-x4plus'], '4xPurePhoto-RealPLSKR');
    const secondary = pickFirst(['4x-UltraSharpV2_Lite', 'ultramix-balanced-4x', 'realesrgan-x4plus'], primary);
    // Only run face restoration on genuinely small/low-res faces; sharp faces lose freckles & pores with GFPGAN.
    const smallFace = profile.smallestFacePx > 0 && profile.smallestFacePx < 90;
    return {
      category: 'portrait',
      primaryModel: primary,
      secondaryModel: secondary,
      blendWeights: { flatDetailWeight: 0.12, edgeDetailWeight: 0.55, maxDelta: 36 },
      faceRestore: smallFace,
      faceRestoreModel: 'codeformer',
      faceRestoreStrength: smallFace ? 0.38 : 0,
      codeformerFidelity: 0.82,
      reason: smallFace
        ? `${profile.faceCount} small face${profile.faceCount === 1 ? '' : 's'} detected — PurePhoto base + gentle CodeFormer fix.`
        : `${profile.faceCount} sharp face${profile.faceCount === 1 ? '' : 's'} detected — keeping real skin & freckles intact (face restore off).`,
    };
  }

  if (profile.category === 'compressed') {
    const primary = pickFirst(['4xNomos8kSC', '4xLSDIRplusC', '4xPurePhoto-RealPLSKR'], '4xPurePhoto-RealPLSKR');
    const secondary = pickFirst(['4xPurePhoto-RealPLSKR', 'remacri-4x', '4x-UltraSharpV2_Lite'], primary);
    const needsFaceFix = profile.hasFaces && profile.smallestFacePx > 0 && profile.smallestFacePx < 100;
    return {
      category: 'compressed',
      primaryModel: primary,
      secondaryModel: secondary,
      blendWeights: { flatDetailWeight: 0.15, edgeDetailWeight: 0.52, maxDelta: 34 },
      faceRestore: needsFaceFix,
      faceRestoreModel: 'codeformer',
      faceRestoreStrength: needsFaceFix ? 0.4 : 0,
      codeformerFidelity: 0.8,
      reason: 'Compression/noise detected — prioritizing artifact cleanup on smooth regions with controlled edge recovery.',
    };
  }

  // General sharp photo / architecture / landscape
  const primary = pickFirst(['4xPurePhoto-RealPLSKR', 'remacri-4x', 'realesrnet-x4plus'], '4xPurePhoto-RealPLSKR');
  const secondary = pickFirst(['4x-UltraSharpV2_Lite', 'ultramix-balanced-4x', 'realesrgan-x4plus'], primary);
  return {
    category: 'photo',
    primaryModel: primary,
    secondaryModel: secondary,
    blendWeights: { flatDetailWeight: 0.22, edgeDetailWeight: 0.66, maxDelta: 42 },
    faceRestore: false,
    faceRestoreModel: 'gfpgan-1.4',
    faceRestoreStrength: 0.55,
    codeformerFidelity: 0.7,
    reason: 'General photo detected — clean natural base in smooth areas, sharp micro-detail along edges & textures.',
  };
}

/**
 * Content-aware edge-masked blend with halo clamping:
 * smooth/flat areas favor the clean `baseRgba`, while edges & textures blend in
 * `detailRgba` clamped to `maxDelta` so over-sharpening halos cannot explode.
 */
export function blendContentAwareRgba(
  baseRgba: Uint8Array | Buffer,
  detailRgba: Uint8Array | Buffer,
  width: number,
  height: number,
  weights: AutoBlendWeights,
): Buffer {
  const area = width * height;
  const out = Buffer.allocUnsafe(area * 4);
  const flatW = clamp01(weights.flatDetailWeight);
  const edgeW = clamp01(weights.edgeDetailWeight);
  const maxDelta = Math.max(8, Math.min(128, weights.maxDelta || 42));

  // Precompute luma for fast 3x3 edge strength calculation
  const lum = computeLumaPlane(baseRgba, width, height);

  for (let y = 0; y < height; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < height - 1 ? y + 1 : height - 1;
    const row = y * width;
    const rowM = ym * width;
    const rowP = yp * width;

    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < width - 1 ? x + 1 : width - 1;

      const gx =
        -lum[rowM + xm] + lum[rowM + xp] -
        2 * lum[row + xm] + 2 * lum[row + xp] -
        lum[rowP + xm] + lum[rowP + xp];
      const gy =
        -lum[rowM + xm] - 2 * lum[rowM + x] - lum[rowM + xp] +
        lum[rowP + xm] + 2 * lum[rowP + x] + lum[rowP + xp];
      const edgeMag = (Math.abs(gx) + Math.abs(gy)) * 0.125;

      // Smooth ramp: 0 below edgeMag 6, 1 at edgeMag >= 34
      const t = Math.max(0, Math.min(1, (edgeMag - 6) / 28));
      const mask = t * t * (3 - 2 * t);
      const wDetail = flatW + mask * (edgeW - flatW);

      const o = (row + x) * 4;
      for (let c = 0; c < 3; c++) {
        const b = baseRgba[o + c];
        const rawDelta = detailRgba[o + c] - b;
        const clampedDelta = rawDelta > maxDelta ? maxDelta : rawDelta < -maxDelta ? -maxDelta : rawDelta;
        const val = Math.round(b + clampedDelta * wDetail);
        out[o + c] = val <= 0 ? 0 : val >= 255 ? 255 : val;
      }
      out[o + 3] = baseRgba[o + 3];
    }
  }
  return out;
}

function measureLaplacianAndNoise(rgba: Uint8Array | Buffer, w: number, h: number): {
  meanAbsLap: number;
  smoothNoise: number;
  edgeHaloRatio: number;
} {
  if (w < 4 || h < 4) return { meanAbsLap: 0, smoothNoise: 0, edgeHaloRatio: 0 };
  const lum = computeLumaPlane(rgba, w, h);
  let lapSum = 0;
  let lapCnt = 0;
  let smoothSum = 0;
  let smoothCnt = 0;
  let sharpPixels = 0;
  let haloPixels = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const c = lum[row + x];
      const l = lum[row + x - 1];
      const r = lum[row + x + 1];
      const u = lum[row - w + x];
      const d = lum[row + w + x];
      const lap = Math.abs(4 * c - l - r - u - d);
      lapSum += lap;
      lapCnt++;

      const nMin = Math.min(l, r, u, d);
      const nMax = Math.max(l, r, u, d);
      const range = nMax - nMin;
      if (range < 10) {
        smoothSum += lap;
        smoothCnt++;
      } else if (range >= 32) {
        sharpPixels++;
        if (c > nMax + 10 || c < nMin - 10) {
          haloPixels++;
        }
      }
    }
  }

  return {
    meanAbsLap: lapCnt > 0 ? lapSum / lapCnt : 0,
    smoothNoise: smoothCnt > 0 ? smoothSum / smoothCnt : 0,
    edgeHaloRatio: sharpPixels > 0 ? haloPixels / sharpPixels : 0,
  };
}

/**
 * Local objective + perceptual Quality Judge comparing the upscaled image against
 * the original input across sharpness gain, faithfulness (color/structure drift),
 * edge haloing/oversharpening, and smooth-area noise inflation.
 */
export function judgeUpscaledOutput(params: {
  inputRgba: Uint8Array | Buffer;
  inputDownscaledOutRgba: Uint8Array | Buffer;
  inW: number;
  inH: number;
  outSampleRgba: Uint8Array | Buffer;
  outSW: number;
  outSH: number;
  category?: AutoImageCategory;
  modelsUsed?: string;
}): QualityScorecard {
  const { inputRgba, inputDownscaledOutRgba, inW, inH, outSampleRgba, outSW, outSH } = params;
  const len = Math.min(inputRgba.length, inputDownscaledOutRgba.length);
  const pxCount = Math.floor(len / 4);

  let rgbDiffSum = 0;
  let lumaDiffSum = 0;
  for (let i = 0; i < pxCount; i++) {
    const p = i * 4;
    const dr = Math.abs(inputRgba[p] - inputDownscaledOutRgba[p]);
    const dg = Math.abs(inputRgba[p + 1] - inputDownscaledOutRgba[p + 1]);
    const db = Math.abs(inputRgba[p + 2] - inputDownscaledOutRgba[p + 2]);
    rgbDiffSum += (dr + dg + db) / 3;
    lumaDiffSum += Math.abs(
      luma(inputRgba[p], inputRgba[p + 1], inputRgba[p + 2]) -
        luma(inputDownscaledOutRgba[p], inputDownscaledOutRgba[p + 1], inputDownscaledOutRgba[p + 2]),
    );
  }
  const colorDrift = pxCount > 0 ? rgbDiffSum / pxCount : 0;
  const lumaDrift = pxCount > 0 ? lumaDiffSum / pxCount : 0;

  const inM = measureLaplacianAndNoise(inputRgba, inW, inH);
  const outM = measureLaplacianAndNoise(outSampleRgba, outSW, outSH);
  const smoothNoiseDelta = outM.smoothNoise - inM.smoothNoise;
  const edgeHaloRatio = outM.edgeHaloRatio;

  // Faithfulness: 10 at 0 drift, drops smoothly as color/luma deviate from source
  const faithfulness = clamp10(10 - colorDrift * 0.28 - lumaDrift * 0.14);

  // Sharpness: rewards crisp natural edge energy vs input without runaway noise
  const sharpRatio = inM.meanAbsLap > 0.5 ? outM.meanAbsLap / inM.meanAbsLap : 1;
  const sharpness = clamp10(Math.min(10, 4.5 + sharpRatio * 3.8));

  // Artifact safety: penalizes oversharpening halos and inflated smooth-area noise
  const haloPenalty = Math.max(0, edgeHaloRatio - 0.04) * 28;
  const noisePenalty = Math.max(0, smoothNoiseDelta - 2.0) * 0.9;
  const artifactSafety = clamp10(10 - haloPenalty - noisePenalty);

  const overall = clamp10(faithfulness * 0.36 + sharpness * 0.32 + artifactSafety * 0.32);

  const notes: string[] = [];
  if (edgeHaloRatio > 0.14) notes.push(`Edge ringing/halos elevated (${(edgeHaloRatio * 100).toFixed(0)}%)`);
  if (smoothNoiseDelta > 4.0) notes.push(`Smooth-area noise increased (+${smoothNoiseDelta.toFixed(1)})`);
  if (colorDrift > 7.5) notes.push(`Noticeable tone/color shift (${colorDrift.toFixed(1)})`);
  if (sharpness < 5.5) notes.push('Output looks slightly soft');
  if (!notes.length) notes.push('Clean natural sharpness & high faithfulness');

  return {
    overall,
    sharpness,
    faithfulness,
    artifactSafety,
    colorDrift: Math.round(colorDrift * 100) / 100,
    smoothNoiseDelta: Math.round(smoothNoiseDelta * 100) / 100,
    edgeHaloRatio: Math.round(edgeHaloRatio * 1000) / 1000,
    verdict: overall >= 8 ? 'excellent' : 'good',
    notes,
    category: params.category,
    modelsUsed: params.modelsUsed,
  };
}

/**
 * Feedback rebalance step: shifts blend weights away from oversharpening/noise or
 * slightly boosts crisp edge detail, so Auto Mode can re-blend from cached passes instantly.
 */
export function rebalanceAutoWeights(
  score: QualityScorecard,
  weights: AutoBlendWeights,
): { adjusted: boolean; weights: AutoBlendWeights; reason: string } {
  if (score.artifactSafety < 7.0 || score.edgeHaloRatio > 0.14 || score.smoothNoiseDelta > 4.5) {
    const next: AutoBlendWeights = {
      flatDetailWeight: Math.round(Math.max(0.05, weights.flatDetailWeight * 0.5) * 100) / 100,
      edgeDetailWeight: Math.round(Math.max(0.25, weights.edgeDetailWeight * 0.62) * 100) / 100,
      maxDelta: Math.max(20, Math.round(weights.maxDelta * 0.72)),
    };
    if (
      next.flatDetailWeight !== weights.flatDetailWeight ||
      next.edgeDetailWeight !== weights.edgeDetailWeight
    ) {
      return {
        adjusted: true,
        weights: next,
        reason: 'Judge detected halos/noise — shifted blend toward faithful base & tightened clamp.',
      };
    }
  }
  if (score.sharpness < 5.8 && score.artifactSafety >= 7.8 && weights.edgeDetailWeight < 0.82) {
    const next: AutoBlendWeights = {
      ...weights,
      edgeDetailWeight: Math.round(Math.min(0.85, weights.edgeDetailWeight + 0.18) * 100) / 100,
    };
    return {
      adjusted: true,
      weights: next,
      reason: 'Judge found output slightly soft with clean artifacts — boosted edge-detail blend.',
    };
  }
  return { adjusted: false, weights, reason: '' };
}
