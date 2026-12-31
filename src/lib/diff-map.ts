export interface DiffHeatmapStats {
  avgDelta: number;
  changedPct: number;
  maxDelta: number;
}

export interface DiffHeatmapResult {
  rgba: Uint8ClampedArray;
  stats: DiffHeatmapStats;
}

// Darkroom thermal ramp: unchanged (cool dark charcoal) -> subtle (slate blue)
// -> clear enhancement (gold) -> strong detail (terracotta) -> maximum (ivory)
const RAMP: readonly [number, number, number, number][] = [
  [0.0, 16, 18, 24],
  [0.25, 43, 76, 126],
  [0.55, 212, 168, 83],
  [0.8, 224, 113, 74],
  [1.0, 255, 243, 214],
];

function sampleRamp(t: number): [number, number, number] {
  const x = t <= 0 ? 0 : t >= 1 ? 1 : t;
  for (let i = 0; i < RAMP.length - 1; i++) {
    const [t0, r0, g0, b0] = RAMP[i];
    const [t1, r1, g1, b1] = RAMP[i + 1];
    if (x >= t0 && x <= t1) {
      const f = (x - t0) / Math.max(1e-6, t1 - t0);
      return [
        Math.round(r0 + (r1 - r0) * f),
        Math.round(g0 + (g1 - g0) * f),
        Math.round(b0 + (b1 - b0) * f),
      ];
    }
  }
  const last = RAMP[RAMP.length - 1];
  return [last[1], last[2], last[3]];
}

/**
 * Computes an amplified perceptual RGB difference heatmap between two equal-sized RGBA buffers.
 * Helps users immediately see where upscaling added texture, sharpness, or color shifts.
 */
export function computeDiffHeatmapRgba(
  beforeRgba: Uint8ClampedArray | Uint8Array,
  afterRgba: Uint8ClampedArray | Uint8Array,
  gain = 6,
): DiffHeatmapResult {
  const len = Math.min(beforeRgba.length, afterRgba.length);
  const pixelCount = Math.floor(len / 4);
  const out = new Uint8ClampedArray(pixelCount * 4);
  if (pixelCount <= 0) {
    return { rgba: out, stats: { avgDelta: 0, changedPct: 0, maxDelta: 0 } };
  }

  const safeGain = Number.isFinite(gain) && gain > 0 ? Math.min(32, Math.max(1, gain)) : 6;
  let sumDelta = 0;
  let maxDelta = 0;
  let changed = 0;

  for (let i = 0; i < pixelCount * 4; i += 4) {
    const dr = Math.abs(afterRgba[i] - beforeRgba[i]);
    const dg = Math.abs(afterRgba[i + 1] - beforeRgba[i + 1]);
    const db = Math.abs(afterRgba[i + 2] - beforeRgba[i + 2]);
    // Perceptual weighted delta blended gently with max channel delta so tint shifts show too
    const lumaDelta = Math.sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db);
    const maxCh = Math.max(dr, dg, db);
    const delta = lumaDelta * 0.65 + maxCh * 0.35;

    sumDelta += delta;
    if (delta > maxDelta) maxDelta = delta;
    if (delta >= 4) changed++;

    const [r, g, b] = sampleRamp((delta * safeGain) / 255);
    out[i] = r;
    out[i + 1] = g;
    out[i + 2] = b;
    out[i + 3] = 255;
  }

  return {
    rgba: out,
    stats: {
      avgDelta: Math.round((sumDelta / pixelCount) * 10) / 10,
      changedPct: Math.round((changed / pixelCount) * 1000) / 10,
      maxDelta: Math.round(maxDelta * 10) / 10,
    },
  };
}

export const DIFF_GAIN_OPTIONS = [2, 4, 6, 10, 16] as const;
