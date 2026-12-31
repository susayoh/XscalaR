export interface PreProcessOptions {
  preDenoise: number;
  preDeblock: boolean;
  preDeblur: number;
}

export interface PostPolishOptions {
  postColorMatch: boolean;
  postSharpen: number;
  postGrain: number;
}

export interface ChannelStats {
  mean: [number, number, number];
  std: [number, number, number];
}

export function clampPct(value: number | undefined): number {
  if (value == null || !Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
}

export function hasPreProcess(opts: Partial<PreProcessOptions>): boolean {
  return clampPct(opts.preDenoise) > 0 || Boolean(opts.preDeblock) || clampPct(opts.preDeblur) > 0;
}

export function hasPostPolish(opts: Partial<PostPolishOptions>): boolean {
  return Boolean(opts.postColorMatch) || clampPct(opts.postSharpen) > 0 || clampPct(opts.postGrain) > 0;
}

export type FinishPresetId = 'none' | 'natural' | 'crisp' | 'restore' | 'film';

export interface FinishPreset {
  id: FinishPresetId;
  label: string;
  summary: string;
  patch: PreProcessOptions & PostPolishOptions;
}

export const FINISH_PRESETS: readonly FinishPreset[] = [
  {
    id: 'none',
    label: 'None',
    summary: 'Raw model output with no extra cleanup or polish.',
    patch: { preDenoise: 0, preDeblock: false, preDeblur: 0, postColorMatch: false, postSharpen: 0, postGrain: 0 },
  },
  {
    id: 'natural',
    label: 'Natural',
    summary: 'Keeps original colors with light grain so skin doesn’t look plastic.',
    patch: { preDenoise: 0, preDeblock: false, preDeblur: 0, postColorMatch: true, postSharpen: 0, postGrain: 12 },
  },
  {
    id: 'crisp',
    label: 'Crisp',
    summary: 'Keeps original colors and adds gentle edge sharpness.',
    patch: { preDenoise: 0, preDeblock: false, preDeblur: 0, postColorMatch: true, postSharpen: 18, postGrain: 0 },
  },
  {
    id: 'restore',
    label: 'Restore',
    summary: 'Cleans JPEG blocks and noise first, matches colors, and lightly sharpens.',
    patch: { preDenoise: 25, preDeblock: true, preDeblur: 0, postColorMatch: true, postSharpen: 10, postGrain: 0 },
  },
  {
    id: 'film',
    label: 'Film',
    summary: 'Matches colors with subtle organic film grain for an editorial look.',
    patch: { preDenoise: 0, preDeblock: false, preDeblur: 0, postColorMatch: true, postSharpen: 0, postGrain: 25 },
  },
] as const;

export function detectFinishPreset(opts: Partial<PreProcessOptions & PostPolishOptions>): FinishPresetId | 'custom' {
  const cur = {
    preDenoise: clampPct(opts.preDenoise),
    preDeblock: Boolean(opts.preDeblock),
    preDeblur: clampPct(opts.preDeblur),
    postColorMatch: Boolean(opts.postColorMatch),
    postSharpen: clampPct(opts.postSharpen),
    postGrain: clampPct(opts.postGrain),
  };
  for (const p of FINISH_PRESETS) {
    if (
      cur.preDenoise === p.patch.preDenoise &&
      cur.preDeblock === p.patch.preDeblock &&
      cur.preDeblur === p.patch.preDeblur &&
      cur.postColorMatch === p.patch.postColorMatch &&
      cur.postSharpen === p.patch.postSharpen &&
      cur.postGrain === p.patch.postGrain
    ) {
      return p.id;
    }
  }
  return 'custom';
}

export function computeChannelStats(rgba: Uint8Array | Buffer): ChannelStats {
  const count = Math.floor(rgba.length / 4);
  if (count <= 0) {
    return { mean: [0, 0, 0], std: [1, 1, 1] };
  }
  let sr = 0;
  let sg = 0;
  let sb = 0;
  for (let i = 0; i < count * 4; i += 4) {
    sr += rgba[i];
    sg += rgba[i + 1];
    sb += rgba[i + 2];
  }
  const mr = sr / count;
  const mg = sg / count;
  const mb = sb / count;

  let vr = 0;
  let vg = 0;
  let vb = 0;
  for (let i = 0; i < count * 4; i += 4) {
    const dr = rgba[i] - mr;
    const dg = rgba[i + 1] - mg;
    const db = rgba[i + 2] - mb;
    vr += dr * dr;
    vg += dg * dg;
    vb += db * db;
  }
  return {
    mean: [mr, mg, mb],
    std: [
      Math.max(1, Math.sqrt(vr / count)),
      Math.max(1, Math.sqrt(vg / count)),
      Math.max(1, Math.sqrt(vb / count)),
    ],
  };
}

/**
 * Matches RGB mean and spread of the upscaled output back toward the reference input,
 * clamped safely to prevent wild color shifts or clipping.
 */
export function applyColorMatchRgba(
  rgba: Uint8Array | Buffer,
  refStats: ChannelStats,
  outStats: ChannelStats,
  strength = 0.85,
): void {
  const s = Math.max(0, Math.min(1, strength));
  if (s <= 0) return;
  const gain: [number, number, number] = [0, 1, 2].map((c) => {
    const raw = refStats.std[c] / Math.max(1, outStats.std[c]);
    return Math.max(0.75, Math.min(1.35, raw));
  }) as [number, number, number];

  for (let i = 0; i < rgba.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const orig = rgba[i + c];
      const matched = (orig - outStats.mean[c]) * gain[c] + refStats.mean[c];
      const blended = orig * (1 - s) + matched * s;
      rgba[i + c] = Math.max(0, Math.min(255, Math.round(blended)));
    }
  }
}

/**
 * Adds subtle monochrome film grain (reduces overly plastic look on skin/skies)
 * using a fast deterministic PRNG so outputs are reproducible.
 */
export function applyFilmGrainRgba(
  rgba: Uint8Array | Buffer,
  amountPct: number,
  seed = 1337,
): void {
  const pct = clampPct(amountPct);
  if (pct <= 0) return;
  // Scale: 100% -> roughly +/-14 luma levels
  const amplitude = (pct / 100) * 14;
  let state = seed >>> 0;
  for (let i = 0; i < rgba.length; i += 4) {
    // Fast xorshift32
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const u1 = ((state >>> 0) / 0xffffffff) - 0.5;
    // Slight triangular distribution for smoother organic grain
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const u2 = ((state >>> 0) / 0xffffffff) - 0.5;
    const delta = (u1 + u2) * amplitude;
    rgba[i] = Math.max(0, Math.min(255, Math.round(rgba[i] + delta)));
    rgba[i + 1] = Math.max(0, Math.min(255, Math.round(rgba[i + 1] + delta)));
    rgba[i + 2] = Math.max(0, Math.min(255, Math.round(rgba[i + 2] + delta)));
  }
}
