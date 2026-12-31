import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { describe, expect, it } from 'vitest';
import { measureDiskUsage } from '../electron/maintenance';
import { clearThumbCache, getThumbCacheDir, thumbCacheKey } from '../electron/thumb-cache';
import { computeDiffHeatmapRgba } from '../src/lib/diff-map';
import {
  BUILTIN_MODELS,
  getModelGuideEntry,
  MODEL_GUIDE,
} from '../src/lib/models';
import {
  BUILTIN_RECIPES,
  createCustomRecipe,
  DEFAULT_SETTINGS,
  detectUpscaleMode,
  estimateJobDuration,
  needsPostProcess,
  pickJobConfigOverride,
  resolveJobSettings,
} from '../src/lib/engine';
import {
  applyColorMatchRgba,
  applyFilmGrainRgba,
  clampPct,
  computeChannelStats,
  detectFinishPreset,
  FINISH_PRESETS,
  hasPostPolish,
  hasPreProcess,
} from '../src/lib/image-ops';

describe('major updates', () => {
  it('detects pre-process and post-polish flags and clamps percentages', () => {
    expect(clampPct(-10)).toBe(0);
    expect(clampPct(140)).toBe(100);
    expect(clampPct(Number.NaN)).toBe(0);
    expect(clampPct(37.6)).toBe(38);

    expect(hasPreProcess({ preDenoise: 0, preDeblock: false, preDeblur: 0 })).toBe(false);
    expect(hasPreProcess({ preDenoise: 20 })).toBe(true);
    expect(hasPreProcess({ preDeblock: true })).toBe(true);
    expect(hasPreProcess({ preDeblur: 15 })).toBe(true);

    expect(hasPostPolish({ postColorMatch: false, postSharpen: 0, postGrain: 0 })).toBe(false);
    expect(hasPostPolish({ postColorMatch: true })).toBe(true);
    expect(hasPostPolish({ postSharpen: 10 })).toBe(true);
    expect(hasPostPolish({ postGrain: 8 })).toBe(true);

    expect(needsPostProcess({ postDownscale: false, format: 'png' })).toBe(false);
    expect(needsPostProcess({ postDownscale: false, format: 'png', postColorMatch: true })).toBe(true);
    expect(needsPostProcess({ postDownscale: false, format: 'png', postSharpen: 15 })).toBe(true);
    expect(needsPostProcess({ postDownscale: false, format: 'png', postGrain: 10 })).toBe(true);
  });

  it('color-matches shifted RGB output back toward reference input', () => {
    const ref = new Uint8Array([
      100, 120, 140, 255,
      120, 140, 160, 255,
      80, 100, 120, 255,
      140, 160, 180, 255,
    ]);
    // Shifted warmer (+30 R, -25 B)
    const out = new Uint8Array([
      130, 120, 115, 255,
      150, 140, 135, 255,
      110, 100, 95, 255,
      170, 160, 155, 255,
    ]);
    const refStats = computeChannelStats(ref);
    const outStats = computeChannelStats(out);
    expect(Math.abs(outStats.mean[0] - refStats.mean[0])).toBeCloseTo(30, 1);

    applyColorMatchRgba(out, refStats, outStats, 1.0);
    const fixedStats = computeChannelStats(out);
    expect(Math.abs(fixedStats.mean[0] - refStats.mean[0])).toBeLessThan(2);
    expect(Math.abs(fixedStats.mean[2] - refStats.mean[2])).toBeLessThan(2);
    // Alpha untouched
    expect(out[3]).toBe(255);
  });

  it('applies deterministic monochrome film grain without shifting alpha', () => {
    const a = new Uint8Array(4 * 16).fill(128);
    const b = new Uint8Array(4 * 16).fill(128);
    for (let i = 3; i < a.length; i += 4) {
      a[i] = 255;
      b[i] = 255;
    }
    applyFilmGrainRgba(a, 40, 42);
    applyFilmGrainRgba(b, 40, 42);
    expect(Array.from(a)).toEqual(Array.from(b));
    // Check monochrome (R==G==B per pixel) and changed values
    let changed = 0;
    for (let i = 0; i < a.length; i += 4) {
      expect(a[i]).toBe(a[i + 1]);
      expect(a[i + 1]).toBe(a[i + 2]);
      expect(a[i + 3]).toBe(255);
      if (a[i] !== 128) changed++;
    }
    expect(changed).toBeGreaterThan(4);
  });

  it('provides built-in recipes, creates custom recipes, and preserves pre/post overrides', () => {
    expect(BUILTIN_RECIPES.length).toBeGreaterThanOrEqual(4);
    const portrait = BUILTIN_RECIPES.find((r) => r.name === 'Portrait');
    expect(portrait).toBeDefined();
    expect(portrait!.patch.faceRestore).toBe(false);
    expect(portrait!.patch.postColorMatch).toBe(true);

    // Print 4x switches cleanly into Quality mode on BOTH NCNN and ONNX
    const print4x = BUILTIN_RECIPES.find((r) => r.name === 'Print 4x')!;
    const printState = { ...DEFAULT_SETTINGS, ...print4x.patch };
    expect(detectUpscaleMode(printState, 'ncnn')).toBe('quality');
    expect(detectUpscaleMode(printState, 'onnx')).toBe('quality');

    // Every Fast-based built-in recipe cleanly reports Fast mode on its target engine
    expect(detectUpscaleMode({ ...DEFAULT_SETTINGS, ...portrait!.patch }, 'onnx')).toBe('fast');
    expect(detectUpscaleMode({ ...DEFAULT_SETTINGS, ...BUILTIN_RECIPES.find((r) => r.name === 'Anime')!.patch }, 'ncnn')).toBe('fast');

    const custom = createCustomRecipe('My Warm Portrait', {
      ...DEFAULT_SETTINGS,
      preDenoise: 35,
      preDeblock: true,
      postColorMatch: true,
      postGrain: 15,
    });
    expect(custom.builtin).toBe(false);
    expect(custom.name).toBe('My Warm Portrait');

    const picked = pickJobConfigOverride(custom.patch);
    expect(picked.preDenoise).toBe(35);
    expect(picked.preDeblock).toBe(true);
    expect(picked.postColorMatch).toBe(true);
    expect(picked.postGrain).toBe(15);

    const resolved = resolveJobSettings(DEFAULT_SETTINGS, {
      configOverride: { preDenoise: 150, postSharpen: -10, postColorMatch: true },
    });
    expect(resolved.preDenoise).toBe(100);
    expect(resolved.postSharpen).toBe(0);
    expect(resolved.postColorMatch).toBe(true);
  });

  it('hashes, measures, and clears thumbnail cache cleanly', () => {
    const k1 = thumbCacheKey('C:\\a.png', 1000, 12345);
    const k2 = thumbCacheKey('C:\\a.png', 1000, 12345);
    const k3 = thumbCacheKey('C:\\a.png', 1000, 99999);
    expect(k1).toBe(k2);
    expect(k1).not.toBe(k3);

    const tmpUser = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-thumbs-test-'));
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-thumbs-tmp-'));
    try {
      const thumbDir = getThumbCacheDir(tmpUser);
      fs.mkdirSync(thumbDir, { recursive: true });
      fs.writeFileSync(path.join(thumbDir, `${k1}.webp`), Buffer.alloc(2048));
      const report = measureDiskUsage({ userDataDir: tmpUser, tempDir: tmpDir });
      expect(report.thumbs.bytes).toBe(2048);
      expect(report.thumbs.fileCount).toBe(1);
      expect(report.totalBytes).toBeGreaterThanOrEqual(2048);

      const cleared = clearThumbCache(tmpUser);
      expect(cleared.removed).toBe(1);
      expect(cleared.freedBytes).toBe(2048);
      expect(measureDiskUsage({ userDataDir: tmpUser, tempDir: tmpDir }).thumbs.bytes).toBe(0);
    } finally {
      fs.rmSync(tmpUser, { recursive: true, force: true });
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('covers every built-in model in MODEL_GUIDE with no stale IDs', () => {
    const builtinIds = BUILTIN_MODELS.map((m) => m.id).sort();
    const guideIds = MODEL_GUIDE.map((e) => e.modelId).sort();
    expect(guideIds).toEqual(builtinIds);
    for (const m of BUILTIN_MODELS) {
      const entry = getModelGuideEntry(m.id);
      expect(entry).toBeDefined();
      expect(entry!.bestFor.length).toBeGreaterThan(3);
      expect(entry!.summary.length).toBeGreaterThan(10);
    }
  });

  it('computes perceptual difference heatmap stats accurately', () => {
    const identical = new Uint8Array([100, 120, 140, 255, 50, 60, 70, 255]);
    const sameRes = computeDiffHeatmapRgba(identical, identical, 6);
    expect(sameRes.stats.avgDelta).toBe(0);
    expect(sameRes.stats.changedPct).toBe(0);
    expect(sameRes.stats.maxDelta).toBe(0);
    // Unchanged pixels map to cool dark charcoal (R=16, G=18, B=24)
    expect(Array.from(sameRes.rgba.slice(0, 4))).toEqual([16, 18, 24, 255]);

    const after = new Uint8Array([100, 120, 140, 255, 110, 120, 130, 255]);
    const diffRes = computeDiffHeatmapRgba(identical, after, 6);
    expect(diffRes.stats.changedPct).toBe(50);
    expect(diffRes.stats.avgDelta).toBeGreaterThan(20);
    expect(diffRes.stats.maxDelta).toBeGreaterThan(50);
    // Changed pixel is dramatically brighter than unchanged pixel
    const lumSame = diffRes.rgba[0] + diffRes.rgba[1] + diffRes.rgba[2];
    const lumDiff = diffRes.rgba[4] + diffRes.rgba[5] + diffRes.rgba[6];
    expect(lumDiff).toBeGreaterThan(lumSame + 250);
  });

  it('uses saved lastTileByGpuModel for pre-run ETA even before GPU name is known', () => {
    const stat = { width: 1752, height: 2336, bytes: 2_481_768 };
    const qualitySettings = {
      ...DEFAULT_SETTINGS,
      model: 'realesrgan-x4plus',
      qualityMode: true,
      tta: true,
      tileOverlap: 64,
      lastTileByGpuModel: {},
    };
    const est256 = estimateJobDuration(stat, qualitySettings);
    const est128 = estimateJobDuration(stat, {
      ...qualitySettings,
      lastTileByGpuModel: { 'amd radeon rx6500 xt::realesrgan-x4plus': 128 },
    });
    expect(est128.tiles).toBeGreaterThan(est256.tiles * 2);
    expect(est128.seconds).toBeGreaterThan(est256.seconds * 1.35);
    expect(est128.seconds).toBeGreaterThan(550); // Realistic ~10-12m on RX 6500 XT with TTA at tile=128
  });

  it('detects all simple Finish presets and falls back to custom on manual edits', () => {
    expect(detectFinishPreset(DEFAULT_SETTINGS)).toBe('none');
    for (const preset of FINISH_PRESETS) {
      expect(detectFinishPreset(preset.patch)).toBe(preset.id);
    }
    expect(detectFinishPreset({ ...FINISH_PRESETS[1].patch, postGrain: 33 })).toBe('custom');
  });
});
