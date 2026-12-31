import { describe, expect, it } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { cleanupTempFiles, isXscalarTempName, measureDiskUsage } from '../electron/maintenance';
import { WatchFolderService } from '../electron/watch-folder';
import {
  applyAffine,
  buildFeatheredFaceMask,
  estimateSimilarityTransform,
  FFHQ_512_LANDMARKS,
  invertAffine,
  nmsFaces,
  rgbaToSignedNchw,
  signedNchwToRgba,
} from '../src/lib/face-restore';
import {
  BUILTIN_MODELS,
  DEFAULT_ONNX_MODEL_ID,
  engineForModel,
  isLikelyFp16Model,
  nchwFloat32ToRgba,
  nextOnnxFallbackTileSize,
  ONNX_MODELS,
  rgbaToNchwFloat32,
} from '../src/lib/models';
import {
  auditTileSharpness,
  blendRgbaBuffers,
  buildArgs,
  clampCropRect,
  clampEnsembleWeight,
  clampJpgQuality,
  clampMonotonicProgress,
  computeComparisonExportLayout,
  computeJobOutputPath,
  computeOverallBatchProgress,
  computeTargetOutputSize,
  computePixelStats,
  computeShiftedTileGrid,
  computeTileGrid,
  DEFAULT_NAME_TEMPLATE,
  DEFAULT_SETTINGS,
  detectUpscaleMode,
  detectVulkanError,
  downscaleHalfSize,
  effectiveModelLabel,
  effectiveScale,
  estimateEtaSeconds,
  estimateJobDuration,
  estimateQueueDuration,
  featherAlpha,
  formatDuration,
  formatOutputName,
  getUpscaleModePatch,
  gpuModelKey,
  hasJobConfigOverride,
  isEnsembleActive,
  isImagePath,
  isLikelyGeneratedOutputName,
  isProgressOnlyLine,
  pickJobConfigOverride,
  resolveJobSettings,
  shouldSkipWatchFile,
  laplacianVariance,
  meanAbsLumaDiff,
  needsPostProcess,
  nextFallbackTileSize,
  nextQueued,
  normalizeRestoredJobs,
  normalizeThreads,
  outputPath,
  parseGpuName,
  parseProgress,
  removeCompleted,
  reorderItems,
  resolveCropSizeForTile,
  resolveEffectiveTileSize,
  RollingEtaEstimator,
  validateOutputStats,
} from '../src/lib/engine';

describe('engine', () => {
  it('builds exe args', () => {
    expect(buildArgs({ input: 'a.jpg', output: 'b.png' }, { ...DEFAULT_SETTINGS, tileSize: 256, tta: true }))
      .toEqual(['-i', 'a.jpg', '-o', 'b.png', '-n', 'realesrgan-x4plus', '-s', '4', '-f', 'png', '-j', '1:1:1', '-t', '256', '-x']);
  });

  it('omits tile when 0', () => {
    expect(buildArgs({ input: 'a', output: 'b' }, { ...DEFAULT_SETTINGS, tileSize: 0 })).not.toContain('-t');
  });

  it('output path windows + posix + templates', () => {
    expect(outputPath('C:\\pics\\sample.jpg', 'D:\\out', 'png', 4)).toBe('D:\\out\\sample_x4.png');
    expect(outputPath('/pics/sample.jpg', '', 'webp', 2)).toBe('/pics/sample_x2.webp');
    expect(
      outputPath('C:\\pics\\sample.jpg', 'D:\\out', 'png', 4, {
        model: 'realesrgan-x4plus',
        nameTemplate: DEFAULT_NAME_TEMPLATE,
      }),
    ).toBe('D:\\out\\sample_x4_realesrgan-x4plus.png');
    expect(
      outputPath('/pics/sample.png', '/out', 'webp', 3, {
        model: 'realesrgan-x4plus-anime',
        nameTemplate: '{name}_{model}_x{scale}.{ext}',
      }),
    ).toBe('/out/sample_realesrgan-x4plus-anime_x3.webp');
  });

  it('sanitizes invalid filename characters in output template', () => {
    expect(
      formatOutputName('photo', '{name}:x{scale}*{model}', {
        model: 'realesrgan-x4plus',
        scale: 4,
        format: 'jpg',
      }),
    ).toBe('photo_x4_realesrgan-x4plus.jpg');
  });

  it('image filter + queue', () => {
    expect(isImagePath('x.PNG')).toBe(true);
    expect(isImagePath('x.txt')).toBe(false);
    expect(
      nextQueued([
        { id: '1', input: 'a', output: 'b', status: 'done' },
        { id: '2', input: 'c', output: 'd', status: 'queued' },
      ])?.id,
    ).toBe('2');
  });

  it('parses Real-ESRGAN stderr progress and detects progress-only lines', () => {
    expect(parseProgress('0.00%\n12.50%\n')).toBe(12.5);
    expect(parseProgress('25.00%\r50.75%')).toBe(50.75);
    expect(parseProgress('[0 NVIDIA GPU]  queueC=2[8]')).toBeNull();
    expect(parseProgress('150.00%')).toBeNull();
    expect(parseProgress('100.00%')).toBe(100);
    expect(isProgressOnlyLine('42.50%')).toBe(true);
    expect(isProgressOnlyLine('[0 GPU] ready')).toBe(false);
  });

  it('estimates ETA and formats durations', () => {
    expect(estimateEtaSeconds(1, 5000)).toBeNull();
    expect(estimateEtaSeconds(50, 200)).toBeNull();
    expect(estimateEtaSeconds(100, 10000)).toBeNull();
    expect(estimateEtaSeconds(25, 10000)).toBe(30);
    expect(formatDuration(0)).toBe('0s');
    expect(formatDuration(45)).toBe('45s');
    expect(formatDuration(135)).toBe('2m 15s');
    expect(formatDuration(3720)).toBe('1h 02m');
    expect(formatDuration(null)).toBe('—');
    expect(computeOverallBatchProgress(0, 4, 50)).toBeCloseTo(12.5, 4);
    expect(computeOverallBatchProgress(1, 4, 50)).toBeCloseTo(37.5, 4);
    expect(computeOverallBatchProgress(4, 4, 100)).toBe(100);
    expect(computeOverallBatchProgress(0, 0, 50)).toBe(0);
    expect(clampMonotonicProgress(75, 0)).toBe(75);
    expect(clampMonotonicProgress(75, 42)).toBe(75);
    expect(clampMonotonicProgress(75, 88)).toBe(88);
    expect(clampMonotonicProgress(95, 100, 99)).toBe(99);
  });

  it('computes smooth rolling ETA ignoring cold-start warmup spikes', () => {
    const eta = new RollingEtaEstimator({ windowMs: 10_000, minWarmupMs: 1_000, minProgressDelta: 5, emaAlpha: 0.5 });
    // Cold start takes 30s to complete first tile (10%) — baseline only, no ETA yet
    expect(eta.update(0, 0)).toBeNull();
    expect(eta.update(10, 30_000)).toBeNull();
    // Steady-state tiles take 2s per 10% (rate = 5%/s). Naive elapsed/progress would say 160s!
    const e1 = eta.update(20, 32_000);
    expect(e1).toBe(16); // 80% remaining / 5%/s = 16s
    const e2 = eta.update(30, 34_000);
    expect(e2).toBe(15); // EMA of 16 and 14
    // Window trims old samples when rate changes (slows down to 2%/s -> 5s per 10%)
    eta.update(40, 39_000);
    eta.update(50, 44_000);
    const eSlow = eta.update(60, 49_000);
    // Remaining 40% at ~2%/s is ~20s (much higher than previous fast rate)
    expect(eSlow).toBeGreaterThan(16);
    expect(eSlow).toBeLessThanOrEqual(22);
    // Regression resets window cleanly
    expect(eta.update(15, 50_000)).toBeNull();
    expect(eta.update(100, 60_000)).toBeNull();

    // Default options produce ETA right away on large 108-tile images (~0.85% per tile)
    const big = new RollingEtaEstimator();
    expect(big.update(0.85, 4_000)).toBeNull(); // tile 1 baseline
    const bigEta = big.update(1.7, 7_000); // tile 2 (3s later, +0.85%)
    expect(bigEta).not.toBeNull();
    expect(bigEta!).toBeGreaterThan(300);
    expect(bigEta!).toBeLessThan(380);
  });

  it('reorders queue, removes completed, and normalizes restored jobs', () => {
    expect(reorderItems(['a', 'b', 'c'], 0, 2)).toEqual(['b', 'c', 'a']);
    expect(reorderItems(['a', 'b', 'c'], 2, 1)).toEqual(['a', 'c', 'b']);
    expect(reorderItems(['a', 'b'], -1, 1)).toEqual(['a', 'b']);

    const jobs = [
      { id: '1', input: 'a', output: 'b', status: 'done' as const },
      { id: '2', input: 'c', output: 'd', status: 'skipped' as const },
      { id: '3', input: 'e', output: 'f', status: 'running' as const, progress: 40, etaSeconds: 12 },
      { id: '4', input: 'g', output: 'h', status: 'error' as const },
    ];
    expect(removeCompleted(jobs).map((j) => j.id)).toEqual(['3', '4']);
    const restored = normalizeRestoredJobs(jobs);
    expect(restored[2]).toEqual({
      id: '3',
      input: 'e',
      output: 'f',
      status: 'queued',
      progress: undefined,
      etaSeconds: undefined,
    });
  });

  it('handles post-downscale 4x->2x and jpg quality helpers', () => {
    const ss = { ...DEFAULT_SETTINGS, scale: 2 as const, postDownscale: true, tileSize: 128 };
    expect(buildArgs({ input: 'a.png', output: 'tmp.png' }, ss, { format: 'png' }))
      .toEqual(['-i', 'a.png', '-o', 'tmp.png', '-n', 'realesrgan-x4plus', '-s', '4', '-f', 'png', '-j', '1:1:1', '-t', '128']);
    expect(effectiveScale(ss)).toBe(2);
    expect(effectiveScale({ ...DEFAULT_SETTINGS, scale: 3, postDownscale: false })).toBe(3);
    expect(effectiveScale({ ...DEFAULT_SETTINGS, scale: 4, postDownscale: true })).toBe(2);
    expect(needsPostProcess({ postDownscale: false, format: 'png' })).toBe(false);
    expect(needsPostProcess({ postDownscale: false, format: 'jpg' })).toBe(true);
    expect(needsPostProcess({ postDownscale: true, format: 'webp' })).toBe(true);
    expect(downscaleHalfSize(1024, 768)).toEqual({ width: 512, height: 384 });
    expect(downscaleHalfSize(1, 1)).toEqual({ width: 1, height: 1 });
    expect(computeTargetOutputSize(1752, 2336, 2)).toEqual({ width: 3504, height: 4672 });
    expect(computeTargetOutputSize(1752, 2336, 3)).toEqual({ width: 5256, height: 7008 });
    expect(computeTargetOutputSize(1752, 2336, 4)).toEqual({ width: 7008, height: 9344 });
    expect(clampJpgQuality(0)).toBe(1);
    expect(clampJpgQuality(150)).toBe(100);
    expect(clampJpgQuality(85.6)).toBe(86);
    expect(clampJpgQuality(Number.NaN)).toBe(DEFAULT_SETTINGS.jpgQuality);
    expect(normalizeThreads('2:2:2')).toBe('2:2:2');
    expect(normalizeThreads('bad')).toBe('1:1:1');
  });

  it('computes overlapped tile grid covering full image with valid overlaps', () => {
    const single = computeTileGrid(400, 300, 512, 96);
    expect(single).toHaveLength(1);
    expect(single[0]).toMatchObject({ x: 0, y: 0, width: 400, height: 300, overlapLeft: 0, overlapTop: 0 });

    const grid = computeTileGrid(1752, 2336, 512, 96);
    expect(grid.length).toBeGreaterThan(1);
    // First tile starts at (0,0), last tile ends flush at (1752, 2336)
    expect(grid[0].x).toBe(0);
    expect(grid[0].y).toBe(0);
    const last = grid[grid.length - 1];
    expect(last.x + last.width).toBe(1752);
    expect(last.y + last.height).toBe(2336);
    // Interior neighbors overlap by >= 96px
    const second = grid[1];
    expect(second.overlapLeft).toBeGreaterThanOrEqual(96);
    expect(featherAlpha(0, 96)).toBeLessThan(0.01);
    expect(featherAlpha(95, 96)).toBeGreaterThan(0.99);
    expect(featherAlpha(47.5, 96)).toBeCloseTo(0.5, 1);
  });

  it('detects Vulkan errors, halves tile sizes, and flags black/grey output', () => {
    expect(detectVulkanError('0.00%\nvkAllocateMemory failed -2')).toContain('vkAllocateMemory failed');
    expect(detectVulkanError('vkQueueSubmit failed -4')).toContain('vkQueueSubmit failed');
    expect(detectVulkanError('[0 GPU] fp16=1')).toBeNull();
    expect(nextFallbackTileSize(0)).toBe(256);
    expect(nextFallbackTileSize(256)).toBe(128);
    expect(nextFallbackTileSize(200)).toBe(128);
    expect(nextFallbackTileSize(128)).toBe(64);
    expect(nextFallbackTileSize(64)).toBe(32);
    expect(nextFallbackTileSize(32)).toBeNull();

    const black = new Uint8Array(16 * 16 * 4);
    for (let i = 3; i < black.length; i += 4) black[i] = 255;
    const grey = new Uint8Array(16 * 16 * 4).fill(128);
    const good = new Uint8Array(16 * 16 * 4);
    for (let i = 0; i < 16 * 16; i++) {
      const v = (i * 17) % 256;
      good[i * 4] = v;
      good[i * 4 + 1] = 255 - v;
      good[i * 4 + 2] = (v * 3) % 256;
      good[i * 4 + 3] = 255;
    }

    const inStats = computePixelStats(good, 'rgba');
    expect(validateOutputStats(computePixelStats(black, 'rgba'), inStats)).toMatch(/black/i);
    expect(validateOutputStats(computePixelStats(grey, 'rgba'), inStats)).toMatch(/grey|flat/i);
    expect(validateOutputStats(inStats, inStats)).toBeNull();
  });

  it('parses GPU name, persists tile size per GPU/model, computes shifted grid, and audits tile sharpness', () => {
    const gpu = parseGpuName('[0 AMD Radeon RX6500 XT]  queueC=1[4]  queueG=0[8]');
    expect(gpu).toBe('AMD Radeon RX6500 XT');
    const key = gpuModelKey(gpu!, 'realesrgan-x4plus');
    expect(
      resolveEffectiveTileSize(
        { tileSize: 256, model: 'realesrgan-x4plus', qualityMode: false, lastTileByGpuModel: { [key]: 128 } },
        gpu,
      ),
    ).toBe(128);
    expect(
      resolveEffectiveTileSize(
        { tileSize: 0, model: 'realesrgan-x4plus', qualityMode: false, lastTileByGpuModel: { [key]: 64 } },
        gpu,
      ),
    ).toBe(64);

    const shifted = computeShiftedTileGrid(1752, 2336, 576, 128);
    expect(shifted[0].x).toBe(0);
    expect(shifted[shifted.length - 1].x + shifted[shifted.length - 1].width).toBe(1752);
    expect(shifted[1].x).toBeGreaterThan(0);

    // Sharp checkerboard vs flat image Laplacian variance
    const flat = new Uint8Array(16 * 16 * 4).fill(128);
    const sharp = new Uint8Array(16 * 16 * 4);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const v = (x + y) % 2 === 0 ? 255 : 0;
        const o = (y * 16 + x) * 4;
        sharp[o] = sharp[o + 1] = sharp[o + 2] = v;
        sharp[o + 3] = 255;
      }
    }
    expect(laplacianVariance(flat, 16, 16, 'rgba')).toBe(0);
    expect(laplacianVariance(sharp, 16, 16, 'rgba')).toBeGreaterThan(10000);
    expect(meanAbsLumaDiff(flat, flat, 'rgba')).toBe(0);
    expect(meanAbsLumaDiff(flat, sharp, 'rgba')).toBeGreaterThan(100);

    // Zero-internal-tiling crop clamping keeps cropSize <= exeTileSize
    expect(resolveCropSizeForTile(256, 64)).toEqual({ cropSize: 256, overlap: 64 });
    expect(resolveCropSizeForTile(256, 128)).toEqual({ cropSize: 256, overlap: 128 });
    expect(resolveCropSizeForTile(128, 128)).toEqual({ cropSize: 128, overlap: 64 });
    expect(resolveCropSizeForTile(0, 64)).toEqual({ cropSize: 256, overlap: 64 });

    // Audit flags blurry tile and high overlap disagreement
    const flags = auditTileSharpness([
      { index: 0, col: 0, row: 0, inLapVar: 20, outLapVar: 80, maxOverlapDiff: 1.5 },
      { index: 1, col: 1, row: 0, inLapVar: 20, outLapVar: 10, maxOverlapDiff: 2.0 },
      { index: 2, col: 0, row: 1, inLapVar: 20, outLapVar: 85, maxOverlapDiff: 19.2 },
    ]);
    expect(flags.map((f) => f.index)).toEqual([1, 2]);
    expect(flags[0].reasons.join(' ')).toMatch(/sharpness drop/i);
    expect(flags[1].reasons.join(' ')).toMatch(/overlap disagreement/i);
  });

  it('unifies NCNN and ONNX model registry and converts/validates NCHW float32 tensors', () => {
    expect(DEFAULT_ONNX_MODEL_ID).toBe('4xPurePhoto-RealPLSKR');
    expect(engineForModel('realesrgan-x4plus')).toBe('ncnn');
    expect(engineForModel('4xPurePhoto-RealPLSKR')).toBe('onnx');
    expect(engineForModel('4x-UltraSharpV2_Lite')).toBe('onnx');
    expect(engineForModel('4x-UltraSharpV2')).toBe('onnx');
    expect(engineForModel('4xNomos2_hq_dat2')).toBe('onnx');
    expect(BUILTIN_MODELS.some((m) => m.id === 'ultrasharp-4x')).toBe(true);
    expect(ONNX_MODELS.filter((m) => m.nonCommercial).map((m) => m.id)).toEqual([
      '4x-UltraSharpV2_Lite',
      '4x-UltraSharpV2',
    ]);
    expect(isLikelyFp16Model({ id: 'custom-dat2-fp16', fileName: 'x.onnx' })).toBe(true);
    expect(isLikelyFp16Model({ id: '4xPurePhoto-RealPLSKR', precision: 'fp32' })).toBe(false);
    expect(nextOnnxFallbackTileSize(512)).toBe(256);
    expect(nextOnnxFallbackTileSize(256)).toBe(128);
    expect(nextOnnxFallbackTileSize(128)).toBe(64);
    expect(nextOnnxFallbackTileSize(64)).toBeNull();

    // Roundtrip RGBA -> NCHW Float32 -> RGBA
    const rgba = new Uint8Array([
      255, 0, 128, 255,
      10, 200, 50, 255,
    ]);
    const chw = rgbaToNchwFloat32(rgba, 2, 1);
    expect(chw[0]).toBeCloseTo(1, 4);
    expect(chw[2]).toBeCloseTo(0, 4);
    expect(chw[4]).toBeCloseTo(128 / 255, 4);
    const back = nchwFloat32ToRgba(chw, 2, 1);
    expect(back.hasNonFinite).toBe(false);
    expect([...back.buffer]).toEqual([...rgba]);

    // NaN / Infinity detection
    chw[1] = Number.NaN;
    const bad = nchwFloat32ToRgba(chw, 2, 1);
    expect(bad.hasNonFinite).toBe(true);
    expect(bad.nonFiniteCount).toBe(1);
  });

  it('resolves per-image config overrides without affecting shared global settings', () => {
    const base = {
      ...DEFAULT_SETTINGS,
      model: '4xPurePhoto-RealPLSKR',
      format: 'png' as const,
      scale: 4 as const,
      outputDir: 'C:\\out',
    };
    const plainJob = { configOverride: undefined };
    expect(hasJobConfigOverride(plainJob)).toBe(false);
    expect(resolveJobSettings(base, plainJob)).toBe(base);

    const patch = pickJobConfigOverride({
      model: 'ultramix-balanced-4x',
      format: 'jpg',
      jpgQuality: 150,
      postDownscale: true,
      threads: 'bad',
      exePath: 'C:\\should-ignore.exe',
    });
    expect('exePath' in patch).toBe(false);

    const customJob = { configOverride: patch };
    expect(hasJobConfigOverride(customJob)).toBe(true);
    const resolved = resolveJobSettings(base, customJob);
    expect(resolved.model).toBe('ultramix-balanced-4x');
    expect(resolved.format).toBe('jpg');
    expect(resolved.jpgQuality).toBe(100);
    expect(resolved.threads).toBe('1:1:1');
    expect(resolved.exePath).toBe(base.exePath);
    expect(base.model).toBe('4xPurePhoto-RealPLSKR');

    expect(computeJobOutputPath('C:\\in\\portrait.png', base, plainJob)).toBe(
      'C:\\out\\portrait_x4_4xPurePhoto-RealPLSKR.png',
    );
    expect(computeJobOutputPath('C:\\in\\portrait.png', base, customJob)).toBe(
      'C:\\out\\portrait_x2_ultramix-balanced-4x.jpg',
    );
  });

  it('aligns 5-point face landmarks, builds feathered mask, applies NMS, and converts signed tensors', () => {
    // Rotate, scale, and shift FFHQ landmarks, then recover inverse accurately
    const cos = Math.cos(0.18);
    const sin = Math.sin(0.18);
    const scale = 1.75;
    const srcPts = FFHQ_512_LANDMARKS.map((p) => ({
      x: scale * (cos * p.x - sin * p.y) + 120,
      y: scale * (sin * p.x + cos * p.y) + 80,
    }));
    const toAligned = estimateSimilarityTransform(srcPts, FFHQ_512_LANDMARKS);
    const back = invertAffine(toAligned);
    for (let i = 0; i < 5; i++) {
      const mapped = applyAffine(toAligned, srcPts[i]);
      expect(mapped.x).toBeCloseTo(FFHQ_512_LANDMARKS[i].x, 3);
      expect(mapped.y).toBeCloseTo(FFHQ_512_LANDMARKS[i].y, 3);
      const orig = applyAffine(back, mapped);
      expect(orig.x).toBeCloseTo(srcPts[i].x, 3);
      expect(orig.y).toBeCloseTo(srcPts[i].y, 3);
    }

    const mask = buildFeatheredFaceMask(64);
    expect(mask[0]).toBe(0);
    expect(mask[32 * 64 + 32]).toBe(1);
    expect(mask[32 * 64 + 63]).toBe(0);

    const lms: [
      { x: number; y: number },
      { x: number; y: number },
      { x: number; y: number },
      { x: number; y: number },
      { x: number; y: number },
    ] = [srcPts[0], srcPts[1], srcPts[2], srcPts[3], srcPts[4]];
    const kept = nmsFaces([
      { bbox: { x: 10, y: 10, width: 100, height: 100 }, score: 0.95, landmarks: lms },
      { bbox: { x: 15, y: 12, width: 98, height: 98 }, score: 0.80, landmarks: lms },
      { bbox: { x: 300, y: 10, width: 90, height: 90 }, score: 0.90, landmarks: lms },
    ]);
    expect(kept).toHaveLength(2);
    expect(kept[0].score).toBe(0.95);
    expect(kept[1].score).toBe(0.90);

    const rgba = new Uint8Array([0, 255, 128, 255]);
    const signed = rgbaToSignedNchw(rgba, 1, 1);
    expect(signed[0]).toBeCloseTo(-1, 3);
    expect(signed[1]).toBeCloseTo(1, 3);
    const rt = signedNchwToRgba(signed, 1, 1);
    expect(rt.hasNonFinite).toBe(false);
    expect([...rt.buffer]).toEqual([0, 255, 128, 255]);

    signed[2] = Number.NaN;
    expect(signedNchwToRgba(signed, 1, 1).hasNonFinite).toBe(true);
  });

  it('blends ensemble dual-model RGBA buffers and supports per-image ensemble overrides', () => {
    expect(clampEnsembleWeight(-0.5)).toBe(0);
    expect(clampEnsembleWeight(1.5)).toBe(1);
    expect(clampEnsembleWeight(Number.NaN)).toBe(0.5);

    const single = { ...DEFAULT_SETTINGS, model: '4xPurePhoto-RealPLSKR', ensembleEnabled: false, ensembleSecondaryModel: 'realesrgan-x4plus' };
    expect(isEnsembleActive(single)).toBe(false);
    expect(effectiveModelLabel(single)).toBe('4xPurePhoto-RealPLSKR');

    const sameModel = { ...single, ensembleEnabled: true, ensembleSecondaryModel: '4xPurePhoto-RealPLSKR' };
    expect(isEnsembleActive(sameModel)).toBe(false);

    const blend = { ...single, ensembleEnabled: true, ensembleSecondaryModel: 'realesrgan-x4plus', ensembleWeight: 0.7 };
    expect(isEnsembleActive(blend)).toBe(true);
    expect(effectiveModelLabel(blend)).toBe('4xPurePhoto-RealPLSKR+realesrgan-x4plus');
    expect(computeJobOutputPath('C:\\in\\p.png', single, { configOverride: pickJobConfigOverride(blend) }))
      .toContain('p_x4_4xPurePhoto-RealPLSKR+realesrgan-x4plus.png');

    const bufA = new Uint8Array([100, 200, 0, 255]);
    const bufB = new Uint8Array([200, 100, 100, 255]);
    expect([...blendRgbaBuffers(bufA, bufB, 0.75)]).toEqual([125, 175, 25, 255]);
    expect([...blendRgbaBuffers(bufA, bufB, 1)]).toEqual([100, 200, 0, 255]);
    expect([...blendRgbaBuffers(bufA, bufB, 0)]).toEqual([200, 100, 100, 255]);
  });

  it('clamps 256x256 crop preview rectangles cleanly inside image bounds', () => {
    expect(clampCropRect(100, 100, 256, 1000, 800)).toEqual({ left: 100, top: 100, width: 256, height: 256 });
    expect(clampCropRect(-50, -20, 256, 1000, 800)).toEqual({ left: 0, top: 0, width: 256, height: 256 });
    expect(clampCropRect(950, 750, 256, 1000, 800)).toEqual({ left: 744, top: 544, width: 256, height: 256 });
    expect(clampCropRect(10, 10, 256, 120, 180)).toEqual({ left: 0, top: 0, width: 120, height: 180 });
  });

  it('computes slider and side-by-side comparison export layouts', () => {
    const slider = computeComparisonExportLayout({
      mode: 'slider',
      beforeW: 500,
      beforeH: 1000,
      afterW: 2000,
      afterH: 4000,
      splitPct: 40,
      includeLabels: true,
      maxDimension: 2048,
    });
    expect(slider.width).toBe(1024);
    expect(slider.height).toBe(2048);
    expect(slider.headerHeight).toBe(0);
    expect(slider.splitX).toBe(Math.round(0.4 * 1024));

    const sbs = computeComparisonExportLayout({
      mode: 'sbs',
      beforeW: 400,
      beforeH: 400,
      afterW: 1600,
      afterH: 1600,
      splitPct: 50,
      includeLabels: true,
      maxDimension: 2048,
    });
    expect(sbs.width).toBeLessThanOrEqual(2048);
    expect(sbs.headerHeight).toBeGreaterThanOrEqual(40);
    expect(sbs.beforeRect.h).toBe(sbs.afterRect.h);
    expect(sbs.afterRect.x).toBe(sbs.beforeRect.w + sbs.gap);
  });

  it('measures disk usage and cleans only xscalar-* temp entries', () => {
    expect(isXscalarTempName('xscalar-tiles-abc')).toBe(true);
    expect(isXscalarTempName('XSCALAR-ensemble-123')).toBe(true);
    expect(isXscalarTempName('other-app-temp')).toBe(false);

    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-test-maint-'));
    const userDataDir = path.join(root, 'userData');
    const tempDir = path.join(root, 'temp');
    try {
      fs.mkdirSync(path.join(userDataDir, 'models', 'onnx'), { recursive: true });
      fs.writeFileSync(path.join(userDataDir, 'models', 'onnx', 'a.onnx'), Buffer.alloc(1024));
      fs.mkdirSync(path.join(tempDir, 'xscalar-tiles-1'), { recursive: true });
      fs.writeFileSync(path.join(tempDir, 'xscalar-tiles-1', 't.png'), Buffer.alloc(512));
      fs.writeFileSync(path.join(tempDir, 'unrelated.tmp'), Buffer.alloc(256));

      const before = measureDiskUsage({ userDataDir, tempDir });
      expect(before.onnxModels.bytes).toBe(1024);
      expect(before.temp.bytes).toBe(512);
      expect(before.totalBytes).toBe(1536);

      const cleaned = cleanupTempFiles({ userDataDir, tempDir });
      expect(cleaned.freedBytes).toBe(512);
      expect(cleaned.removedEntries).toBe(1);
      expect(cleaned.skippedProtected).toBe(0);
      expect(cleaned.usage.temp.bytes).toBe(0);
      expect(fs.existsSync(path.join(tempDir, 'unrelated.tmp'))).toBe(true);

      // Resumable tile dirs referenced by errored jobs must NOT be deleted
      const protectedDir = path.join(tempDir, 'xscalar-tiles-keepme');
      fs.mkdirSync(protectedDir, { recursive: true });
      fs.writeFileSync(path.join(protectedDir, 'out-0.png'), Buffer.alloc(128));
      const keptRun = cleanupTempFiles({ userDataDir, tempDir, protectedPaths: [protectedDir] });
      expect(keptRun.removedEntries).toBe(0);
      expect(keptRun.skippedProtected).toBe(1);
      expect(fs.existsSync(protectedDir)).toBe(true);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('guards Watch Folder mode against duplicates, non-images, and output loops', async () => {
    expect(isLikelyGeneratedOutputName('photo_x4_4xPurePhoto-RealPLSKR.png')).toBe(true);
    expect(isLikelyGeneratedOutputName('photo_x2.jpg')).toBe(true);
    expect(isLikelyGeneratedOutputName('photo_x4_a+b.png')).toBe(true);
    expect(isLikelyGeneratedOutputName('frame_x2_raw_001.png')).toBe(false);
    expect(isLikelyGeneratedOutputName('vacation_portrait.png')).toBe(false);

    expect(
      shouldSkipWatchFile({
        filePath: 'C:\\watch\\notes.txt',
        watchDir: 'C:\\watch',
      }),
    ).toBe(true);
    expect(
      shouldSkipWatchFile({
        filePath: 'C:\\watch\\out\\photo.png',
        watchDir: 'C:\\watch',
        outputDir: 'C:\\watch\\out',
      }),
    ).toBe(true);
    expect(
      shouldSkipWatchFile({
        filePath: 'C:\\watch\\photo_x4_realesrgan-x4plus.png',
        watchDir: 'C:\\watch',
        outputDir: '',
      }),
    ).toBe(true);
    expect(
      shouldSkipWatchFile({
        filePath: 'C:\\watch\\new_shot.png',
        watchDir: 'C:\\watch',
        outputDir: 'C:\\watch\\out',
      }),
    ).toBe(false);

    // WatchFolderService skips pre-existing files, buffers while paused, and flushes on resume
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-test-watch-'));
    const received: string[] = [];
    const watcher = new WatchFolderService(
      {
        onFile: (f) => received.push(path.basename(f)),
        onStatus: () => {},
      },
      { stabilityIntervalMs: 120, requiredStableChecks: 2, pollIntervalMs: 500 },
    );
    try {
      fs.writeFileSync(path.join(tmp, 'old.png'), Buffer.alloc(128));
      watcher.start(tmp, { ignoreExisting: true });
      watcher.pause();
      fs.writeFileSync(path.join(tmp, 'drop1.png'), Buffer.alloc(256));
      await new Promise((r) => setTimeout(r, 900));
      expect(received).toEqual([]);
      expect(watcher.getStatus().bufferedCount).toBe(1);
      watcher.resume();
      expect(received).toEqual(['drop1.png']);
      expect(watcher.getStatus().bufferedCount).toBe(0);
    } finally {
      watcher.stop();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('detects and applies Fast, Quality, Auto, and Custom upscale modes across engines', () => {
    // Fresh defaults start cleanly in Fast mode on both engines
    expect(detectUpscaleMode(DEFAULT_SETTINGS, 'ncnn')).toBe('fast');
    expect(detectUpscaleMode(DEFAULT_SETTINGS, 'onnx')).toBe('fast');

    // Quality preset applies and detects cleanly on both engines
    const quality = { ...DEFAULT_SETTINGS, ...getUpscaleModePatch('quality') };
    expect(quality.qualityMode).toBe(true);
    expect(quality.tta).toBe(true);
    expect(quality.tileOverlap).toBe(64);
    expect(quality.onnxTileSize).toBe(256);
    expect(quality.onnxOverlap).toBe(32);
    expect(quality.autoMode).toBe(false);
    expect(quality.ensembleEnabled).toBe(false);
    expect(detectUpscaleMode(quality, 'ncnn')).toBe('quality');
    expect(detectUpscaleMode(quality, 'onnx')).toBe('quality');

    // Auto preset clears quality/TTA/ensemble so Auto Mode runs its smart 2-model blend quickly
    const auto = { ...quality, ...getUpscaleModePatch('auto') };
    expect(auto.autoMode).toBe(true);
    expect(auto.qualityMode).toBe(false);
    expect(auto.tta).toBe(false);
    expect(detectUpscaleMode(auto, 'ncnn')).toBe('auto');
    expect(detectUpscaleMode(auto, 'onnx')).toBe('auto');

    // Fast preset resets back from Auto or Quality cleanly
    const fast = { ...auto, ...getUpscaleModePatch('fast') };
    expect(detectUpscaleMode(fast, 'ncnn')).toBe('fast');
    expect(detectUpscaleMode(fast, 'onnx')).toBe('fast');

    // Manual advanced tweaks surface as Custom
    expect(detectUpscaleMode({ ...fast, shiftedPass: true }, 'ncnn')).toBe('custom');
    expect(detectUpscaleMode({ ...fast, ensembleEnabled: true }, 'onnx')).toBe('custom');
    expect(detectUpscaleMode({ ...fast, tta: true }, 'ncnn')).toBe('custom');
    expect(detectUpscaleMode({ ...fast, onnxTileSize: 192 }, 'onnx')).toBe('custom');

    // All mode patch keys survive pickJobConfigOverride for per-image overrides
    const patch = getUpscaleModePatch('quality');
    expect(pickJobConfigOverride(patch)).toEqual(patch);
  });

  it('estimates pre-run duration across modes, models, and history calibration', () => {
    const stat = { width: 1752, height: 2336, bytes: 1_500_000 };
    const fastNcnn = { ...DEFAULT_SETTINGS, model: 'realesrgan-x4plus' };
    const qualNcnn = { ...fastNcnn, ...getUpscaleModePatch('quality') };
    const estFast = estimateJobDuration(stat, fastNcnn);
    const estQual = estimateJobDuration(stat, qualNcnn);
    expect(estFast.seconds).toBeGreaterThan(10);
    expect(estFast.tiles).toBeGreaterThan(20);
    expect(estQual.seconds).toBeGreaterThan(estFast.seconds * 2.5);
    expect(estFast.lowSeconds).toBeLessThan(estFast.seconds);
    expect(estFast.highSeconds).toBeGreaterThan(estFast.seconds);
    expect(estFast.basis).toBe('estimated');

    // DAT2 transformer ONNX model estimates much slower than RealPLKSR
    const estPlksr = estimateJobDuration(stat, { ...DEFAULT_SETTINGS, model: '4xPurePhoto-RealPLSKR' });
    const estDat2 = estimateJobDuration(stat, { ...DEFAULT_SETTINGS, model: '4x-UltraSharpV2' });
    expect(estDat2.seconds).toBeGreaterThan(estPlksr.seconds * 3);

    // Calibrates using recent completed history items with elapsedMs
    const hist = [
      {
        at: new Date().toISOString(),
        count: 1,
        model: 'realesrgan-x4plus',
        engine: 'ncnn' as const,
        scale: 4 as const,
        items: [{ input: 'a.jpg', output: 'b.png', status: 'done' as const, inStat: stat, elapsedMs: 120_000 }],
      },
    ];
    const estCal = estimateJobDuration(stat, fastNcnn, { history: hist });
    expect(estCal.basis).toBe('calibrated');
    expect(estCal.sampleCount).toBe(1);
    expect(estCal.seconds).toBeGreaterThan(estFast.seconds);

    // Queue estimate sums all jobs and returns null on empty queue
    expect(estimateQueueDuration([], fastNcnn)).toBeNull();
    const qEst = estimateQueueDuration([{ inStat: stat }, { inStat: stat }], fastNcnn);
    expect(qEst!.seconds).toBe(estFast.seconds * 2);
  });
});
