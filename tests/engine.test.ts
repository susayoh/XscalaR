import { describe, expect, it } from 'vitest';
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
  buildArgs,
  clampJpgQuality,
  computeJobOutputPath,
  computePixelStats,
  computeShiftedTileGrid,
  computeTileGrid,
  DEFAULT_NAME_TEMPLATE,
  DEFAULT_SETTINGS,
  detectVulkanError,
  downscaleHalfSize,
  effectiveScale,
  estimateEtaSeconds,
  featherAlpha,
  formatDuration,
  formatOutputName,
  gpuModelKey,
  hasJobConfigOverride,
  isImagePath,
  isProgressOnlyLine,
  pickJobConfigOverride,
  resolveJobSettings,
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
});
