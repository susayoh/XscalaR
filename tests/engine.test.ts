import { describe, expect, it } from 'vitest';
import {
  buildArgs,
  clampJpgQuality,
  computePixelStats,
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
  isImagePath,
  isProgressOnlyLine,
  needsPostProcess,
  nextFallbackTileSize,
  nextQueued,
  normalizeRestoredJobs,
  normalizeThreads,
  outputPath,
  parseProgress,
  removeCompleted,
  reorderItems,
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
});
