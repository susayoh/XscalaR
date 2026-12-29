import { describe, expect, it } from 'vitest';
import {
  buildArgs,
  clampJpgQuality,
  DEFAULT_NAME_TEMPLATE,
  DEFAULT_SETTINGS,
  downscaleHalfSize,
  effectiveScale,
  estimateEtaSeconds,
  formatDuration,
  formatOutputName,
  isImagePath,
  isProgressOnlyLine,
  needsPostProcess,
  nextQueued,
  normalizeRestoredJobs,
  outputPath,
  parseProgress,
  removeCompleted,
  reorderItems,
} from '../src/lib/engine';

describe('engine', () => {
  it('builds exe args', () => {
    expect(buildArgs({ input: 'a.jpg', output: 'b.png' }, { ...DEFAULT_SETTINGS, tileSize: 256 }))
      .toEqual(['-i', 'a.jpg', '-o', 'b.png', '-n', 'realesrgan-x4plus', '-s', '4', '-f', 'png', '-t', '256']);
  });

  it('omits tile when 0', () => {
    expect(buildArgs({ input: 'a', output: 'b' }, DEFAULT_SETTINGS)).not.toContain('-t');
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
    const ss = { ...DEFAULT_SETTINGS, scale: 2 as const, postDownscale: true };
    expect(buildArgs({ input: 'a.png', output: 'tmp.png' }, ss, { format: 'png' }))
      .toEqual(['-i', 'a.png', '-o', 'tmp.png', '-n', 'realesrgan-x4plus', '-s', '4', '-f', 'png']);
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
  });
});
