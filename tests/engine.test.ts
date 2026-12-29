import { describe, expect, it } from 'vitest';
import { buildArgs, DEFAULT_SETTINGS, isImagePath, nextQueued, outputPath } from '../src/lib/engine';

describe('engine', () => {
  it('builds exe args', () => {
    expect(buildArgs({ input: 'a.jpg', output: 'b.png' }, { ...DEFAULT_SETTINGS, tileSize: 256 }))
      .toEqual(['-i', 'a.jpg', '-o', 'b.png', '-n', 'realesrgan-x4plus', '-s', '4', '-f', 'png', '-t', '256']);
  });
  it('omits tile when 0', () => {
    expect(buildArgs({ input: 'a', output: 'b' }, DEFAULT_SETTINGS)).not.toContain('-t');
  });
  it('output path windows + posix', () => {
    expect(outputPath('C:\\pics\\kara.jpg', 'D:\\out', 'png', 4)).toBe('D:\\out\\kara_x4.png');
    expect(outputPath('/pics/kara.jpg', '', 'webp', 2)).toBe('/pics/kara_x2.webp');
  });
  it('image filter + queue', () => {
    expect(isImagePath('x.PNG')).toBe(true); expect(isImagePath('x.txt')).toBe(false);
    expect(nextQueued([{ id: '1', input: 'a', output: 'b', status: 'done' }, { id: '2', input: 'c', output: 'd', status: 'queued' }])?.id).toBe('2');
  });
});
