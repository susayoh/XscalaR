import { ChildProcess, execFile } from 'child_process';
import { nativeImage } from 'electron';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as zlib from 'zlib';
import {
  buildArgs,
  clampOverlap,
  computePixelStats,
  computeTileGrid,
  detectVulkanError,
  featherAlpha,
  Format,
  isProgressOnlyLine,
  nextFallbackTileSize,
  parseProgress,
  PixelStats,
  Settings,
  validateOutputStats,
} from '../src/lib/engine';

export class VulkanRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'VulkanRuntimeError';
  }
}

export interface RunEngineCallbacks {
  onChild: (child: ChildProcess | null) => void;
  onLog: (line: string) => void;
  onProgress: (pct: number) => void;
  isCancelled: () => boolean;
}

export function crc32(buf: Buffer, initial = 0xffffffff): number {
  let c = initial;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return c;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcVal = (crc32(data, crc32(typeBuf)) ^ 0xffffffff) >>> 0;
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crcVal, 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

/**
 * Streams a BGRA pixel buffer to a standard RGBA PNG file without allocating
 * a second full-resolution image buffer.
 */
export async function writeBgraBufferAsPng(
  filePath: string,
  width: number,
  height: number,
  bgra: Buffer,
): Promise<void> {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const ws = fs.createWriteStream(filePath);

  const writeAsync = (chunk: Buffer) =>
    new Promise<void>((resolve, reject) => {
      if (ws.write(chunk)) {
        resolve();
        return;
      }
      const onDrain = () => {
        ws.removeListener('error', onError);
        resolve();
      };
      const onError = (err: Error) => {
        ws.removeListener('drain', onDrain);
        reject(err);
      };
      ws.once('drain', onDrain);
      ws.once('error', onError);
    });

  try {
    const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0);
    ihdr.writeUInt32BE(height, 4);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    await writeAsync(signature);
    await writeAsync(pngChunk('IHDR', ihdr));

    const deflate = zlib.createDeflate({ level: 3 });
    const pendingChunks: Buffer[] = [];
    let deflateError: Error | null = null;
    deflate.on('data', (c: Buffer) => pendingChunks.push(c));
    deflate.on('error', (err) => {
      deflateError = err;
    });

    const flushChunks = async () => {
      while (pendingChunks.length > 0) {
        const c = pendingChunks.shift()!;
        await writeAsync(pngChunk('IDAT', c));
      }
      if (deflateError) throw deflateError;
    };

    const rowBytes = width * 4;
    const scanline = Buffer.alloc(1 + rowBytes);
    scanline[0] = 0; // filter None

    for (let y = 0; y < height; y++) {
      const srcRow = y * rowBytes;
      for (let x = 0; x < width; x++) {
        const s = srcRow + x * 4;
        const d = 1 + x * 4;
        // Electron nativeImage.toBitmap() is BGRA on Windows/little-endian
        scanline[d] = bgra[s + 2];
        scanline[d + 1] = bgra[s + 1];
        scanline[d + 2] = bgra[s];
        scanline[d + 3] = bgra[s + 3];
      }
      await new Promise<void>((resolve, reject) => {
        deflate.write(Buffer.from(scanline), (err) => (err ? reject(err) : resolve()));
      });
      if (pendingChunks.length > 0) await flushChunks();
    }

    await new Promise<void>((resolve, reject) => {
      deflate.once('end', resolve);
      deflate.once('error', reject);
      deflate.end();
    });
    await flushChunks();
    await writeAsync(pngChunk('IEND', Buffer.alloc(0)));
  } finally {
    await new Promise<void>((resolve) => ws.end(() => resolve()));
  }
}

/** High-quality 2x2 box downscale in BGRA space (used for 4x -> 2x without giant Skia bitmaps). */
export function downscaleHalfBgra(
  src: Buffer,
  srcW: number,
  srcH: number,
): { buffer: Buffer; width: number; height: number } {
  const dstW = Math.max(1, Math.round(srcW / 2));
  const dstH = Math.max(1, Math.round(srcH / 2));
  const dst = Buffer.alloc(dstW * dstH * 4);
  for (let y = 0; y < dstH; y++) {
    const sy0 = Math.min(srcH - 1, y * 2);
    const sy1 = Math.min(srcH - 1, sy0 + 1);
    for (let x = 0; x < dstW; x++) {
      const sx0 = Math.min(srcW - 1, x * 2);
      const sx1 = Math.min(srcW - 1, sx0 + 1);
      const i00 = (sy0 * srcW + sx0) * 4;
      const i10 = (sy0 * srcW + sx1) * 4;
      const i01 = (sy1 * srcW + sx0) * 4;
      const i11 = (sy1 * srcW + sx1) * 4;
      const d = (y * dstW + x) * 4;
      dst[d] = (src[i00] + src[i10] + src[i01] + src[i11] + 2) >> 2;
      dst[d + 1] = (src[i00 + 1] + src[i10 + 1] + src[i01 + 1] + src[i11 + 1] + 2) >> 2;
      dst[d + 2] = (src[i00 + 2] + src[i10 + 2] + src[i01 + 2] + src[i11 + 2] + 2) >> 2;
      dst[d + 3] = (src[i00 + 3] + src[i10 + 3] + src[i01 + 3] + src[i11 + 3] + 2) >> 2;
    }
  }
  return { buffer: dst, width: dstW, height: dstH };
}

export function getImagePixelStats(filePath: string): PixelStats | null {
  try {
    const img = nativeImage.createFromPath(filePath);
    if (img.isEmpty()) return null;
    const sample = img.resize({ width: 128, height: 128, quality: 'good' });
    return computePixelStats(sample.toBitmap(), 'bgra');
  } catch {
    return null;
  }
}

export function validateImageFile(filePath: string, inputStats?: PixelStats | null): void {
  const stats = getImagePixelStats(filePath);
  if (!stats) {
    throw new Error(`Failed to decode output image: ${path.basename(filePath)}`);
  }
  const issue = validateOutputStats(stats, inputStats);
  if (issue) {
    throw new Error(issue);
  }
}

export function runEngineOnce(
  exePath: string,
  args: string[],
  cb: RunEngineCallbacks,
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let stderrRem = '';
    let stdoutRem = '';
    let vulkanHit: string | null = null;
    let lastEmit = 0;
    let lastPct = -1;

    const handleChunk = (raw: string, isStderr: boolean) => {
      const combined = (isStderr ? stderrRem : stdoutRem) + raw;
      const parts = combined.split(/\r\n|\n|\r/);
      const tail = parts.pop() ?? '';
      if (isStderr) stderrRem = tail;
      else stdoutRem = tail;

      for (const piece of parts) {
        const vk = detectVulkanError(piece);
        if (vk && !vulkanHit) {
          vulkanHit = piece.trim() || vk;
        }
        const pct = parseProgress(piece);
        if (pct !== null) {
          const now = Date.now();
          if (pct === 100 || Math.floor(pct) !== Math.floor(lastPct) || now - lastEmit >= 100) {
            lastPct = pct;
            lastEmit = now;
            cb.onProgress(pct);
          }
        }
        if (!isProgressOnlyLine(piece)) {
          cb.onLog(piece.trimEnd());
        }
      }

      if (tail) {
        const vkTail = detectVulkanError(tail);
        if (vkTail && !vulkanHit) vulkanHit = tail.trim() || vkTail;
        const tailPct = parseProgress(tail);
        if (tailPct !== null) {
          const now = Date.now();
          if (tailPct === 100 || Math.floor(tailPct) !== Math.floor(lastPct) || now - lastEmit >= 100) {
            lastPct = tailPct;
            lastEmit = now;
            cb.onProgress(tailPct);
          }
        }
      }
    };

    const child = execFile(exePath, args, { windowsHide: true }, (err) => {
      cb.onChild(null);
      if (stderrRem && !isProgressOnlyLine(stderrRem)) cb.onLog(stderrRem.trimEnd());
      if (stdoutRem && !isProgressOnlyLine(stdoutRem)) cb.onLog(stdoutRem.trimEnd());

      if (cb.isCancelled()) {
        reject(new Error('cancelled'));
      } else if (vulkanHit) {
        // NEVER treat a run containing vkAllocateMemory / vkQueueSubmit as success
        reject(new VulkanRuntimeError(vulkanHit));
      } else if (err) {
        reject(err);
      } else {
        resolve();
      }
    });

    cb.onChild(child);
    child.stdout?.on('data', (d) => handleChunk(String(d), false));
    child.stderr?.on('data', (d) => handleChunk(String(d), true));
  });
}

export async function runEngineWithRetry(
  inputPath: string,
  outputPath: string,
  settings: Settings,
  overrides: { scale?: 2 | 3 | 4; format?: Format; tileSize?: number },
  cb: RunEngineCallbacks,
  inputStats?: PixelStats | null,
): Promise<{ usedTileSize: number; retries: number }> {
  let tileSize = overrides.tileSize ?? settings.tileSize;
  let retries = 0;

  while (true) {
    const args = buildArgs(
      { input: inputPath, output: outputPath },
      settings,
      { ...overrides, tileSize },
    );
    if (retries === 0) {
      cb.onLog(`$ ${settings.exePath} ${args.join(' ')}`);
    } else {
      cb.onLog(`RETRY #${retries} (tile=${tileSize}, threads=${settings.threads}): ${path.basename(inputPath)}`);
    }

    try {
      await runEngineOnce(settings.exePath, args, cb);
      if (!fs.existsSync(outputPath)) {
        throw new Error('Engine finished but output file was not created');
      }
      // Validate output isn't silently near-black or near-grey
      validateImageFile(outputPath, inputStats);
      return { usedTileSize: tileSize, retries };
    } catch (err) {
      if (cb.isCancelled()) throw err;
      const isVk = err instanceof VulkanRuntimeError || detectVulkanError(String(err)) !== null;
      if (isVk) {
        const nextTile = nextFallbackTileSize(tileSize);
        if (nextTile !== null) {
          cb.onLog(`VRAM/Vulkan error detected (${err instanceof Error ? err.message : err}) — halving tile size ${tileSize} → ${nextTile}`);
          fs.rmSync(outputPath, { force: true });
          tileSize = nextTile;
          retries++;
          continue;
        }
      }
      throw err;
    }
  }
}

export interface OverlappedTileResult {
  usedTiling: boolean;
  tileCount: number;
  usedTileSize: number;
  retries: number;
  outputWidth: number;
  outputHeight: number;
  finalPngPath: string;
  downscaledFrom?: { width: number; height: number };
}

/**
 * Splits a large image into overlapping macro-tiles (64-128px overlap), upscales
 * each tile separately with retry-on-VRAM-error, validates every tile against
 * black/grey failure, and cosine-feather-blends overlap seams into one PNG.
 */
export async function upscaleWithOverlappedTiles(
  inputPath: string,
  outputPngPath: string,
  settings: Settings,
  engineScale: 2 | 3 | 4,
  cb: RunEngineCallbacks,
): Promise<OverlappedTileResult> {
  const srcImg = nativeImage.createFromPath(inputPath);
  if (srcImg.isEmpty()) {
    throw new Error(`Unable to decode input image for overlapped tiling: ${inputPath}`);
  }
  const { width: inW, height: inH } = srcImg.getSize();
  const overlap = clampOverlap(settings.tileOverlap);
  // Macro-tile crop size keeps call count reasonable (e.g. 1752x2336 -> ~20 tiles) while eliminating seam drift
  const cropSize = 576;
  const tiles = computeTileGrid(inW, inH, cropSize, overlap);
  const inputStats = getImagePixelStats(inputPath);

  if (tiles.length <= 1) {
    const res = await runEngineWithRetry(
      inputPath,
      outputPngPath,
      settings,
      { scale: engineScale, format: 'png' },
      cb,
      inputStats,
    );
    const outImg = nativeImage.createFromPath(outputPngPath);
    const outSize = outImg.getSize();
    return {
      usedTiling: false,
      tileCount: 1,
      usedTileSize: res.usedTileSize,
      retries: res.retries,
      outputWidth: outSize.width,
      outputHeight: outSize.height,
      finalPngPath: outputPngPath,
    };
  }

  const outW = inW * engineScale;
  const outH = inH * engineScale;
  cb.onLog(`Overlapped tiling: ${inW}×${inH} → ${tiles.length} tiles (crop=${cropSize}, overlap=${overlap}px, scale=${engineScale}x, threads=${settings.threads}${settings.tta ? ', TTA' : ''})`);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-tiles-'));
  const stitchedBgra = Buffer.alloc(outW * outH * 4);
  let activeTileSize = settings.tileSize;
  let totalRetries = 0;

  try {
    for (let i = 0; i < tiles.length; i++) {
      if (cb.isCancelled()) throw new Error('cancelled');
      const tile = tiles[i];
      const tileIn = path.join(tmpDir, `in-${i}.png`);
      const tileOut = path.join(tmpDir, `out-${i}.png`);

      const cropped = srcImg.crop({ x: tile.x, y: tile.y, width: tile.width, height: tile.height });
      fs.writeFileSync(tileIn, cropped.toPNG());
      const tileInStats = computePixelStats(cropped.resize({ width: 64, height: 64, quality: 'good' }).toBitmap(), 'bgra');

      const res = await runEngineWithRetry(
        tileIn,
        tileOut,
        settings,
        { scale: engineScale, format: 'png', tileSize: activeTileSize },
        {
          ...cb,
          onLog: (line) => {
            // Avoid spamming repetitive GPU info on every tile after tile 0
            if (i === 0 || !/^\[0\s/.test(line)) cb.onLog(line);
          },
          onProgress: (pct) => {
            const overall = ((i + pct / 100) / tiles.length) * 96;
            cb.onProgress(Math.min(96, overall));
          },
        },
        tileInStats,
      );
      activeTileSize = res.usedTileSize;
      totalRetries += res.retries;

      const outTileImg = nativeImage.createFromPath(tileOut);
      if (outTileImg.isEmpty()) {
        throw new Error(`Decoded tile ${i + 1}/${tiles.length} is empty`);
      }
      const { width: tw, height: th } = outTileImg.getSize();
      const expectedW = tile.width * engineScale;
      const expectedH = tile.height * engineScale;
      const tileBitmap =
        tw === expectedW && th === expectedH
          ? outTileImg.toBitmap()
          : outTileImg.resize({ width: expectedW, height: expectedH, quality: 'best' }).toBitmap();

      const ox = tile.x * engineScale;
      const oy = tile.y * engineScale;
      const ovLeft = tile.overlapLeft * engineScale;
      const ovTop = tile.overlapTop * engineScale;

      for (let ly = 0; ly < expectedH; ly++) {
        const wy = ly < ovTop ? featherAlpha(ly, ovTop) : 1;
        const dstRowBase = ((oy + ly) * outW + ox) * 4;
        const srcRowBase = ly * expectedW * 4;

        if (wy === 1 && ovLeft === 0) {
          tileBitmap.copy(stitchedBgra, dstRowBase, srcRowBase, srcRowBase + expectedW * 4);
          continue;
        }

        for (let lx = 0; lx < expectedW; lx++) {
          const wx = lx < ovLeft ? featherAlpha(lx, ovLeft) : 1;
          const s = srcRowBase + lx * 4;
          const d = dstRowBase + lx * 4;
          if (wx === 1 && wy === 1) {
            stitchedBgra[d] = tileBitmap[s];
            stitchedBgra[d + 1] = tileBitmap[s + 1];
            stitchedBgra[d + 2] = tileBitmap[s + 2];
            stitchedBgra[d + 3] = tileBitmap[s + 3];
          } else {
            const a = wx * wy;
            const inv = 1 - a;
            stitchedBgra[d] = Math.round(stitchedBgra[d] * inv + tileBitmap[s] * a);
            stitchedBgra[d + 1] = Math.round(stitchedBgra[d + 1] * inv + tileBitmap[s + 1] * a);
            stitchedBgra[d + 2] = Math.round(stitchedBgra[d + 2] * inv + tileBitmap[s + 2] * a);
            stitchedBgra[d + 3] = Math.round(stitchedBgra[d + 3] * inv + tileBitmap[s + 3] * a);
          }
        }
      }

      fs.rmSync(tileIn, { force: true });
      fs.rmSync(tileOut, { force: true });
      cb.onProgress(Math.round(((i + 1) / tiles.length) * 96));
    }

    // Final sanity check on the stitched buffer
    const finalStats = computePixelStats(stitchedBgra, 'bgra');
    const finalIssue = validateOutputStats(finalStats, inputStats);
    if (finalIssue) {
      throw new Error(finalIssue);
    }

    if (settings.postDownscale && engineScale === 4) {
      cb.onLog(`Stitch complete (${outW}×${outH}); downscaling 4x → 2x…`);
      const half = downscaleHalfBgra(stitchedBgra, outW, outH);
      await writeBgraBufferAsPng(outputPngPath, half.width, half.height, half.buffer);
      cb.onProgress(100);
      return {
        usedTiling: true,
        tileCount: tiles.length,
        usedTileSize: activeTileSize,
        retries: totalRetries,
        outputWidth: half.width,
        outputHeight: half.height,
        finalPngPath: outputPngPath,
        downscaledFrom: { width: outW, height: outH },
      };
    }

    cb.onLog(`Stitch complete (${outW}×${outH}); writing PNG…`);
    await writeBgraBufferAsPng(outputPngPath, outW, outH, stitchedBgra);
    cb.onProgress(100);
    return {
      usedTiling: true,
      tileCount: tiles.length,
      usedTileSize: activeTileSize,
      retries: totalRetries,
      outputWidth: outW,
      outputHeight: outH,
      finalPngPath: outputPngPath,
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
