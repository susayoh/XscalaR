import { ChildProcess, execFile } from 'child_process';
import { nativeImage } from 'electron';
import { getImagePixelStatsAsync, validateImageFileAsync } from './verify-runner';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as zlib from 'zlib';
import {
  auditTileSharpness,
  buildArgs,
  computePixelStats,
  computeShiftedTileGrid,
  computeTileGrid,
  detectVulkanError,
  featherAlpha,
  Format,
  isProgressOnlyLine,
  laplacianVariance,
  meanAbsLumaDiff,
  nextFallbackTileSize,
  normalizeThreads,
  parseGpuName,
  parseProgress,
  PixelStats,
  QUALITY_MODE_PRESET,
  resolveCropSizeForTile,
  resolveEffectiveTileSize,
  Settings,
  TileAuditMetric,
  TileSpec,
  validateOutputStats,
} from '../src/lib/engine';

export class VulkanRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'VulkanRuntimeError';
  }
}

export class TileFailureError extends Error {
  resumeDir: string;
  failedTileIndex: number;
  constructor(message: string, resumeDir: string, failedTileIndex: number) {
    super(message);
    this.name = 'TileFailureError';
    this.resumeDir = resumeDir;
    this.failedTileIndex = failedTileIndex;
  }
}

export interface TileManifest {
  inputPath: string;
  outputPath: string;
  engineScale: 2 | 3 | 4;
  cropSize: number;
  overlap: number;
  model: Settings['model'];
  threads: string;
  tta: boolean;
  tileSize: number;
  tiles: TileSpec[];
  completedTiles: number[];
  failedTileIndex: number | null;
  failedReason: string | null;
  recentLogs: string[];
  updatedAt: string;
}

export interface RunEngineCallbacks {
  onChild: (child: ChildProcess | null) => void;
  onLog: (line: string) => void;
  onProgress: (pct: number) => void;
  isCancelled: () => boolean;
  waitIfPaused?: () => Promise<void>;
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
    ihdr[8] = 8;
    ihdr[9] = 6;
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
    scanline[0] = 0;

    for (let y = 0; y < height; y++) {
      const srcRow = y * rowBytes;
      for (let x = 0; x < width; x++) {
        const s = srcRow + x * 4;
        const d = 1 + x * 4;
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

export function validateImageFile(
  filePath: string,
  inputStats?: PixelStats | null,
  expectedSize?: { width: number; height: number },
): { width: number; height: number; stats: PixelStats } {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing output file: ${path.basename(filePath)}`);
  }
  const st = fs.statSync(filePath);
  if (st.size <= 0) {
    throw new Error(`Output file is 0 bytes: ${path.basename(filePath)}`);
  }
  const img = nativeImage.createFromPath(filePath);
  if (img.isEmpty()) {
    throw new Error(`Failed to decode output image: ${path.basename(filePath)}`);
  }
  const size = img.getSize();
  if (expectedSize && (size.width !== expectedSize.width || size.height !== expectedSize.height)) {
    throw new Error(
      `Dimension mismatch for ${path.basename(filePath)}: got ${size.width}×${size.height}, expected ${expectedSize.width}×${expectedSize.height}`,
    );
  }
  const sample = img.resize({ width: 128, height: 128, quality: 'good' });
  const stats = computePixelStats(sample.toBitmap(), 'bgra');
  const issue = validateOutputStats(stats, inputStats);
  if (issue) {
    throw new Error(issue);
  }
  return { width: size.width, height: size.height, stats };
}

export function runEngineOnce(
  exePath: string,
  args: string[],
  cb: RunEngineCallbacks,
): Promise<{ gpuName: string | null }> {
  return new Promise<{ gpuName: string | null }>((resolve, reject) => {
    let stderrRem = '';
    let stdoutRem = '';
    let vulkanHit: string | null = null;
    let gpuName: string | null = null;
    let lastEmit = 0;
    let lastPct = -1;

    const inspectLine = (piece: string) => {
      if (!gpuName) {
        const g = parseGpuName(piece);
        if (g) gpuName = g;
      }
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
    };

    const handleChunk = (raw: string, isStderr: boolean) => {
      const combined = (isStderr ? stderrRem : stdoutRem) + raw;
      const parts = combined.split(/\r\n|\n|\r/);
      const tail = parts.pop() ?? '';
      if (isStderr) stderrRem = tail;
      else stdoutRem = tail;
      for (const piece of parts) inspectLine(piece);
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
      if (stderrRem && !isProgressOnlyLine(stderrRem)) {
        if (!gpuName) gpuName = parseGpuName(stderrRem);
        const vk = detectVulkanError(stderrRem);
        if (vk && !vulkanHit) vulkanHit = stderrRem.trim() || vk;
        cb.onLog(stderrRem.trimEnd());
      }
      if (stdoutRem && !isProgressOnlyLine(stdoutRem)) {
        if (!gpuName) gpuName = parseGpuName(stdoutRem);
        const vk = detectVulkanError(stdoutRem);
        if (vk && !vulkanHit) vulkanHit = stdoutRem.trim() || vk;
        cb.onLog(stdoutRem.trimEnd());
      }

      if (cb.isCancelled()) {
        reject(new Error('cancelled'));
      } else if (vulkanHit) {
        reject(new VulkanRuntimeError(vulkanHit));
      } else if (err) {
        reject(err);
      } else {
        resolve({ gpuName });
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
  overrides: { scale?: 2 | 3 | 4; format?: Format; tileSize?: number; threads?: string; tta?: boolean },
  cb: RunEngineCallbacks,
  inputStats?: PixelStats | null,
  expectedSize?: { width: number; height: number },
): Promise<{ usedTileSize: number; retries: number; gpuName: string | null }> {
  let tileSize = overrides.tileSize ?? settings.tileSize;
  let retries = 0;
  let lastGpu: string | null = null;
  let ttaEnabled = overrides.tta ?? settings.tta;
  let droppedTta = false;

  while (true) {
    const runSettings = { ...settings, tta: ttaEnabled };
    const args = buildArgs(
      { input: inputPath, output: outputPath },
      runSettings,
      {
        scale: overrides.scale,
        format: overrides.format,
        tileSize,
        threads: overrides.threads,
      },
    );
    // Log the exact command explicitly on initial run and every retry
    cb.onLog(`${retries > 0 ? `RETRY #${retries} ` : ''}$ ${settings.exePath} ${args.join(' ')}`);

    try {
      // Never reset overall progress back to 0% during tile-halving retries
      const safeCb: RunEngineCallbacks = retries === 0 ? cb : { ...cb, onProgress: () => {} };
      const { gpuName } = await runEngineOnce(settings.exePath, args, safeCb);
      if (gpuName) lastGpu = gpuName;
      await validateImageFileAsync(outputPath, inputStats, expectedSize, validateImageFile);
      return { usedTileSize: tileSize, retries, gpuName: lastGpu };
    } catch (err) {
      if (cb.isCancelled()) throw err;
      const reason = err instanceof Error ? err.message : String(err);
      const nextTile = nextFallbackTileSize(tileSize);
      if (nextTile !== null) {
        cb.onLog(`Tile verification/engine failed (${reason}) — retrying SAME tile with halved tile size ${tileSize} → ${nextTile}`);
        fs.rmSync(outputPath, { force: true });
        tileSize = nextTile;
        retries++;
        continue;
      }
      // Emergency fallback: drop TTA (-x) which multiplies Vulkan VRAM buffers by 8x on 4GB GPUs
      if (ttaEnabled && !droppedTta) {
        cb.onLog(`Tile failed at -t ${tileSize} with TTA (-x) (${reason}) — retrying without TTA at -t 64 to save VRAM`);
        fs.rmSync(outputPath, { force: true });
        ttaEnabled = false;
        droppedTta = true;
        tileSize = 64;
        retries++;
        continue;
      }
      throw new Error(`${reason} (exhausted tile retries down to ${tileSize}${droppedTta ? ' without TTA' : ''})`);
    }
  }
}

function measureSharpness(img: Electron.NativeImage, maxSide = 256): number {
  const { width, height } = img.getSize();
  const s = Math.min(1, maxSide / Math.max(1, width, height));
  const w = Math.max(3, Math.round(width * s));
  const h = Math.max(3, Math.round(height * s));
  const resized = s < 1 ? img.resize({ width: w, height: h, quality: 'good' }) : img;
  return laplacianVariance(resized.toBitmap(), w, h, 'bgra');
}

function extractOverlapStrip(
  buf: Buffer,
  bufW: number,
  startX: number,
  startY: number,
  stripW: number,
  stripH: number,
): Buffer {
  const out = Buffer.alloc(stripW * stripH * 4);
  for (let y = 0; y < stripH; y++) {
    const srcStart = ((startY + y) * bufW + startX) * 4;
    buf.copy(out, y * stripW * 4, srcStart, srcStart + stripW * 4);
  }
  return out;
}

function saveManifest(dir: string, manifest: TileManifest) {
  manifest.updatedAt = new Date().toISOString();
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
}

async function stitchPassTiles(
  tiles: TileSpec[],
  tilePaths: string[],
  outW: number,
  outH: number,
  engineScale: number,
  srcImg: Electron.NativeImage,
  outBuf: Buffer,
  blendMode: 'replace' | 'shifted-half',
): Promise<{ metrics: TileAuditMetric[] }> {
  const metrics: TileAuditMetric[] = [];

  for (let i = 0; i < tiles.length; i++) {
    const tile = tiles[i];
    const tilePath = tilePaths[i];
    const expectedW = tile.width * engineScale;
    const expectedH = tile.height * engineScale;

    if (!fs.existsSync(tilePath)) {
      throw new Error(`Stitch aborted: missing tile #${i} (${tilePath})`);
    }
    const outTileImg = nativeImage.createFromPath(tilePath);
    if (outTileImg.isEmpty()) {
      throw new Error(`Stitch aborted: corrupt tile #${i}`);
    }
    const tSize = outTileImg.getSize();
    if (tSize.width !== expectedW || tSize.height !== expectedH) {
      throw new Error(`Stitch aborted: tile #${i} size ${tSize.width}×${tSize.height} != ${expectedW}×${expectedH}`);
    }
    const tileBitmap = outTileImg.toBitmap();
    const ox = tile.x * engineScale;
    const oy = tile.y * engineScale;
    const ovLeft = tile.overlapLeft * engineScale;
    const ovTop = tile.overlapTop * engineScale;
    const ovRight = tile.overlapRight * engineScale;
    const ovBottom = tile.overlapBottom * engineScale;

    // Measure overlap disagreement against already-stitched pixels (Pass 1 audit)
    let maxOverlapDiff = 0;
    if (blendMode === 'replace') {
      if (ovLeft > 0) {
        const prevStrip = extractOverlapStrip(outBuf, outW, ox, oy, ovLeft, expectedH);
        const curStrip = extractOverlapStrip(tileBitmap, expectedW, 0, 0, ovLeft, expectedH);
        maxOverlapDiff = Math.max(maxOverlapDiff, meanAbsLumaDiff(prevStrip, curStrip, 'bgra'));
      }
      if (ovTop > 0) {
        const prevStrip = extractOverlapStrip(outBuf, outW, ox, oy, expectedW, ovTop);
        const curStrip = extractOverlapStrip(tileBitmap, expectedW, 0, 0, expectedW, ovTop);
        maxOverlapDiff = Math.max(maxOverlapDiff, meanAbsLumaDiff(prevStrip, curStrip, 'bgra'));
      }
      const inCrop = srcImg.crop({ x: tile.x, y: tile.y, width: tile.width, height: tile.height });
      metrics.push({
        index: i,
        col: tile.col,
        row: tile.row,
        inLapVar: measureSharpness(inCrop, 256),
        outLapVar: measureSharpness(outTileImg, 256),
        maxOverlapDiff,
      });
    }

    for (let ly = 0; ly < expectedH; ly++) {
      const dstRowBase = ((oy + ly) * outW + ox) * 4;
      const srcRowBase = ly * expectedW * 4;

      if (blendMode === 'replace') {
        const wy = ly < ovTop ? featherAlpha(ly, ovTop) : 1;
        if (wy === 1 && ovLeft === 0) {
          tileBitmap.copy(outBuf, dstRowBase, srcRowBase, srcRowBase + expectedW * 4);
          continue;
        }
        for (let lx = 0; lx < expectedW; lx++) {
          const wx = lx < ovLeft ? featherAlpha(lx, ovLeft) : 1;
          const s = srcRowBase + lx * 4;
          const d = dstRowBase + lx * 4;
          if (wx === 1 && wy === 1) {
            outBuf[d] = tileBitmap[s];
            outBuf[d + 1] = tileBitmap[s + 1];
            outBuf[d + 2] = tileBitmap[s + 2];
            outBuf[d + 3] = tileBitmap[s + 3];
          } else {
            const a = wx * wy;
            const inv = 1 - a;
            outBuf[d] = Math.round(outBuf[d] * inv + tileBitmap[s] * a);
            outBuf[d + 1] = Math.round(outBuf[d + 1] * inv + tileBitmap[s + 1] * a);
            outBuf[d + 2] = Math.round(outBuf[d + 2] * inv + tileBitmap[s + 2] * a);
            outBuf[d + 3] = Math.round(outBuf[d + 3] * inv + tileBitmap[s + 3] * a);
          }
        }
      } else {
        // Shifted second pass: blend up to 50% in interior, tapering to 0 at edges so zero new seams appear
        let wy = 1;
        if (ovTop > 0 && ly < ovTop) wy = Math.min(wy, featherAlpha(ly, ovTop));
        if (ovBottom > 0 && ly >= expectedH - ovBottom) wy = Math.min(wy, featherAlpha(expectedH - 1 - ly, ovBottom));
        for (let lx = 0; lx < expectedW; lx++) {
          let wx = 1;
          if (ovLeft > 0 && lx < ovLeft) wx = Math.min(wx, featherAlpha(lx, ovLeft));
          if (ovRight > 0 && lx >= expectedW - ovRight) wx = Math.min(wx, featherAlpha(expectedW - 1 - lx, ovRight));
          const a = 0.5 * wx * wy;
          if (a <= 0) continue;
          const inv = 1 - a;
          const s = srcRowBase + lx * 4;
          const d = dstRowBase + lx * 4;
          outBuf[d] = Math.round(outBuf[d] * inv + tileBitmap[s] * a);
          outBuf[d + 1] = Math.round(outBuf[d + 1] * inv + tileBitmap[s + 1] * a);
          outBuf[d + 2] = Math.round(outBuf[d + 2] * inv + tileBitmap[s + 2] * a);
          outBuf[d + 3] = Math.round(outBuf[d + 3] * inv + tileBitmap[s + 3] * a);
        }
      }
    }
    // Yield between tiles so UI clicks, Pause/Cancel, and window repaints stay responsive
    await new Promise<void>((r) => setImmediate(r));
  }

  return { metrics };
}

export interface OverlappedTileResult {
  usedTiling: boolean;
  tileCount: number;
  shiftedTileCount: number;
  usedTileSize: number;
  retries: number;
  outputWidth: number;
  outputHeight: number;
  finalPngPath: string;
  downscaledFrom?: { width: number; height: number };
  gpuName: string | null;
  flaggedTiles: number[];
  rerunTiles: number[];
  remainingFlags: number[];
  auditMetrics: TileAuditMetric[];
}

export async function upscaleWithOverlappedTiles(
  inputPath: string,
  outputPngPath: string,
  settings: Settings,
  engineScale: 2 | 3 | 4,
  cb: RunEngineCallbacks,
  options?: { resumeDir?: string; knownGpuName?: string | null },
): Promise<OverlappedTileResult> {
  const srcImg = nativeImage.createFromPath(inputPath);
  if (srcImg.isEmpty()) {
    throw new Error(`Unable to decode input image for overlapped tiling: ${inputPath}`);
  }
  const { width: inW, height: inH } = srcImg.getSize();
  const effectiveThreads = settings.qualityMode ? QUALITY_MODE_PRESET.threads : normalizeThreads(settings.threads);
  const effectiveTta = settings.qualityMode ? QUALITY_MODE_PRESET.tta : settings.tta;
  let activeTileSize = resolveEffectiveTileSize(settings, options?.knownGpuName);
  const requestedOverlap = settings.qualityMode ? QUALITY_MODE_PRESET.tileOverlap : settings.tileOverlap;
  // CRITICAL: cropSize <= exeTileSize guarantees realesrgan-ncnn-vulkan NEVER performs un-feathered internal sub-tiling!
  // On small <=128px fallback tiles, cap overlap at 32px so we don't hit 50% overlap (which multiplies tile count ~2.3x).
  const rawCrop = resolveCropSizeForTile(activeTileSize, requestedOverlap);
  const cropSize = rawCrop.cropSize;
  const effectiveOverlap = cropSize <= 128 ? Math.min(rawCrop.overlap, 32) : rawCrop.overlap;

  const tiles = computeTileGrid(inW, inH, cropSize, effectiveOverlap);
  const inputStats = await getImagePixelStatsAsync(inputPath, getImagePixelStats);
  const runSettings: Settings = {
    ...settings,
    threads: effectiveThreads,
    tta: effectiveTta,
    tileOverlap: effectiveOverlap,
  };

  if (tiles.length <= 1) {
    const singleTile = Math.max(activeTileSize > 0 ? activeTileSize : 256, Math.max(inW, inH));
    const res = await runEngineWithRetry(
      inputPath,
      outputPngPath,
      runSettings,
      { scale: engineScale, format: 'png', tileSize: Math.min(256, singleTile), threads: effectiveThreads, tta: effectiveTta },
      cb,
      inputStats,
      { width: inW * engineScale, height: inH * engineScale },
    );
    const outImg = nativeImage.createFromPath(outputPngPath);
    const outSize = outImg.getSize();
    return {
      usedTiling: false,
      tileCount: 1,
      shiftedTileCount: 0,
      usedTileSize: res.usedTileSize,
      retries: res.retries,
      outputWidth: outSize.width,
      outputHeight: outSize.height,
      finalPngPath: outputPngPath,
      gpuName: res.gpuName,
      flaggedTiles: [],
      rerunTiles: [],
      remainingFlags: [],
      auditMetrics: [],
    };
  }

  const outW = inW * engineScale;
  const outH = inH * engineScale;
  const resuming = Boolean(options?.resumeDir && fs.existsSync(options.resumeDir));
  const tmpDir = resuming
    ? options!.resumeDir!
    : fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-tiles-'));

  const batchInDir = path.join(tmpDir, 'batch-in');
  const batchOutDir = path.join(tmpDir, 'batch-out');

  const recentLogs: string[] = [];
  const log = (line: string) => {
    recentLogs.push(line);
    if (recentLogs.length > 40) recentLogs.shift();
    cb.onLog(line);
  };

  const manifest: TileManifest = {
    inputPath,
    outputPath: outputPngPath,
    engineScale,
    cropSize,
    overlap: effectiveOverlap,
    model: settings.model,
    threads: effectiveThreads,
    tta: effectiveTta,
    tileSize: cropSize,
    tiles,
    completedTiles: [],
    failedTileIndex: null,
    failedReason: null,
    recentLogs: [],
    updatedAt: new Date().toISOString(),
  };

  let totalRetries = 0;
  let detectedGpu: string | null = options?.knownGpuName ?? null;
  let succeeded = false;
  const flaggedTiles: number[] = [];
  const rerunTiles: number[] = [];
  const shiftedTiles = settings.shiftedPass ? computeShiftedTileGrid(inW, inH, cropSize, effectiveOverlap) : [];
  const totalWorkUnits = tiles.length + shiftedTiles.length;

  log(
    `${resuming ? 'Resuming' : 'Zero-internal-tiling mode'}: ${inW}×${inH} → ${tiles.length} tiles` +
      `${shiftedTiles.length ? ` + ${shiftedTiles.length} shifted pass` : ''} ` +
      `(crop=tile=${cropSize}, overlap=${effectiveOverlap}px, threads=${effectiveThreads}` +
      `${effectiveTta ? ', TTA' : ''}${settings.qualityMode ? ', Quality Mode' : ''})`,
  );

  const tilePaths: string[] = tiles.map((_t, idx) => path.join(tmpDir, `out-${idx}.png`));

  const runBatchForTiles = async (
    targetTiles: TileSpec[],
    targetOutPaths: string[],
    prefix: string,
    progressOffset: number,
    allowResume: boolean,
  ) => {
    fs.rmSync(batchInDir, { recursive: true, force: true });
    fs.rmSync(batchOutDir, { recursive: true, force: true });
    fs.mkdirSync(batchInDir, { recursive: true });
    fs.mkdirSync(batchOutDir, { recursive: true });

    const pendingIndices: number[] = [];
    const tileInStatsMap = new Map<number, PixelStats>();

    for (let i = 0; i < targetTiles.length; i++) {
      const tile = targetTiles[i];
      const cropped = srcImg.crop({ x: tile.x, y: tile.y, width: tile.width, height: tile.height });
      const stats = computePixelStats(cropped.resize({ width: 64, height: 64, quality: 'good' }).toBitmap(), 'bgra');
      tileInStatsMap.set(i, stats);
      const expected = { width: tile.width * engineScale, height: tile.height * engineScale };

      if (allowResume && fs.existsSync(targetOutPaths[i])) {
        try {
          await validateImageFileAsync(targetOutPaths[i], stats, expected, validateImageFile);
          if (prefix === 't') manifest.completedTiles.push(i);
          continue;
        } catch {
          fs.rmSync(targetOutPaths[i], { force: true });
        }
      }

      const name = `${prefix}-${String(i).padStart(4, '0')}.png`;
      fs.writeFileSync(path.join(batchInDir, name), cropped.toPNG());
      pendingIndices.push(i);
    }

    const doneBefore = targetTiles.length - pendingIndices.length;
    if (doneBefore > 0) {
      log(`RESUMED ${doneBefore}/${targetTiles.length} already-verified tile(s)`);
    }

    // Run in chunks of 16 un-split tiles so the model stays resident in VRAM without leaking/OOMing across huge batches
    const CHUNK_SIZE = 16;
    let completedSoFar = doneBefore;

    for (let chunkStart = 0; chunkStart < pendingIndices.length; chunkStart += CHUNK_SIZE) {
      if (cb.waitIfPaused) await cb.waitIfPaused();
      if (cb.isCancelled()) throw new Error('cancelled');
      const chunkIndices = pendingIndices.slice(chunkStart, chunkStart + CHUNK_SIZE);
      fs.rmSync(batchInDir, { recursive: true, force: true });
      fs.rmSync(batchOutDir, { recursive: true, force: true });
      fs.mkdirSync(batchInDir, { recursive: true });
      fs.mkdirSync(batchOutDir, { recursive: true });

      for (const i of chunkIndices) {
        const tile = targetTiles[i];
        const cropped = srcImg.crop({ x: tile.x, y: tile.y, width: tile.width, height: tile.height });
        const name = `${prefix}-${String(i).padStart(4, '0')}.png`;
        fs.writeFileSync(path.join(batchInDir, name), cropped.toPNG());
      }

      const runBatchTile = Math.min(cropSize, activeTileSize > 0 ? activeTileSize : cropSize);
      const batchArgs = buildArgs(
        { input: batchInDir, output: batchOutDir },
        runSettings,
        { scale: engineScale, format: 'png', tileSize: runBatchTile, threads: effectiveThreads },
      );
      log(`BATCH ${Math.floor(chunkStart / CHUNK_SIZE) + 1}/${Math.ceil(pendingIndices.length / CHUNK_SIZE)} (${chunkIndices.length} tiles, -t ${runBatchTile}): $ ${settings.exePath} ${batchArgs.join(' ')}`);

      const pollTimer = setInterval(() => {
        try {
          const produced = fs.readdirSync(batchOutDir).filter((f) => f.endsWith('.png')).length;
          const overall = ((progressOffset + completedSoFar + produced) / totalWorkUnits) * 92;
          cb.onProgress(Math.min(92, overall));
        } catch {
          // ignore transient fs errors
        }
      }, 300);

      let batchErr: unknown = null;
      try {
        const { gpuName } = await runEngineOnce(settings.exePath, batchArgs, {
          ...cb,
          onLog: (line) => {
            if (!detectedGpu) detectedGpu = parseGpuName(line);
            if (chunkStart === 0 || !/^\[0\s/.test(line)) log(line);
          },
          onProgress: () => {
            // Directory mode emits 0-100% per file; pollTimer reports true chunk progress
          },
        });
        if (gpuName) detectedGpu = gpuName;
      } catch (err) {
        if (cb.isCancelled()) throw err;
        batchErr = err;
        const msg = err instanceof Error ? err.message : String(err);
        if (err instanceof VulkanRuntimeError || /vkAllocateMemory|out of device memory/i.test(msg)) {
          const nextTile = nextFallbackTileSize(runBatchTile);
          if (nextTile !== null && nextTile < activeTileSize) {
            log(`Vulkan VRAM limit hit at -t ${runBatchTile} — lowering active tile size to -t ${nextTile} for remaining retries & chunks`);
            activeTileSize = nextTile;
          }
        }
        log(`Batch chunk error (${msg}) — keeping verified tiles and retrying only failures individually`);
      } finally {
        clearInterval(pollTimer);
      }

      for (const i of chunkIndices) {
        if (cb.waitIfPaused) await cb.waitIfPaused();
        if (cb.isCancelled()) throw new Error('cancelled');
        const tile = targetTiles[i];
        const expected = { width: tile.width * engineScale, height: tile.height * engineScale };
        const name = `${prefix}-${String(i).padStart(4, '0')}.png`;
        const producedPath = path.join(batchOutDir, name);
        const destPath = targetOutPaths[i];
        const tileInStats = tileInStatsMap.get(i);

        let verified = false;
        // Keep any tile that already finished cleanly before a batch error instead of re-running all 16!
        if (fs.existsSync(producedPath)) {
          try {
            await validateImageFileAsync(producedPath, tileInStats, expected, validateImageFile);
            fs.renameSync(producedPath, destPath);
            verified = true;
          } catch (vErr) {
            log(`Tile #${i + 1} failed verification (${vErr instanceof Error ? vErr.message : vErr}) — retrying individually`);
            fs.rmSync(producedPath, { force: true });
          }
        }

        if (!verified) {
          const singleIn = path.join(tmpDir, `retry-in-${i}.png`);
          const cropped = srcImg.crop({ x: tile.x, y: tile.y, width: tile.width, height: tile.height });
          fs.writeFileSync(singleIn, cropped.toPNG());
          try {
            const retryStartTile = Math.min(cropSize, activeTileSize > 0 ? activeTileSize : cropSize);
            const res = await runEngineWithRetry(
              singleIn,
              destPath,
              runSettings,
              { scale: engineScale, format: 'png', tileSize: retryStartTile, threads: effectiveThreads, tta: effectiveTta },
              {
                ...cb,
                // Never forward raw 0-100% single-tile progress into overall job progress!
                onProgress: () => {},
                onLog: (line) => {
                  if (!/^\[0\s/.test(line)) log(line);
                },
              },
              tileInStats,
              expected,
            );
            activeTileSize = Math.min(activeTileSize || cropSize, res.usedTileSize);
            totalRetries += res.retries + 1;
            if (res.gpuName) detectedGpu = res.gpuName;
          } catch (retryErr) {
            if (cb.isCancelled()) throw retryErr;
            const msg = retryErr instanceof Error ? retryErr.message : String(retryErr);
            if (prefix === 't') {
              manifest.failedTileIndex = i;
              manifest.failedReason = msg;
              manifest.recentLogs = recentLogs.slice();
              saveManifest(tmpDir, manifest);
            }
            log(`ABORT STITCH: tile #${i + 1}/${targetTiles.length} failed (${msg}). Preserved temp dir: ${tmpDir}`);
            throw new TileFailureError(`Tile ${i + 1}/${targetTiles.length} failed: ${msg}`, tmpDir, i);
          } finally {
            fs.rmSync(singleIn, { force: true });
          }
        }

        completedSoFar++;
        // Tick overall progress & ETA immediately after each tile completes (essential during single-tile retries!)
        cb.onProgress(Math.min(92, ((progressOffset + completedSoFar) / totalWorkUnits) * 92));
        if (prefix === 't') {
          manifest.completedTiles.push(i);
          manifest.failedTileIndex = null;
          manifest.failedReason = null;
          manifest.recentLogs = recentLogs.slice();
          saveManifest(tmpDir, manifest);
        }
      }

      fs.rmSync(batchInDir, { recursive: true, force: true });
      fs.rmSync(batchOutDir, { recursive: true, force: true });
      cb.onProgress(Math.min(92, ((progressOffset + completedSoFar) / totalWorkUnits) * 92));
    }
    cb.onProgress(Math.min(92, ((progressOffset + targetTiles.length) / totalWorkUnits) * 92));
  };

  try {
    // Pass 1: batch un-split tiles (model stays loaded in VRAM!), strict per-tile verify + retry
    await runBatchForTiles(tiles, tilePaths, 't', 0, resuming);

    // Stitch Pass 1 & run post-stitch sharpness (Laplacian variance) + overlap disagreement audit
    let stitchedBgra = Buffer.alloc(outW * outH * 4);
    let audit = await stitchPassTiles(tiles, tilePaths, outW, outH, engineScale, srcImg, stitchedBgra, 'replace');
    let flags = auditTileSharpness(audit.metrics);

    if (flags.length > 0) {
      log(`Sharpness/overlap audit flagged ${flags.length} tile(s): ${flags.map((f) => `#${f.index + 1} (${f.reasons.join(', ')})`).join('; ')}`);
      for (let fIdx = 0; fIdx < flags.length; fIdx++) {
        const flag = flags[fIdx];
        if (cb.waitIfPaused) await cb.waitIfPaused();
        if (cb.isCancelled()) throw new Error('cancelled');
        flaggedTiles.push(flag.index);
        const tile = tiles[flag.index];
        // Rerun with shifted +32px padded context crop (kept <= 256 if possible) and TTA (-x) enabled
        const pad = Math.min(32, Math.floor((256 - Math.max(tile.width, tile.height)) / 2));
        const safePad = Math.max(0, pad);
        const px = Math.max(0, tile.x - safePad);
        const py = Math.max(0, tile.y - safePad);
        const pw = Math.min(inW - px, tile.x + tile.width + safePad - px);
        const ph = Math.min(inH - py, tile.y + tile.height + safePad - py);
        const rerunIn = path.join(tmpDir, `rerun-in-${flag.index}.png`);
        const rerunOut = path.join(tmpDir, `rerun-out-${flag.index}.png`);
        const paddedCrop = srcImg.crop({ x: px, y: py, width: pw, height: ph });
        fs.writeFileSync(rerunIn, paddedCrop.toPNG());
        const rerunInStats = computePixelStats(paddedCrop.resize({ width: 64, height: 64, quality: 'good' }).toBitmap(), 'bgra');
        try {
          log(`Re-running flagged tile #${flag.index + 1} (${pw}×${ph}) with TTA (-x)…`);
          const res = await runEngineWithRetry(
            rerunIn,
            rerunOut,
            runSettings,
            { scale: engineScale, format: 'png', tileSize: Math.min(256, Math.max(pw, ph)), threads: effectiveThreads, tta: true },
            {
              ...cb,
              // Keep overall bar smooth during audit reruns instead of resetting to 0% per tile!
              onProgress: () => {},
              onLog: (line) => { if (!/^\[0\s/.test(line)) log(line); },
            },
            rerunInStats,
            { width: pw * engineScale, height: ph * engineScale },
          );
          totalRetries += res.retries;
          const croppedBack = nativeImage
            .createFromPath(rerunOut)
            .crop({
              x: (tile.x - px) * engineScale,
              y: (tile.y - py) * engineScale,
              width: tile.width * engineScale,
              height: tile.height * engineScale,
            });
          fs.writeFileSync(tilePaths[flag.index], croppedBack.toPNG());
          await validateImageFileAsync(
            tilePaths[flag.index],
            undefined,
            {
              width: tile.width * engineScale,
              height: tile.height * engineScale,
            },
            validateImageFile,
          );
          rerunTiles.push(flag.index);
        } catch (err) {
          log(`Rerun for flagged tile #${flag.index + 1} failed (${err instanceof Error ? err.message : err})`);
        } finally {
          fs.rmSync(rerunIn, { force: true });
          fs.rmSync(rerunOut, { force: true });
        }
        cb.onProgress(Math.min(95, 92 + ((fIdx + 1) / Math.max(1, flags.length)) * 3));
      }

      if (rerunTiles.length > 0) {
        log(`Restitching after re-running ${rerunTiles.length} flagged tile(s) and rechecking sharpness…`);
        stitchedBgra = Buffer.alloc(outW * outH * 4);
        audit = await stitchPassTiles(tiles, tilePaths, outW, outH, engineScale, srcImg, stitchedBgra, 'replace');
        flags = auditTileSharpness(audit.metrics);
        log(`Recheck complete: ${flags.length === 0 ? 'all tiles clean' : `${flags.length} tile(s) still flagged (${flags.map((f) => `#${f.index + 1}`).join(', ')})`}`);
      }
    }

    // Optional second shifted-grid pass blended 50/50 over interiors
    if (shiftedTiles.length > 0) {
      log(`Running shifted Pass 2 (${shiftedTiles.length} tiles, un-split batch)…`);
      const shiftedPaths = shiftedTiles.map((_t, idx) => path.join(tmpDir, `s-out-${idx}.png`));
      await runBatchForTiles(shiftedTiles, shiftedPaths, 's', tiles.length, false);
      await stitchPassTiles(shiftedTiles, shiftedPaths, outW, outH, engineScale, srcImg, stitchedBgra, 'shifted-half');
    }

    const finalStats = computePixelStats(stitchedBgra, 'bgra');
    const finalIssue = validateOutputStats(finalStats, inputStats);
    if (finalIssue) {
      throw new Error(finalIssue);
    }

    if (settings.postDownscale && engineScale === 4) {
      log(`Stitch complete (${outW}×${outH}); downscaling 4x → 2x…`);
      const half = downscaleHalfBgra(stitchedBgra, outW, outH);
      await writeBgraBufferAsPng(outputPngPath, half.width, half.height, half.buffer);
      cb.onProgress(96);
      succeeded = true;
      return {
        usedTiling: true,
        tileCount: tiles.length,
        shiftedTileCount: shiftedTiles.length,
        usedTileSize: Math.min(cropSize, activeTileSize > 0 ? activeTileSize : cropSize),
        retries: totalRetries,
        outputWidth: half.width,
        outputHeight: half.height,
        finalPngPath: outputPngPath,
        downscaledFrom: { width: outW, height: outH },
        gpuName: detectedGpu,
        flaggedTiles,
        rerunTiles,
        remainingFlags: flags.map((f) => f.index),
        auditMetrics: audit.metrics,
      };
    }

    log(`Stitch complete (${outW}×${outH}); writing PNG…`);
    await writeBgraBufferAsPng(outputPngPath, outW, outH, stitchedBgra);
    cb.onProgress(96);
    succeeded = true;
    return {
      usedTiling: true,
      tileCount: tiles.length,
      shiftedTileCount: shiftedTiles.length,
      usedTileSize: Math.min(cropSize, activeTileSize > 0 ? activeTileSize : cropSize),
      retries: totalRetries,
      outputWidth: outW,
      outputHeight: outH,
      finalPngPath: outputPngPath,
      gpuName: detectedGpu,
      flaggedTiles,
      rerunTiles,
      remainingFlags: flags.map((f) => f.index),
      auditMetrics: audit.metrics,
    };
  } finally {
    if (succeeded) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
}
