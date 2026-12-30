import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { parentPort, workerData } from 'worker_threads';
import {
  computePixelStats,
  computeTargetOutputSize,
  computeTileGrid,
  downscaleHalfSize,
  featherAlpha,
  TileSpec,
  validateOutputStats,
} from '../src/lib/engine';
import {
  isLikelyFp16Model,
  ModelSpec,
  nchwFloat32ToRgba,
  nextOnnxFallbackTileSize,
  OnnxProvider,
  rgbaToNchwFloat32,
} from '../src/lib/models';

export interface OnnxWorkerInput {
  modelPath: string;
  modelSpec: ModelSpec;
  inputPath: string;
  outputPath: string;
  preferredProvider: OnnxProvider;
  tileSize: number;
  overlap: number;
  targetScale?: 2 | 3 | 4;
  postDownscale: boolean;
  format: 'png' | 'jpg' | 'webp';
  jpgQuality: number;
  allowFp16: boolean;
  resumeDir?: string;
}

interface OnnxManifest {
  modelId: string;
  provider: string;
  inputPath: string;
  outputPath: string;
  tileSize: number;
  overlap: number;
  tiles: TileSpec[];
  completedTiles: number[];
  failedTileIndex: number | null;
  failedReason: string | null;
  updatedAt: string;
}

const port = parentPort!;
const sendLog = (line: string) => port.postMessage({ type: 'log', line });
const sendProgress = (pct: number) => port.postMessage({ type: 'progress', pct });

let isPaused = false;
let resumeResolvers: Array<() => void> = [];

port.on('message', (msg: { type?: string }) => {
  if (!msg) return;
  if (msg.type === 'pause') {
    isPaused = true;
  } else if (msg.type === 'resume') {
    isPaused = false;
    const list = resumeResolvers;
    resumeResolvers = [];
    for (const r of list) r();
  }
});

async function waitIfPaused(label: string): Promise<void> {
  if (!isPaused) return;
  sendLog(`PAUSED ${label}`);
  port.postMessage({ type: 'paused', paused: true });
  await new Promise<void>((resolve) => {
    if (!isPaused) resolve();
    else resumeResolvers.push(resolve);
  });
  sendLog(`RESUMED ${label}`);
  port.postMessage({ type: 'paused', paused: false });
}

function extractSubRgba(src: Buffer, srcW: number, x: number, y: number, w: number, h: number): Buffer {
  const out = Buffer.alloc(w * h * 4);
  for (let row = 0; row < h; row++) {
    const start = ((y + row) * srcW + x) * 4;
    src.copy(out, row * w * 4, start, start + w * 4);
  }
  return out;
}

function blendTileInto(
  dst: Buffer,
  dstW: number,
  tileRgba: Buffer,
  ox: number,
  oy: number,
  tileW: number,
  tileH: number,
  ovLeft: number,
  ovTop: number,
) {
  for (let ly = 0; ly < tileH; ly++) {
    const wy = ly < ovTop ? featherAlpha(ly, ovTop) : 1;
    const dstRow = ((oy + ly) * dstW + ox) * 4;
    const srcRow = ly * tileW * 4;
    if (wy === 1 && ovLeft === 0) {
      tileRgba.copy(dst, dstRow, srcRow, srcRow + tileW * 4);
      continue;
    }
    for (let lx = 0; lx < tileW; lx++) {
      const wx = lx < ovLeft ? featherAlpha(lx, ovLeft) : 1;
      const s = srcRow + lx * 4;
      const d = dstRow + lx * 4;
      if (wx === 1 && wy === 1) {
        dst[d] = tileRgba[s];
        dst[d + 1] = tileRgba[s + 1];
        dst[d + 2] = tileRgba[s + 2];
        dst[d + 3] = tileRgba[s + 3];
      } else {
        const a = wx * wy;
        const inv = 1 - a;
        dst[d] = Math.round(dst[d] * inv + tileRgba[s] * a);
        dst[d + 1] = Math.round(dst[d + 1] * inv + tileRgba[s + 1] * a);
        dst[d + 2] = Math.round(dst[d + 2] * inv + tileRgba[s + 2] * a);
        dst[d + 3] = 255;
      }
    }
  }
}

async function run() {
  const input: OnnxWorkerInput = workerData;
  const { modelPath, modelSpec, inputPath, outputPath, preferredProvider, overlap, postDownscale, format, jpgQuality, allowFp16 } = input;
  const scale = modelSpec.scale;

  if (isLikelyFp16Model(modelSpec) && !allowFp16) {
    throw new Error(
      `Model ${modelSpec.displayName} appears to be FP16. FP16 DAT2/SR graphs can emit NaNs/drift on DirectML. Enable "Allow FP16 ONNX models" in Settings to run it explicitly.`,
    );
  }
  if (!fs.existsSync(modelPath)) {
    throw new Error(`ONNX model file missing: ${modelPath}`);
  }

  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const ort = require('onnxruntime-node');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');

  let activeProvider: OnnxProvider = preferredProvider;
  const sessionRef: { current: import('onnxruntime-node').InferenceSession | null } = { current: null };

  const releaseSession = async () => {
    const s = sessionRef.current;
    if (!s) return;
    sessionRef.current = null;
    try {
      await s.release();
    } catch {
      // ignore release error
    }
  };

  const createSession = async (provider: OnnxProvider) => {
    await releaseSession();
    if (provider === 'dml') {
      try {
        // Microsoft recommends enableMemPattern=false + sequential execution for DirectML stability & lower VRAM
        const s = await ort.InferenceSession.create(modelPath, {
          executionProviders: [{ name: 'dml', deviceId: 0 }],
          graphOptimizationLevel: 'all',
          enableMemPattern: false,
          executionMode: 'sequential',
        });
        activeProvider = 'dml';
        sessionRef.current = s;
        return s;
      } catch (err) {
        sendLog(`ONNX DirectML init failed (${err instanceof Error ? err.message : err}) — falling back to CPU provider`);
        activeProvider = 'cpu';
      }
    }
    const cpuSession = await ort.InferenceSession.create(modelPath, {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
    });
    activeProvider = 'cpu';
    sessionRef.current = cpuSession;
    return cpuSession;
  };

  const initialSession = await createSession(preferredProvider);
  const inputName =
    modelSpec.inputName && initialSession.inputNames.includes(modelSpec.inputName)
      ? modelSpec.inputName
      : initialSession.inputNames[0];
  const outputName =
    modelSpec.outputName && initialSession.outputNames.includes(modelSpec.outputName)
      ? modelSpec.outputName
      : initialSession.outputNames[0];

  sendLog(
    `ONNX session ready: model=${modelSpec.id}, provider=${activeProvider === 'dml' ? 'DirectML' : 'CPU'}, input=${inputName}, output=${outputName}, precision=${modelSpec.precision || 'fp32'}`,
  );

  // Decode input with sharp (auto-applies EXIF orientation, normalizes to RGBA)
  const decoded = await sharp(inputPath).rotate().ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const inW = decoded.info.width;
  const inH = decoded.info.height;
  const inRgba = decoded.data;
  const inputStats = computePixelStats(inRgba, 'rgba');

  // Alpha handling: pass-through (extract alpha, upscale RGB, Lanczos3-resize alpha, rejoin)
  let hasAlpha = false;
  let alphaPlane: Buffer | null = null;
  for (let i = 3; i < inRgba.length; i += 4) {
    if (inRgba[i] < 255) {
      hasAlpha = true;
      break;
    }
  }
  if (hasAlpha) {
    alphaPlane = Buffer.alloc(inW * inH);
    for (let i = 0; i < inW * inH; i++) {
      alphaPlane[i] = inRgba[i * 4 + 3];
    }
    sendLog('Alpha channel detected: passing through via Lanczos3 resize');
  }

  let effectiveTileSize = input.tileSize > 0 ? input.tileSize : 256;
  const tiles = computeTileGrid(inW, inH, effectiveTileSize, overlap);
  const outW = inW * scale;
  const outH = inH * scale;
  const outRgba = Buffer.alloc(outW * outH * 4);

  const resuming = Boolean(input.resumeDir && fs.existsSync(input.resumeDir));
  const tmpDir = resuming ? input.resumeDir! : fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-onnx-tiles-'));
  let succeeded = false;
  let totalRetries = 0;

  const manifest: OnnxManifest = {
    modelId: modelSpec.id,
    provider: activeProvider,
    inputPath,
    outputPath,
    tileSize: effectiveTileSize,
    overlap,
    tiles,
    completedTiles: [],
    failedTileIndex: null,
    failedReason: null,
    updatedAt: new Date().toISOString(),
  };

  const saveManifest = () => {
    manifest.updatedAt = new Date().toISOString();
    manifest.provider = activeProvider;
    manifest.tileSize = effectiveTileSize;
    fs.writeFileSync(path.join(tmpDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
  };

  const runSinglePatch = async (patchRgba: Buffer, pw: number, ph: number): Promise<Buffer> => {
    const chw = rgbaToNchwFloat32(patchRgba, pw, ph);
    const tensor = new ort.Tensor('float32', chw, [1, 3, ph, pw]);
    const activeSession = sessionRef.current ?? (await createSession(activeProvider));
    const outputs = await activeSession.run({ [inputName]: tensor });
    const outTensor = outputs[outputName];
    if (!outTensor) {
      throw new Error(`Missing output tensor "${outputName}"`);
    }
    const dims = outTensor.dims;
    const expectedH = ph * scale;
    const expectedW = pw * scale;
    if (dims.length !== 4 || dims[1] !== 3 || dims[2] !== expectedH || dims[3] !== expectedW) {
      throw new Error(`Unexpected ONNX output shape [${dims.join('×')}], expected [1×3×${expectedH}×${expectedW}]`);
    }
    const data = outTensor.data as Float32Array;
    const conv = nchwFloat32ToRgba(data, expectedW, expectedH);
    if (conv.hasNonFinite) {
      throw new Error(`Non-finite (NaN/Infinity) output detected (${conv.nonFiniteCount} pixels)`);
    }
    const patchInStats = computePixelStats(patchRgba, 'rgba');
    const patchOutStats = computePixelStats(conv.buffer, 'rgba');
    const issue = validateOutputStats(patchOutStats, patchInStats);
    if (issue) {
      throw new Error(issue);
    }
    return conv.buffer;
  };

  const runTileWithAutoHalving = async (
    tileRgba: Buffer,
    tw: number,
    th: number,
    startTile: number,
    tileLabel: string,
  ): Promise<Buffer> => {
    let curTile = startTile;
    while (true) {
      try {
        if (tw <= curTile && th <= curTile) {
          return await runSinglePatch(tileRgba, tw, th);
        }
        // Split tile into overlapped sub-tiles matching curTile and feather-blend back
        const subOverlap = Math.min(overlap, Math.max(16, Math.floor(curTile / 4)));
        const subGrid = computeTileGrid(tw, th, curTile, subOverlap);
        const subOut = Buffer.alloc(tw * scale * th * scale * 4);
        for (const sub of subGrid) {
          const subIn = extractSubRgba(tileRgba, tw, sub.x, sub.y, sub.width, sub.height);
          const subRes = await runSinglePatch(subIn, sub.width, sub.height);
          blendTileInto(
            subOut,
            tw * scale,
            subRes,
            sub.x * scale,
            sub.y * scale,
            sub.width * scale,
            sub.height * scale,
            sub.overlapLeft * scale,
            sub.overlapTop * scale,
          );
        }
        return subOut;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const nextTile = nextOnnxFallbackTileSize(curTile);
        if (nextTile !== null && nextTile < curTile) {
          totalRetries++;
          sendLog(
            `ONNX tile ${tileLabel} failed (${msg}) [provider=${activeProvider}, tile=${curTile}] — retrying at half tile size ${curTile} → ${nextTile}`,
          );
          effectiveTileSize = Math.min(effectiveTileSize, nextTile);
          // Rebuild DML session after OOM/device error so allocator starts clean
          if (/alloc|memory|dml|directml|device|hresult|887a|8007000e|session/i.test(msg)) {
            await createSession(activeProvider);
          }
          curTile = nextTile;
          continue;
        }
        // Final fallback: if DirectML still fails at 64, log cleanly (don't silently mark black!)
        throw new Error(`${msg} (model=${modelSpec.id}, provider=${activeProvider}, tile=${curTile})`);
      }
    }
  };

  sendLog(
    `${resuming ? 'Resuming ONNX' : 'ONNX tiled run'}: ${inW}×${inH} → ${tiles.length} tiles (tile=${effectiveTileSize}, overlap=${overlap}px, scale=${scale}x, provider=${activeProvider === 'dml' ? 'DirectML' : 'CPU'})`,
  );

  const startedAt = Date.now();
  try {
    for (let i = 0; i < tiles.length; i++) {
      await waitIfPaused(`before ONNX tile #${i + 1}/${tiles.length}`);
      const tile = tiles[i];
      const tileCachePath = path.join(tmpDir, `tile-${i}.raw`);
      const tileWOut = tile.width * scale;
      const tileHOut = tile.height * scale;
      let tileOutRgba: Buffer | null = null;

      if (resuming && fs.existsSync(tileCachePath)) {
        const cached = fs.readFileSync(tileCachePath);
        if (cached.length === tileWOut * tileHOut * 4) {
          const cIn = extractSubRgba(inRgba, inW, tile.x, tile.y, tile.width, tile.height);
          const issue = validateOutputStats(computePixelStats(cached, 'rgba'), computePixelStats(cIn, 'rgba'));
          if (!issue) {
            tileOutRgba = cached;
            manifest.completedTiles.push(i);
            sendLog(`RESUMED verified ONNX tile #${i + 1}/${tiles.length}`);
          }
        }
      }

      if (!tileOutRgba) {
        const tileIn = extractSubRgba(inRgba, inW, tile.x, tile.y, tile.width, tile.height);
        try {
          tileOutRgba = await runTileWithAutoHalving(tileIn, tile.width, tile.height, effectiveTileSize, `#${i + 1}/${tiles.length}`);
          fs.writeFileSync(tileCachePath, tileOutRgba);
          manifest.completedTiles.push(i);
          manifest.failedTileIndex = null;
          manifest.failedReason = null;
          saveManifest();
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          manifest.failedTileIndex = i;
          manifest.failedReason = msg;
          saveManifest();
          sendLog(`ABORT ONNX STITCH: tile #${i + 1}/${tiles.length} failed (${msg}). Preserved temp dir: ${tmpDir}`);
          port.postMessage({
            type: 'error',
            message: `ONNX tile ${i + 1}/${tiles.length} failed: ${msg}`,
            resumeDir: tmpDir,
            failedTileIndex: i,
            modelId: modelSpec.id,
            provider: activeProvider,
            tileSize: effectiveTileSize,
          });
          return;
        }
      }

      blendTileInto(
        outRgba,
        outW,
        tileOutRgba,
        tile.x * scale,
        tile.y * scale,
        tileWOut,
        tileHOut,
        tile.overlapLeft * scale,
        tile.overlapTop * scale,
      );

      sendProgress(Math.min(95, ((i + 1) / tiles.length) * 95));
    }

    // Release DirectML session promptly to free VRAM before encoding
    await releaseSession();

    // Validate stitched output before writing
    const stitchedIssue = validateOutputStats(computePixelStats(outRgba, 'rgba'), inputStats);
    if (stitchedIssue) {
      throw new Error(`ONNX stitched output invalid: ${stitchedIssue}`);
    }

    const desiredScale: 2 | 3 | 4 = postDownscale ? 2 : (input.targetScale ?? scale);
    const finalDim =
      desiredScale === scale
        ? { width: outW, height: outH }
        : postDownscale && scale === 4 && desiredScale === 2
          ? downscaleHalfSize(outW, outH)
          : computeTargetOutputSize(inW, inH, desiredScale);
    if (desiredScale !== scale) {
      sendLog(`Resizing ONNX ${scale}x (${outW}×${outH}) → ${desiredScale}x (${finalDim.width}×${finalDim.height}) via Lanczos3`);
    }
    let pipeline: import('sharp').Sharp;

    if (hasAlpha && alphaPlane) {
      // Materialize RGB separately so sharp never reorders removeAlpha() against joinChannel()
      let rgbPipeline = sharp(outRgba, { raw: { width: outW, height: outH, channels: 4 } }).removeAlpha();
      if (finalDim.width !== outW || finalDim.height !== outH) {
        rgbPipeline = rgbPipeline.resize(finalDim.width, finalDim.height, { kernel: 'lanczos3' });
      }
      const rgbBuf = await rgbPipeline.raw().toBuffer();
      const resizedAlpha = await sharp(alphaPlane, { raw: { width: inW, height: inH, channels: 1 } })
        .resize(finalDim.width, finalDim.height, { kernel: 'lanczos3' })
        .toColourspace('b-w')
        .raw()
        .toBuffer();
      pipeline = sharp(rgbBuf, { raw: { width: finalDim.width, height: finalDim.height, channels: 3 } }).joinChannel(
        resizedAlpha,
        { raw: { width: finalDim.width, height: finalDim.height, channels: 1 } },
      );
    } else {
      pipeline = sharp(outRgba, { raw: { width: outW, height: outH, channels: 4 } }).removeAlpha();
      if (finalDim.width !== outW || finalDim.height !== outH) {
        pipeline = pipeline.resize(finalDim.width, finalDim.height, { kernel: 'lanczos3' });
      }
    }

    fs.mkdirSync(path.dirname(outputPath), { recursive: true });
    if (format === 'jpg') {
      await pipeline.jpeg({ quality: jpgQuality, mozjpeg: false }).toFile(outputPath);
    } else if (format === 'webp') {
      await pipeline.webp({ quality: 92 }).toFile(outputPath);
    } else {
      await pipeline.png({ compressionLevel: 6 }).toFile(outputPath);
    }

    // Strict final output verification on disk
    if (!fs.existsSync(outputPath) || fs.statSync(outputPath).size <= 0) {
      throw new Error(`Output file missing or empty after encode: ${outputPath}`);
    }
    const meta = await sharp(outputPath).metadata();
    if (meta.width !== finalDim.width || meta.height !== finalDim.height) {
      throw new Error(
        `Output dimension mismatch: got ${meta.width}×${meta.height}, expected ${finalDim.width}×${finalDim.height}`,
      );
    }
    const checkSample = await sharp(outputPath).ensureAlpha().resize(128, 128, { fit: 'fill' }).raw().toBuffer();
    const fileStats = computePixelStats(checkSample, 'rgba');
    const fileIssue = validateOutputStats(fileStats, inputStats);
    if (fileIssue) {
      throw new Error(`Encoded output failed validation: ${fileIssue}`);
    }

    succeeded = true;
    sendProgress(100);
    const elapsedSec = ((Date.now() - startedAt) / 1000).toFixed(2);
    sendLog(
      `ONNX complete: ${modelSpec.id}, provider=${activeProvider === 'dml' ? 'DirectML' : 'CPU'}, tile=${effectiveTileSize}, retries=${totalRetries}, ${inW}×${inH} → ${finalDim.width}×${finalDim.height} (${elapsedSec}s)`,
    );
    port.postMessage({
      type: 'done',
      provider: activeProvider,
      usedTileSize: effectiveTileSize,
      retries: totalRetries,
      outputWidth: finalDim.width,
      outputHeight: finalDim.height,
      bytes: fs.statSync(outputPath).size,
      stats: fileStats,
    });
  } finally {
    await releaseSession();
    port.removeAllListeners('message');
    if (succeeded) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
}

run()
  .catch((err) => {
    port.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  })
  .finally(() => {
    port.removeAllListeners('message');
  });
