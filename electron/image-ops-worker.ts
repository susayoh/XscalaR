import * as fs from 'fs';
import * as path from 'path';
import { parentPort } from 'worker_threads';
import {
  applyColorMatchRgba,
  applyFilmGrainRgba,
  clampPct,
  computeChannelStats,
  hasPostPolish,
  hasPreProcess,
} from '../src/lib/image-ops';
import type { PostPolishOptions, PreProcessOptions } from '../src/lib/image-ops';

// eslint-disable-next-line @typescript-eslint/no-var-requires
const sharp = require('sharp');
// Avoid libvips keeping file handles open on Windows temp/output files
sharp.cache(false);

export type ImageOpsReq =
  | {
      id: number;
      op: 'pre';
      inputPath: string;
      outputPngPath: string;
      opts: PreProcessOptions;
    }
  | {
      id: number;
      op: 'post';
      sourcePath: string;
      referenceInputPath?: string;
      outPath: string;
      format: 'png' | 'jpg' | 'webp';
      jpgQuality: number;
      targetSize?: { width: number; height: number };
      polish: PostPolishOptions;
    };

export type ImageOpsRes =
  | { id: number; ok: true; didWork: boolean }
  | { id: number; ok: false; error: string };

export async function runPreProcessLocal(
  inputPath: string,
  outputPngPath: string,
  opts: PreProcessOptions,
): Promise<boolean> {
  if (!hasPreProcess(opts)) return false;

  const denoise = clampPct(opts.preDenoise);
  const deblur = clampPct(opts.preDeblur);
  const meta = await sharp(inputPath, { limitInputPixels: false }).metadata();
  const rawW = meta.width || 0;
  const rawH = meta.height || 0;
  // Swap dims mentally if EXIF orientation rotates 90/270 deg (min dim is unchanged)
  const minDim = Math.min(rawW, rawH);

  let pipeline = sharp(inputPath, { limitInputPixels: false }).rotate();

  // Gentle JPEG 8x8 block smoothing (skip on <3px tiny images where blur kernel is invalid)
  if (opts.preDeblock && minDim >= 3) {
    pipeline = pipeline.blur(0.65);
  }
  // Denoise before upscaling so SR doesn't amplify sensor noise; guard libvips median window <= minDim
  if (denoise > 0 && minDim >= 3) {
    if (denoise >= 25) {
      const medianSize = denoise >= 65 && minDim >= 5 ? 5 : 3;
      pipeline = pipeline.median(medianSize);
    } else {
      const sigma = 0.35 + (denoise / 100) * 0.85;
      pipeline = pipeline.blur(sigma);
    }
  }
  // Subtle edge recovery for soft source photos (guard on <3px tiny images)
  if (deblur > 0 && minDim >= 3) {
    const sigma = 0.7 + (deblur / 100) * 0.75;
    const m2 = 0.4 + (deblur / 100) * 1.4;
    pipeline = pipeline.sharpen({ sigma, m1: 0.4, m2 });
  }

  fs.mkdirSync(path.dirname(outputPngPath), { recursive: true });
  await pipeline.png({ compressionLevel: 3 }).toFile(outputPngPath);
  return true;
}

export async function runPostPolishLocal(params: {
  sourcePath: string;
  referenceInputPath?: string;
  outPath: string;
  format: 'png' | 'jpg' | 'webp';
  jpgQuality: number;
  targetSize?: { width: number; height: number };
  polish: PostPolishOptions;
}): Promise<void> {
  const { sourcePath, referenceInputPath, outPath, format, jpgQuality, targetSize, polish } = params;
  const doColorMatch = Boolean(polish.postColorMatch && referenceInputPath && fs.existsSync(referenceInputPath));
  const sharpenPct = clampPct(polish.postSharpen);
  const grainPct = clampPct(polish.postGrain);

  const srcMeta = await sharp(sourcePath, { limitInputPixels: false }).metadata();
  const outW = targetSize?.width && targetSize.width > 0 ? targetSize.width : (srcMeta.width || 0);
  const outH = targetSize?.height && targetSize.height > 0 ? targetSize.height : (srcMeta.height || 0);
  const minOutDim = Math.min(outW, outH);

  let pipeline = sharp(sourcePath, { limitInputPixels: false });
  if (targetSize && targetSize.width > 0 && targetSize.height > 0) {
    pipeline = pipeline.resize(targetSize.width, targetSize.height, { kernel: 'lanczos3' });
  }

  if (sharpenPct > 0 && minOutDim >= 3) {
    const sigma = 0.65 + (sharpenPct / 100) * 0.9;
    const m2 = 0.35 + (sharpenPct / 100) * 1.6;
    pipeline = pipeline.sharpen({ sigma, m1: 0.3, m2 });
  }

  if ((doColorMatch || grainPct > 0) && hasPostPolish(polish)) {
    const { data, info } = await pipeline.ensureAlpha().raw().toBuffer({ resolveWithObject: true });

    if (doColorMatch && referenceInputPath) {
      const refSample = await sharp(referenceInputPath, { limitInputPixels: false })
        .rotate()
        .resize(256, 256, { fit: 'inside' })
        .ensureAlpha()
        .raw()
        .toBuffer();
      const outSample = await sharp(data, { raw: { width: info.width, height: info.height, channels: 4 } })
        .resize(256, 256, { fit: 'inside' })
        .raw()
        .toBuffer();
      const refStats = computeChannelStats(refSample);
      const outStats = computeChannelStats(outSample);
      applyColorMatchRgba(data, refStats, outStats, 0.85);
    }

    if (grainPct > 0) {
      applyFilmGrainRgba(data, grainPct);
    }

    pipeline = sharp(data, { raw: { width: info.width, height: info.height, channels: 4 } });
  }

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  if (format === 'jpg') {
    await pipeline.flatten({ background: { r: 0, g: 0, b: 0 } }).jpeg({ quality: jpgQuality, mozjpeg: false }).toFile(outPath);
  } else if (format === 'webp') {
    await pipeline.webp({ quality: 92 }).toFile(outPath);
  } else {
    await pipeline.png({ compressionLevel: 6 }).toFile(outPath);
  }
}

if (parentPort) {
  const port = parentPort;
  port.on('message', (req: ImageOpsReq) => {
    void (async () => {
      try {
        if (req.op === 'pre') {
          const didWork = await runPreProcessLocal(req.inputPath, req.outputPngPath, req.opts);
          port.postMessage({ id: req.id, ok: true, didWork } satisfies ImageOpsRes);
        } else {
          await runPostPolishLocal(req);
          port.postMessage({ id: req.id, ok: true, didWork: true } satisfies ImageOpsRes);
        }
      } catch (err) {
        port.postMessage({
          id: req.id,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        } satisfies ImageOpsRes);
      }
    })();
  });
}
