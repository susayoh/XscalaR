import * as fs from 'fs';
import * as path from 'path';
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

/**
 * Runs optional CPU pre-processing (JPEG de-block, gentle denoise, light deblur)
 * before handing the image to NCNN or ONNX, preventing models from amplifying noise.
 */
export async function applyPreProcessFile(
  inputPath: string,
  outputPngPath: string,
  opts: PreProcessOptions,
): Promise<boolean> {
  if (!hasPreProcess(opts)) return false;

  const denoise = clampPct(opts.preDenoise);
  const deblur = clampPct(opts.preDeblur);
  let pipeline = sharp(inputPath, { limitInputPixels: false }).rotate();

  // Gentle JPEG block smoothing
  if (opts.preDeblock) {
    pipeline = pipeline.blur(0.75);
  }
  // Denoise before upscaling so SR doesn't turn sensor noise into sharp artifacts
  if (denoise > 0) {
    const medianSize = denoise >= 60 ? 5 : 3;
    if (denoise >= 25) {
      pipeline = pipeline.median(medianSize);
    } else {
      const sigma = 0.35 + (denoise / 100) * 0.9;
      pipeline = pipeline.blur(sigma);
    }
  }
  // Light deblur / edge recovery for soft source photos
  if (deblur > 0) {
    const sigma = 0.7 + (deblur / 100) * 0.8;
    const m2 = 0.4 + (deblur / 100) * 1.4;
    pipeline = pipeline.sharpen({ sigma, m1: 0.4, m2 });
  }

  fs.mkdirSync(path.dirname(outputPngPath), { recursive: true });
  await pipeline.png({ compressionLevel: 3 }).toFile(outputPngPath);
  return true;
}

/**
 * Applies optional post-polish (color match back to input, subtle sharpen, natural film grain)
 * onto an in-memory sharp image and writes the encoded output file.
 */
export async function writePostPolishedFile(params: {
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

  let pipeline = sharp(sourcePath, { limitInputPixels: false });
  if (targetSize && targetSize.width > 0 && targetSize.height > 0) {
    pipeline = pipeline.resize(targetSize.width, targetSize.height, { kernel: 'lanczos3' });
  }

  if (sharpenPct > 0) {
    const sigma = 0.65 + (sharpenPct / 100) * 0.9;
    const m2 = 0.35 + (sharpenPct / 100) * 1.6;
    pipeline = pipeline.sharpen({ sigma, m1: 0.3, m2 });
  }

  // Raw pixel operations (color match and/or film grain)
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
