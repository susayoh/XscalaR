import * as fs from 'fs';
import {
  analyzeImagePixels,
  AutoFaceInfo,
  AutoImageProfile,
  AutoPlan,
  blendContentAwareRgba,
  judgeUpscaledOutput,
  planAutoPipeline,
  QualityScorecard,
  rebalanceAutoWeights,
} from '../src/lib/auto-mode';
import { clampJpgQuality, Settings } from '../src/lib/engine';
import { decodeYuNetOutputs, rgbaToYunetBgrNchw, YUNET_INPUT_SIZE } from '../src/lib/face-restore';

/**
 * Fast optional CPU YuNet face scan (<100ms) for Auto Mode routing.
 * Returns null gracefully if the detector model isn't downloaded yet.
 */
export async function detectFacesForAuto(inputPath: string, detectorPath?: string): Promise<AutoFaceInfo | null> {
  if (!detectorPath || !fs.existsSync(detectorPath)) return null;
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const ort = require('onnxruntime-node');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');

  const meta = await sharp(inputPath).rotate().metadata();
  const imgW = meta.width || 640;
  const imgH = meta.height || 640;
  const detScale = YUNET_INPUT_SIZE / Math.max(imgW, imgH);
  const scaledW = Math.max(1, Math.round(imgW * detScale));
  const scaledH = Math.max(1, Math.round(imgH * detScale));
  const padX = Math.floor((YUNET_INPUT_SIZE - scaledW) / 2);
  const padY = Math.floor((YUNET_INPUT_SIZE - scaledH) / 2);

  const detCanvas = await sharp(inputPath)
    .rotate()
    .resize(scaledW, scaledH, { fit: 'fill' })
    .extend({
      top: padY,
      bottom: YUNET_INPUT_SIZE - scaledH - padY,
      left: padX,
      right: YUNET_INPUT_SIZE - scaledW - padX,
      background: { r: 0, g: 0, b: 0, alpha: 255 },
    })
    .ensureAlpha()
    .raw()
    .toBuffer();

  const session = await ort.InferenceSession.create(detectorPath, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
  });
  try {
    const tensor = new ort.Tensor('float32', rgbaToYunetBgrNchw(detCanvas, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE), [
      1,
      3,
      YUNET_INPUT_SIZE,
      YUNET_INPUT_SIZE,
    ]);
    const out = await session.run({ [session.inputNames[0]]: tensor });
    const faces = decodeYuNetOutputs(out, YUNET_INPUT_SIZE, 0.62, 0.35)
      .map((f) => ({ w: f.bbox.width / detScale, h: f.bbox.height / detScale }))
      .filter((f) => f.w >= 24 && f.h >= 24);
    if (!faces.length) return { count: 0, smallestFacePx: 0, largestFacePx: 0 };
    const sizes = faces.map((f) => Math.min(f.w, f.h));
    return {
      count: faces.length,
      smallestFacePx: Math.min(...sizes),
      largestFacePx: Math.max(...sizes),
    };
  } finally {
    try {
      await session.release();
    } catch {
      // ignore
    }
  }
}

export async function analyzeInputImage(inputPath: string, detectorPath?: string): Promise<AutoImageProfile> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');
  const [sample, faces] = await Promise.all([
    sharp(inputPath)
      .rotate()
      .resize(512, 512, { fit: 'inside', withoutEnlargement: true })
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true }),
    detectFacesForAuto(inputPath, detectorPath).catch(() => null),
  ]);

  return analyzeImagePixels(sample.data, sample.info.width, sample.info.height, faces);
}

export async function buildAutoPlan(
  inputPath: string,
  detectorPath: string | undefined,
  installedNcnnIds: string[] | null,
  availableOnnxIds?: readonly string[],
): Promise<{ profile: AutoImageProfile; plan: AutoPlan }> {
  const profile = await analyzeInputImage(inputPath, detectorPath);
  const plan = planAutoPipeline(profile, installedNcnnIds, availableOnnxIds);
  return { profile, plan };
}

/**
 * Performs content-aware edge-masked blend between base & detail pass PNGs,
 * scores the result with the local Quality Judge, and auto-rebalances weights
 * once (zero extra GPU inference!) if halos/noise or softness are detected.
 */
export async function blendAndJudgeAutoOutput(params: {
  inputPath: string;
  basePath: string;
  detailPath: string;
  outPath: string;
  plan: AutoPlan;
  format: Settings['format'];
  jpgQuality: number;
  onLog: (line: string) => void;
}): Promise<{ qualityScore: QualityScorecard; usedWeights: AutoPlan['blendWeights'] }> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');

  const decBase = await sharp(params.basePath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const targetW = decBase.info.width;
  const targetH = decBase.info.height;
  const decDetail = await sharp(params.detailPath)
    .ensureAlpha()
    .resize(targetW, targetH, { kernel: 'lanczos3', fit: 'fill' })
    .raw()
    .toBuffer({ resolveWithObject: true });

  const inSample = await sharp(params.inputPath)
    .rotate()
    .resize(384, 384, { fit: 'inside', withoutEnlargement: true })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const inW = inSample.info.width;
  const inH = inSample.info.height;

  const scoreBuffer = async (rgba: Buffer): Promise<QualityScorecard> => {
    const [downToIn, outSample] = await Promise.all([
      sharp(rgba, { raw: { width: targetW, height: targetH, channels: 4 } })
        .resize(inW, inH, { kernel: 'lanczos3', fit: 'fill' })
        .raw()
        .toBuffer(),
      sharp(rgba, { raw: { width: targetW, height: targetH, channels: 4 } })
        .resize(512, 512, { fit: 'inside', withoutEnlargement: true })
        .raw()
        .toBuffer({ resolveWithObject: true }),
    ]);
    return judgeUpscaledOutput({
      inputRgba: inSample.data,
      inputDownscaledOutRgba: downToIn,
      inW,
      inH,
      outSampleRgba: outSample.data,
      outSW: outSample.info.width,
      outSH: outSample.info.height,
      category: params.plan.category,
      modelsUsed: `${params.plan.primaryModel}+${params.plan.secondaryModel}`,
    });
  };

  let usedWeights = params.plan.blendWeights;
  let blended = blendContentAwareRgba(decBase.data, decDetail.data, targetW, targetH, usedWeights);
  let score = await scoreBuffer(blended);
  params.onLog(
    `Quality Judge [pass 1]: overall=${score.overall}/10 (sharp=${score.sharpness}, faithful=${score.faithfulness}, artifacts=${score.artifactSafety}) — ${score.notes.join('; ')}`,
  );

  const reb = rebalanceAutoWeights(score, usedWeights);
  if (reb.adjusted) {
    params.onLog(`Auto-Rebalance: ${reb.reason}`);
    const altBlended = blendContentAwareRgba(decBase.data, decDetail.data, targetW, targetH, reb.weights);
    const altScore = await scoreBuffer(altBlended);
    if (altScore.overall >= score.overall) {
      blended = altBlended;
      usedWeights = reb.weights;
      score = { ...altScore, verdict: 'rebalanced' };
      params.onLog(
        `Quality Judge [rebalanced]: overall=${score.overall}/10 (sharp=${score.sharpness}, faithful=${score.faithfulness}, artifacts=${score.artifactSafety})`,
      );
    } else {
      params.onLog(
        `Quality Judge kept initial blend (${score.overall}/10 vs rebalanced ${altScore.overall}/10).`,
      );
    }
  }

  let pipeline = sharp(blended, { raw: { width: targetW, height: targetH, channels: 4 } });
  if (params.format === 'jpg') {
    await pipeline
      .flatten({ background: { r: 0, g: 0, b: 0 } })
      .jpeg({ quality: clampJpgQuality(params.jpgQuality), mozjpeg: false })
      .toFile(params.outPath);
  } else if (params.format === 'webp') {
    await pipeline.webp({ quality: 92 }).toFile(params.outPath);
  } else {
    await pipeline.png({ compressionLevel: 6 }).toFile(params.outPath);
  }

  return { qualityScore: score, usedWeights };
}
