import * as fs from 'fs';
import * as path from 'path';
import { parentPort, workerData } from 'worker_threads';
import { computePixelStats, validateOutputStats } from '../src/lib/engine';
import {
  applyAffine,
  buildFeatheredFaceMask,
  clampCodeformerFidelity,
  clampFaceStrength,
  decodeYuNetOutputs,
  estimateSimilarityTransform,
  FACE_RESTORE_SIZE,
  FFHQ_512_LANDMARKS,
  invertAffine,
  rgbaToSignedNchw,
  rgbaToYunetBgrNchw,
  signedNchwToRgba,
  YUNET_INPUT_SIZE,
} from '../src/lib/face-restore';
import type { ModelSpec, OnnxProvider } from '../src/lib/models';

export interface FaceWorkerInput {
  outputPath: string;
  detectorPath: string;
  modelPath: string;
  modelSpec: ModelSpec;
  strength: number;
  codeformerFidelity: number;
  preferredProvider: OnnxProvider;
  format: 'png' | 'jpg' | 'webp';
  jpgQuality: number;
}

const port = parentPort!;
const sendLog = (line: string) => port.postMessage({ type: 'log', line });

function sampleBilinearRgba(
  src: Buffer,
  srcW: number,
  srcH: number,
  x: number,
  y: number,
  out: Buffer,
  outOffset: number,
) {
  const cx = Math.max(0, Math.min(srcW - 1, x));
  const cy = Math.max(0, Math.min(srcH - 1, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(srcW - 1, x0 + 1);
  const y1 = Math.min(srcH - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  const i00 = (y0 * srcW + x0) * 4;
  const i10 = (y0 * srcW + x1) * 4;
  const i01 = (y1 * srcW + x0) * 4;
  const i11 = (y1 * srcW + x1) * 4;
  out[outOffset] = Math.round(src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11);
  out[outOffset + 1] = Math.round(src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11);
  out[outOffset + 2] = Math.round(src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11);
  out[outOffset + 3] = 255;
}

function sampleBilinearScalar(data: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0 || y < 0 || x >= w - 1 || y >= h - 1) return 0;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const i00 = y0 * w + x0;
  return (
    data[i00] * (1 - fx) * (1 - fy) +
    data[i00 + 1] * fx * (1 - fy) +
    data[i00 + w] * (1 - fx) * fy +
    data[i00 + w + 1] * fx * fy
  );
}

async function run() {
  const input: FaceWorkerInput = workerData;
  const { outputPath, detectorPath, modelPath, modelSpec, preferredProvider, format, jpgQuality } = input;
  const strength = clampFaceStrength(input.strength);
  const fidelity = clampCodeformerFidelity(input.codeformerFidelity);

  if (strength <= 0.001) {
    sendLog('Face restore strength is 0% — skipping pass');
    port.postMessage({ type: 'done', facesDetected: 0, facesRestored: 0, provider: 'skipped' });
    return;
  }
  if (!fs.existsSync(outputPath)) throw new Error(`Upscaled output missing: ${outputPath}`);
  if (!fs.existsSync(detectorPath)) throw new Error(`Face detector missing: ${detectorPath}`);
  if (!fs.existsSync(modelPath)) throw new Error(`Face restore model missing: ${modelPath}`);

  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const ort = require('onnxruntime-node');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');

  const decoded = await sharp(outputPath).rotate().ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const imgW = decoded.info.width;
  const imgH = decoded.info.height;
  const imgRgba: Buffer = decoded.data;
  const origStats = computePixelStats(imgRgba, 'rgba');

  // Preserve original alpha plane if present
  let hasAlpha = false;
  let alphaPlane: Buffer | null = null;
  for (let i = 3; i < imgRgba.length; i += 4) {
    if (imgRgba[i] < 255) {
      hasAlpha = true;
      break;
    }
  }
  if (hasAlpha) {
    alphaPlane = Buffer.alloc(imgW * imgH);
    for (let i = 0; i < imgW * imgH; i++) {
      alphaPlane[i] = imgRgba[i * 4 + 3];
    }
  }

  // Letterbox to 640x640 for YuNet face + 5-landmark detection
  const detScale = YUNET_INPUT_SIZE / Math.max(imgW, imgH);
  const scaledW = Math.max(1, Math.round(imgW * detScale));
  const scaledH = Math.max(1, Math.round(imgH * detScale));
  const padX = Math.floor((YUNET_INPUT_SIZE - scaledW) / 2);
  const padY = Math.floor((YUNET_INPUT_SIZE - scaledH) / 2);

  const detCanvas = await sharp(imgRgba, { raw: { width: imgW, height: imgH, channels: 4 } })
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

  const detSession = await ort.InferenceSession.create(detectorPath, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
  });
  let faces;
  try {
    const detTensor = new ort.Tensor('float32', rgbaToYunetBgrNchw(detCanvas, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE), [
      1,
      3,
      YUNET_INPUT_SIZE,
      YUNET_INPUT_SIZE,
    ]);
    const detOut = await detSession.run({ [detSession.inputNames[0]]: detTensor });
    const rawFaces = decodeYuNetOutputs(detOut, YUNET_INPUT_SIZE, 0.6, 0.35);
    faces = rawFaces
      .map((f) => ({
        score: f.score,
        bbox: {
          x: (f.bbox.x - padX) / detScale,
          y: (f.bbox.y - padY) / detScale,
          width: f.bbox.width / detScale,
          height: f.bbox.height / detScale,
        },
        landmarks: f.landmarks.map((pt) => ({
          x: (pt.x - padX) / detScale,
          y: (pt.y - padY) / detScale,
        })) as typeof f.landmarks,
      }))
      .filter((f) => f.bbox.width >= 24 && f.bbox.height >= 24);
  } finally {
    try {
      await detSession.release();
    } catch {
      // ignore
    }
  }

  if (!faces.length) {
    sendLog('Face restore: no faces detected — output unchanged');
    port.postMessage({ type: 'done', facesDetected: 0, facesRestored: 0, provider: 'none' });
    return;
  }

  sendLog(
    `Face restore: detected ${faces.length} face${faces.length === 1 ? '' : 's'} (model=${modelSpec.displayName}, strength=${Math.round(strength * 100)}%${modelSpec.id === 'codeformer' ? `, fidelity=${fidelity.toFixed(2)}` : ''})`,
  );

  // Create face restoration session (DirectML with CPU fallback)
  let activeProvider: OnnxProvider = preferredProvider;
  let session: import('onnxruntime-node').InferenceSession | null = null;
  if (preferredProvider === 'dml') {
    try {
      session = await ort.InferenceSession.create(modelPath, {
        executionProviders: [{ name: 'dml', deviceId: 0 }],
        graphOptimizationLevel: 'all',
        enableMemPattern: false,
        executionMode: 'sequential',
      });
      activeProvider = 'dml';
    } catch (err) {
      sendLog(`Face restore DirectML init failed (${err instanceof Error ? err.message : err}) — falling back to CPU`);
      activeProvider = 'cpu';
    }
  }
  const activeSession: import('onnxruntime-node').InferenceSession =
    session ??
    (await ort.InferenceSession.create(modelPath, {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
    }));
  if (!session) activeProvider = 'cpu';

  const inputName =
    modelSpec.inputName && activeSession.inputNames.includes(modelSpec.inputName)
      ? modelSpec.inputName
      : activeSession.inputNames[0];
  const outputName =
    modelSpec.outputName && activeSession.outputNames.includes(modelSpec.outputName)
      ? modelSpec.outputName
      : activeSession.outputNames[0];
  const needsWeight = activeSession.inputNames.includes('weight');

  const faceMask = buildFeatheredFaceMask(FACE_RESTORE_SIZE);
  const startedAt = Date.now();
  let facesRestored = 0;

  try {
    for (let i = 0; i < faces.length; i++) {
      const face = faces[i];
      const toAligned = estimateSimilarityTransform(face.landmarks, FFHQ_512_LANDMARKS);
      const toImage = invertAffine(toAligned);

      // Warp upscaled face crop into canonical 512x512 aligned space
      const aligned = Buffer.alloc(FACE_RESTORE_SIZE * FACE_RESTORE_SIZE * 4);
      for (let y = 0; y < FACE_RESTORE_SIZE; y++) {
        for (let x = 0; x < FACE_RESTORE_SIZE; x++) {
          const sp = applyAffine(toImage, { x: x + 0.5, y: y + 0.5 });
          sampleBilinearRgba(imgRgba, imgW, imgH, sp.x - 0.5, sp.y - 0.5, aligned, (y * FACE_RESTORE_SIZE + x) * 4);
        }
      }

      const cropInStats = computePixelStats(aligned, 'rgba');
      const feeds: Record<string, import('onnxruntime-node').Tensor> = {
        [inputName]: new ort.Tensor('float32', rgbaToSignedNchw(aligned, FACE_RESTORE_SIZE, FACE_RESTORE_SIZE), [
          1,
          3,
          FACE_RESTORE_SIZE,
          FACE_RESTORE_SIZE,
        ]),
      };
      if (needsWeight) {
        // CodeFormer expects scalar float64 weight tensor with empty shape []
        feeds.weight = new ort.Tensor('float64', Float64Array.from([fidelity]), []);
      }

      const out = await activeSession.run(feeds);
      const outTensor = out[outputName];
      if (!outTensor) {
        sendLog(`Face #${i + 1}: missing output tensor "${outputName}", skipping`);
        continue;
      }
      const conv = signedNchwToRgba(outTensor.data as Float32Array, FACE_RESTORE_SIZE, FACE_RESTORE_SIZE);
      if (conv.hasNonFinite) {
        sendLog(`Face #${i + 1}: non-finite output detected (${conv.nonFiniteCount} px), keeping original face`);
        continue;
      }
      const cropIssue = validateOutputStats(computePixelStats(conv.buffer, 'rgba'), cropInStats);
      if (cropIssue) {
        sendLog(`Face #${i + 1}: restored output failed check (${cropIssue}), keeping original face`);
        continue;
      }

      // Compute tight bounding box in destination image from the 4 aligned corners
      const corners = [
        applyAffine(toImage, { x: 0, y: 0 }),
        applyAffine(toImage, { x: FACE_RESTORE_SIZE, y: 0 }),
        applyAffine(toImage, { x: FACE_RESTORE_SIZE, y: FACE_RESTORE_SIZE }),
        applyAffine(toImage, { x: 0, y: FACE_RESTORE_SIZE }),
      ];
      const minX = Math.max(0, Math.floor(Math.min(...corners.map((c) => c.x))));
      const maxX = Math.min(imgW - 1, Math.ceil(Math.max(...corners.map((c) => c.x))));
      const minY = Math.max(0, Math.floor(Math.min(...corners.map((c) => c.y))));
      const maxY = Math.min(imgH - 1, Math.ceil(Math.max(...corners.map((c) => c.y))));

      const sampleBuf = Buffer.alloc(4);
      const restored = conv.buffer;
      for (let dy = minY; dy <= maxY; dy++) {
        for (let dx = minX; dx <= maxX; dx++) {
          const ap = applyAffine(toAligned, { x: dx + 0.5, y: dy + 0.5 });
          const maskW = sampleBilinearScalar(faceMask, FACE_RESTORE_SIZE, FACE_RESTORE_SIZE, ap.x - 0.5, ap.y - 0.5);
          const alpha = maskW * strength;
          if (alpha <= 0.002) continue;
          sampleBilinearRgba(restored, FACE_RESTORE_SIZE, FACE_RESTORE_SIZE, ap.x - 0.5, ap.y - 0.5, sampleBuf, 0);
          const dstOff = (dy * imgW + dx) * 4;
          const inv = 1 - alpha;
          imgRgba[dstOff] = Math.round(imgRgba[dstOff] * inv + sampleBuf[0] * alpha);
          imgRgba[dstOff + 1] = Math.round(imgRgba[dstOff + 1] * inv + sampleBuf[1] * alpha);
          imgRgba[dstOff + 2] = Math.round(imgRgba[dstOff + 2] * inv + sampleBuf[2] * alpha);
        }
      }
      facesRestored++;
    }
  } finally {
    try {
      await activeSession.release();
    } catch {
      // ignore
    }
  }

  if (facesRestored === 0) {
    sendLog('Face restore: no faces passed validation — original output preserved');
    port.postMessage({ type: 'done', facesDetected: faces.length, facesRestored: 0, provider: activeProvider });
    return;
  }

  const finalStats = computePixelStats(imgRgba, 'rgba');
  const finalIssue = validateOutputStats(finalStats, origStats);
  if (finalIssue) {
    throw new Error(`Face restore output invalid: ${finalIssue}`);
  }

  let pipeline: import('sharp').Sharp;
  if (hasAlpha && alphaPlane) {
    const rgbBuf = await sharp(imgRgba, { raw: { width: imgW, height: imgH, channels: 4 } })
      .removeAlpha()
      .raw()
      .toBuffer();
    pipeline = sharp(rgbBuf, { raw: { width: imgW, height: imgH, channels: 3 } }).joinChannel(alphaPlane, {
      raw: { width: imgW, height: imgH, channels: 1 },
    });
  } else {
    pipeline = sharp(imgRgba, { raw: { width: imgW, height: imgH, channels: 4 } }).removeAlpha();
  }

  const tmpOut = `${outputPath}.face-tmp`;
  try {
    if (format === 'jpg') {
      await pipeline.jpeg({ quality: jpgQuality, mozjpeg: false }).toFile(tmpOut);
    } else if (format === 'webp') {
      await pipeline.webp({ quality: 92 }).toFile(tmpOut);
    } else {
      await pipeline.png({ compressionLevel: 6 }).toFile(tmpOut);
    }
    const meta = await sharp(tmpOut).metadata();
    if (meta.width !== imgW || meta.height !== imgH) {
      throw new Error(`Face restore dimension mismatch: got ${meta.width}×${meta.height}, expected ${imgW}×${imgH}`);
    }
    fs.renameSync(tmpOut, outputPath);
  } catch (err) {
    fs.rmSync(tmpOut, { force: true });
    throw err;
  }

  const elapsedSec = ((Date.now() - startedAt) / 1000).toFixed(2);
  sendLog(
    `Face restore complete: ${facesRestored}/${faces.length} face${faces.length === 1 ? '' : 's'} via ${modelSpec.displayName} (${activeProvider === 'dml' ? 'DirectML' : 'CPU'}, ${Math.round(strength * 100)}% blend, ${elapsedSec}s)`,
  );
  port.postMessage({
    type: 'done',
    facesDetected: faces.length,
    facesRestored,
    provider: activeProvider,
  });
}

run().catch((err) => {
  port.postMessage({
    type: 'error',
    message: err instanceof Error ? err.message : String(err),
  });
});
