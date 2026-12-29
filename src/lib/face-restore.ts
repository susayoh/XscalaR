import type { ModelSpec } from './models';

export type FaceRestoreModelId = 'gfpgan-1.4' | 'codeformer';

export interface Point2D {
  x: number;
  y: number;
}

export interface DetectedFace {
  bbox: { x: number; y: number; width: number; height: number };
  score: number;
  /** [rightEye(viewerLeft), leftEye(viewerRight), nose, rightMouth(viewerLeft), leftMouth(viewerRight)] */
  landmarks: [Point2D, Point2D, Point2D, Point2D, Point2D];
}

/** Affine 2x3 matrix: x' = a*x + b*y + tx, y' = c*x + d*y + ty */
export interface Affine2x3 {
  a: number;
  b: number;
  tx: number;
  c: number;
  d: number;
  ty: number;
}

export const FACE_RESTORE_SIZE = 512;
export const YUNET_INPUT_SIZE = 640;

/** Canonical FFHQ 5-point landmarks in 512x512 aligned face space. */
export const FFHQ_512_LANDMARKS: readonly [Point2D, Point2D, Point2D, Point2D, Point2D] = [
  { x: 192.98138, y: 239.94708 }, // viewer's left eye
  { x: 318.90277, y: 240.1936 },  // viewer's right eye
  { x: 256.63416, y: 314.01935 }, // nose tip
  { x: 201.26117, y: 371.41043 }, // viewer's left mouth corner
  { x: 313.08905, y: 371.15118 }, // viewer's right mouth corner
];

export const FACE_DETECTOR_SPEC: ModelSpec = {
  id: 'yunet-2023mar',
  displayName: 'YuNet Face Detector (5-landmark)',
  engine: 'onnx',
  scale: 4,
  architecture: 'YuNet',
  license: 'MIT',
  description: 'Tiny 5-point facial landmark detector for aligning eyes/faces',
  precision: 'fp32',
  fileName: 'face_detection_yunet_2023mar.onnx',
  downloadUrl: 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
  sourceLabel: 'opencv/opencv_zoo (GitHub)',
  expectedBytes: 232589,
  sha256: '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
};

export const FACE_RESTORE_MODELS: readonly ModelSpec[] = [
  {
    id: 'gfpgan-1.4',
    displayName: 'GFPGAN v1.4',
    engine: 'onnx',
    scale: 4,
    architecture: 'GFPGAN',
    license: 'Apache-2.0',
    description: 'Clean natural eyes, skin & portrait restoration (default)',
    precision: 'fp32',
    inputName: 'input',
    outputName: 'output',
    fileName: 'gfpgan_1.4.onnx',
    downloadUrl: 'https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx',
    sourceLabel: 'facefusion/models-3.0.0 (HF)',
    expectedBytes: 340299087,
    sha256: 'accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385',
  },
  {
    id: 'codeformer',
    displayName: 'CodeFormer',
    engine: 'onnx',
    scale: 4,
    architecture: 'VQGAN+Transformer',
    license: 'S-Lab-1.0',
    nonCommercial: true,
    description: 'Fidelity-adjustable face/eye restoration (Non-commercial)',
    precision: 'fp32',
    inputName: 'input',
    outputName: 'output',
    fileName: 'codeformer.onnx',
    downloadUrl: 'https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx',
    sourceLabel: 'facefusion/models-3.0.0 (HF)',
    expectedBytes: 376951650,
    sha256: '21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f',
  },
] as const;

export const ALL_FACE_MODELS: readonly ModelSpec[] = [FACE_DETECTOR_SPEC, ...FACE_RESTORE_MODELS];

export function resolveFaceModel(id: string): ModelSpec | undefined {
  return ALL_FACE_MODELS.find((m) => m.id === id);
}

export function clampFaceStrength(v: number): number {
  if (!Number.isFinite(v)) return 0.65;
  return Math.max(0, Math.min(1, v));
}

export function clampCodeformerFidelity(v: number): number {
  if (!Number.isFinite(v)) return 0.7;
  return Math.max(0, Math.min(1, v));
}

/**
 * Closed-form 2D similarity transform (scale + rotation + translation) mapping src -> dst.
 * Minimizes sum || M*src[i] - dst[i] ||^2 in least squares.
 */
export function estimateSimilarityTransform(src: readonly Point2D[], dst: readonly Point2D[]): Affine2x3 {
  const n = Math.min(src.length, dst.length);
  let sx = 0;
  let sy = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    sx += src[i].x;
    sy += src[i].y;
    dx += dst[i].x;
    dy += dst[i].y;
  }
  sx /= n;
  sy /= n;
  dx /= n;
  dy /= n;

  let varSrc = 0;
  let sumDot = 0;
  let sumCross = 0;
  for (let i = 0; i < n; i++) {
    const ux = src[i].x - sx;
    const uy = src[i].y - sy;
    const vx = dst[i].x - dx;
    const vy = dst[i].y - dy;
    varSrc += ux * ux + uy * uy;
    sumDot += ux * vx + uy * vy;
    sumCross += ux * vy - uy * vx;
  }
  if (varSrc < 1e-9) {
    return { a: 1, b: 0, tx: dx - sx, c: 0, d: 1, ty: dy - sy };
  }
  const a = sumDot / varSrc;
  const c = sumCross / varSrc;
  // Similarity matrix: [[a, -c], [c, a]]
  const tx = dx - (a * sx - c * sy);
  const ty = dy - (c * sx + a * sy);
  return { a, b: -c, tx, c, d: a, ty };
}

export function invertAffine(m: Affine2x3): Affine2x3 {
  const det = m.a * m.d - m.b * m.c;
  if (Math.abs(det) < 1e-12) {
    return { a: 1, b: 0, tx: 0, c: 0, d: 1, ty: 0 };
  }
  const inv = 1 / det;
  const a = m.d * inv;
  const b = -m.b * inv;
  const c = -m.c * inv;
  const d = m.a * inv;
  return {
    a,
    b,
    tx: -(a * m.tx + b * m.ty),
    c,
    d,
    ty: -(c * m.tx + d * m.ty),
  };
}

export function applyAffine(m: Affine2x3, p: Point2D): Point2D {
  return {
    x: m.a * p.x + m.b * p.y + m.tx,
    y: m.c * p.x + m.d * p.y + m.ty,
  };
}

/** Converts HWC RGBA [0..255] to NCHW Float32 RGB [-1..1]. */
export function rgbaToSignedNchw(rgba: Uint8Array | Buffer, width: number, height: number): Float32Array {
  const area = width * height;
  const out = new Float32Array(3 * area);
  const gOff = area;
  const bOff = area * 2;
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    out[i] = rgba[p] / 127.5 - 1;
    out[gOff + i] = rgba[p + 1] / 127.5 - 1;
    out[bOff + i] = rgba[p + 2] / 127.5 - 1;
  }
  return out;
}

/** Converts NCHW Float32 RGB [-1..1] back to HWC RGBA [0..255], flagging NaN/Infinity. */
export function signedNchwToRgba(
  chw: Float32Array,
  width: number,
  height: number,
): { buffer: Buffer; hasNonFinite: boolean; nonFiniteCount: number } {
  const area = width * height;
  const gOff = area;
  const bOff = area * 2;
  const buffer = Buffer.alloc(area * 4);
  let nonFiniteCount = 0;
  for (let i = 0; i < area; i++) {
    const r = chw[i];
    const g = chw[gOff + i];
    const b = chw[bOff + i];
    const p = i * 4;
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      nonFiniteCount++;
      buffer[p] = 0;
      buffer[p + 1] = 0;
      buffer[p + 2] = 0;
      buffer[p + 3] = 255;
      continue;
    }
    const rv = (r + 1) * 127.5;
    const gv = (g + 1) * 127.5;
    const bv = (b + 1) * 127.5;
    buffer[p] = rv <= 0 ? 0 : rv >= 255 ? 255 : Math.round(rv);
    buffer[p + 1] = gv <= 0 ? 0 : gv >= 255 ? 255 : Math.round(gv);
    buffer[p + 2] = bv <= 0 ? 0 : bv >= 255 ? 255 : Math.round(bv);
    buffer[p + 3] = 255;
  }
  return { buffer, hasNonFinite: nonFiniteCount > 0, nonFiniteCount };
}

/** Converts letterboxed RGB/RGBA [0..255] to NCHW Float32 BGR [0..255] for OpenCV YuNet. */
export function rgbaToYunetBgrNchw(rgba: Uint8Array | Buffer, width: number, height: number): Float32Array {
  const area = width * height;
  const out = new Float32Array(3 * area);
  const gOff = area;
  const rOff = area * 2;
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    out[i] = rgba[p + 2];     // B
    out[gOff + i] = rgba[p + 1]; // G
    out[rOff + i] = rgba[p];     // R
  }
  return out;
}

/** Decodes YuNet 2023mar outputs (strides 8, 16, 32) into letterbox-space face detections. */
export function decodeYuNetOutputs(
  outputs: Record<string, { data: ArrayLike<number>; dims: readonly number[] }>,
  inputSize = YUNET_INPUT_SIZE,
  scoreThreshold = 0.65,
  nmsThreshold = 0.35,
): DetectedFace[] {
  const strides = [8, 16, 32];
  const candidates: DetectedFace[] = [];

  for (const stride of strides) {
    const clsOut = outputs[`cls_${stride}`];
    const objOut = outputs[`obj_${stride}`];
    const bboxOut = outputs[`bbox_${stride}`];
    const kpsOut = outputs[`kps_${stride}`];
    if (!clsOut || !objOut || !bboxOut || !kpsOut) continue;

    const cols = Math.floor(inputSize / stride);
    const rows = Math.floor(inputSize / stride);
    const clsData = clsOut.data;
    const objData = objOut.data;
    const bboxData = bboxOut.data;
    const kpsData = kpsOut.data;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const clsScore = Math.max(0, Math.min(1, Number(clsData[idx])));
        const objScore = Math.max(0, Math.min(1, Number(objData[idx])));
        const score = Math.sqrt(clsScore * objScore);
        if (!Number.isFinite(score) || score < scoreThreshold) continue;

        const bOff = idx * 4;
        const cx = (c + Number(bboxData[bOff])) * stride;
        const cy = (r + Number(bboxData[bOff + 1])) * stride;
        const w = Math.exp(Number(bboxData[bOff + 2])) * stride;
        const h = Math.exp(Number(bboxData[bOff + 3])) * stride;
        if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 2 || h <= 2) continue;

        const kOff = idx * 10;
        const lm = (k: number): Point2D => ({
          x: (c + Number(kpsData[kOff + k * 2])) * stride,
          y: (r + Number(kpsData[kOff + k * 2 + 1])) * stride,
        });

        candidates.push({
          bbox: { x: cx - w / 2, y: cy - h / 2, width: w, height: h },
          score,
          landmarks: [lm(0), lm(1), lm(2), lm(3), lm(4)],
        });
      }
    }
  }

  return nmsFaces(candidates, nmsThreshold);
}

function iou(a: DetectedFace['bbox'], b: DetectedFace['bbox']): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

export function nmsFaces(faces: DetectedFace[], iouThreshold = 0.35): DetectedFace[] {
  const sorted = faces.slice().sort((a, b) => b.score - a.score);
  const kept: DetectedFace[] = [];
  for (const cand of sorted) {
    if (kept.every((k) => iou(k.bbox, cand.bbox) < iouThreshold)) {
      kept.push(cand);
    }
  }
  return kept;
}

/**
 * Generates a soft feathered blend mask [0..1] for a 512x512 aligned face crop.
 * Zero near borders to eliminate square paste seams; 1.0 over eyes, nose, and mouth.
 */
export function buildFeatheredFaceMask(size = FACE_RESTORE_SIZE): Float32Array {
  const mask = new Float32Array(size * size);
  const half = size / 2;
  const rxInner = size * 0.30;
  const ryInner = size * 0.34;
  const rxOuter = size * 0.44;
  const ryOuter = size * 0.47;
  const cy = size * 0.50;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = x + 0.5 - half;
      const dy = y + 0.5 - cy;
      const dOuter = Math.sqrt((dx / rxOuter) ** 2 + (dy / ryOuter) ** 2);
      if (dOuter >= 1) {
        mask[y * size + x] = 0;
        continue;
      }
      const dInner = Math.sqrt((dx / rxInner) ** 2 + (dy / ryInner) ** 2);
      if (dInner <= 1) {
        mask[y * size + x] = 1;
        continue;
      }
      // Smooth cosine ramp: 1.0 on inner ellipse (dInner=1), 0.0 on outer ellipse (dOuter=1)
      const t = Math.max(0, Math.min(1, (dInner - 1) / Math.max(1e-6, dInner - dOuter)));
      mask[y * size + x] = 0.5 * (1 + Math.cos(Math.PI * t));
    }
  }
  return mask;
}
