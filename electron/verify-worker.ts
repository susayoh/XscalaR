import * as fs from 'fs';
import * as path from 'path';
import { parentPort } from 'worker_threads';
import { computePixelStats, validateOutputStats } from '../src/lib/engine';
import type { PixelStats } from '../src/lib/engine';

// eslint-disable-next-line @typescript-eslint/no-var-requires
const sharp = require('sharp');
// Avoid libvips keeping file handles open on Windows temp/output files
sharp.cache(false);

type VerifyReq =
  | { id: number; op: 'stats'; filePath: string }
  | {
      id: number;
      op: 'validate';
      filePath: string;
      inputStats?: PixelStats | null;
      expectedSize?: { width: number; height: number };
    };

type VerifyRes =
  | { id: number; ok: true; stats: PixelStats | null; width?: number; height?: number }
  | { id: number; ok: false; error: string };

async function sampleStats(filePath: string): Promise<{ width: number; height: number; stats: PixelStats }> {
  const meta = await sharp(filePath, { limitInputPixels: false }).metadata();
  const width = meta.width || 0;
  const height = meta.height || 0;
  if (width <= 0 || height <= 0) {
    throw new Error(`Failed to decode output image: ${path.basename(filePath)}`);
  }
  const { data } = await sharp(filePath, { limitInputPixels: false })
    .resize(128, 128, { fit: 'fill', kernel: 'nearest' })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const stats = computePixelStats(data, 'rgba');
  return { width, height, stats };
}

async function handle(req: VerifyReq): Promise<VerifyRes> {
  try {
    if (req.op === 'stats') {
      if (!fs.existsSync(req.filePath)) {
        return { id: req.id, ok: true, stats: null };
      }
      const { width, height, stats } = await sampleStats(req.filePath);
      return { id: req.id, ok: true, stats, width, height };
    }

    if (!fs.existsSync(req.filePath)) {
      throw new Error(`Missing output file: ${path.basename(req.filePath)}`);
    }
    const st = fs.statSync(req.filePath);
    if (st.size <= 0) {
      throw new Error(`Output file is 0 bytes: ${path.basename(req.filePath)}`);
    }
    const { width, height, stats } = await sampleStats(req.filePath);
    if (req.expectedSize && (width !== req.expectedSize.width || height !== req.expectedSize.height)) {
      throw new Error(
        `Dimension mismatch for ${path.basename(req.filePath)}: got ${width}×${height}, expected ${req.expectedSize.width}×${req.expectedSize.height}`,
      );
    }
    const issue = validateOutputStats(stats, req.inputStats);
    if (issue) {
      throw new Error(issue);
    }
    return { id: req.id, ok: true, stats, width, height };
  } catch (err) {
    return {
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

if (parentPort) {
  const port = parentPort;
  port.on('message', (msg: VerifyReq) => {
    void handle(msg).then((res) => port.postMessage(res));
  });
}
