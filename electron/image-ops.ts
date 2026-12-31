import * as fs from 'fs';
import * as path from 'path';
import { Worker } from 'worker_threads';
import { hasPreProcess } from '../src/lib/image-ops';
import type { PostPolishOptions, PreProcessOptions } from '../src/lib/image-ops';
import type { ImageOpsRes } from './image-ops-worker';
import { runPostPolishLocal, runPreProcessLocal } from './image-ops-worker';

type PendingCall = {
  resolve: (didWork: boolean) => void;
  reject: (err: Error) => void;
};

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, PendingCall>();

function resolveWorkerScript(): string | null {
  const candidate = path.join(__dirname, 'image-ops-worker.js');
  return fs.existsSync(candidate) ? candidate : null;
}

function getWorker(): Worker | null {
  if (worker) return worker;
  const script = resolveWorkerScript();
  if (!script) return null;
  try {
    const w = new Worker(script);
    w.unref();
    w.on('message', (msg: ImageOpsRes) => {
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      if (msg.ok) p.resolve(msg.didWork);
      else p.reject(new Error(msg.error));
    });
    w.on('error', (err) => {
      for (const [, p] of pending) p.reject(err instanceof Error ? err : new Error(String(err)));
      pending.clear();
      worker = null;
    });
    w.on('exit', () => {
      for (const [, p] of pending) p.reject(new Error('Image ops worker exited'));
      pending.clear();
      worker = null;
    });
    worker = w;
    return w;
  } catch {
    return null;
  }
}

/**
 * Runs optional CPU pre-processing (JPEG de-block, denoise, light deblur) off the main thread
 * in a dedicated worker_threads worker so Electron UI stays completely responsive.
 */
export async function applyPreProcessFile(
  inputPath: string,
  outputPngPath: string,
  opts: PreProcessOptions,
): Promise<boolean> {
  if (!hasPreProcess(opts)) return false;
  const w = getWorker();
  if (!w) return runPreProcessLocal(inputPath, outputPngPath, opts);
  const id = nextId++;
  return new Promise<boolean>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ id, op: 'pre', inputPath, outputPngPath, opts });
  });
}

/**
 * Applies optional resize + post-polish (color match back to input, sharpen, natural film grain)
 * off the main thread in a dedicated worker_threads worker.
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
  const w = getWorker();
  if (!w) {
    await runPostPolishLocal(params);
    return;
  }
  const id = nextId++;
  await new Promise<boolean>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ id, op: 'post', ...params });
  });
}

export function shutdownImageOpsWorker(): void {
  if (worker) {
    const w = worker;
    worker = null;
    void w.terminate();
  }
  for (const [, p] of pending) p.reject(new Error('Image ops worker terminated'));
  pending.clear();
}
