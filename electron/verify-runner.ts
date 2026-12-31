import * as fs from 'fs';
import * as path from 'path';
import { Worker } from 'worker_threads';
import type { PixelStats } from '../src/lib/engine';

type PendingCall = {
  resolve: (value: { width?: number; height?: number; stats: PixelStats | null }) => void;
  reject: (reason: Error) => void;
};

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, PendingCall>();

function resolveWorkerScript(): string | null {
  const candidate = path.join(__dirname, 'verify-worker.js');
  return fs.existsSync(candidate) ? candidate : null;
}

function getWorker(): Worker | null {
  if (worker) return worker;
  const script = resolveWorkerScript();
  if (!script) return null;
  try {
    const w = new Worker(script);
    w.unref();
    w.on('message', (msg: { id: number; ok: boolean; stats?: PixelStats | null; width?: number; height?: number; error?: string }) => {
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      if (msg.ok) {
        p.resolve({ stats: msg.stats ?? null, width: msg.width, height: msg.height });
      } else {
        p.reject(new Error(msg.error || 'Image verification failed'));
      }
    });
    w.on('error', (err) => {
      for (const [, p] of pending) p.reject(err instanceof Error ? err : new Error(String(err)));
      pending.clear();
      worker = null;
    });
    w.on('exit', () => {
      for (const [, p] of pending) p.reject(new Error('Verification worker exited'));
      pending.clear();
      worker = null;
    });
    worker = w;
    return w;
  } catch {
    return null;
  }
}

export async function getImagePixelStatsAsync(
  filePath: string,
  fallbackSync: (p: string) => PixelStats | null,
): Promise<PixelStats | null> {
  const w = getWorker();
  if (!w) return fallbackSync(filePath);
  const id = nextId++;
  return new Promise((resolve) => {
    pending.set(id, {
      resolve: (res) => resolve(res.stats),
      reject: () => resolve(fallbackSync(filePath)),
    });
    w.postMessage({ id, op: 'stats', filePath });
  });
}

export async function validateImageFileAsync(
  filePath: string,
  inputStats: PixelStats | null | undefined,
  expectedSize: { width: number; height: number } | undefined,
  fallbackSync: (
    p: string,
    inStats?: PixelStats | null,
    exp?: { width: number; height: number },
  ) => { width: number; height: number; stats: PixelStats },
): Promise<{ width: number; height: number; stats: PixelStats }> {
  const w = getWorker();
  if (!w) return fallbackSync(filePath, inputStats, expectedSize);
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, {
      resolve: (res) => {
        if (!res.stats || !res.width || !res.height) {
          reject(new Error(`Failed to decode output image: ${path.basename(filePath)}`));
        } else {
          resolve({ width: res.width, height: res.height, stats: res.stats });
        }
      },
      reject: (err) => reject(err),
    });
    w.postMessage({ id, op: 'validate', filePath, inputStats, expectedSize });
  });
}

export function shutdownVerifyWorker(): void {
  if (worker) {
    const w = worker;
    worker = null;
    void w.terminate();
  }
  for (const [, p] of pending) p.reject(new Error('Verification worker terminated'));
  pending.clear();
}
