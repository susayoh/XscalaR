import * as path from 'path';
import { Worker } from 'worker_threads';
import type { PixelStats } from '../src/lib/engine';
import type { OnnxProvider } from '../src/lib/models';
import { TileFailureError } from './tiler';
import type { OnnxWorkerInput } from './onnx-worker';

export interface OnnxRunResult {
  provider: OnnxProvider;
  usedTileSize: number;
  retries: number;
  outputWidth: number;
  outputHeight: number;
  bytes: number;
  stats: PixelStats;
}

export interface OnnxRunCallbacks {
  onWorker: (worker: Worker | null) => void;
  onLog: (line: string) => void;
  onProgress: (pct: number) => void;
  onPaused?: (paused: boolean) => void;
  isCancelled: () => boolean;
}

export function runOnnxInWorker(
  workerData: OnnxWorkerInput,
  cb: OnnxRunCallbacks,
): Promise<OnnxRunResult> {
  return new Promise<OnnxRunResult>((resolve, reject) => {
    const workerPath = path.join(__dirname, 'onnx-worker.js');
    const worker = new Worker(workerPath, { workerData });
    let settled = false;

    cb.onWorker(worker);

    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      cb.onWorker(null);
      worker.unref();
      fn();
    };

    worker.on('message', (msg: Record<string, unknown>) => {
      if (msg.type === 'log') {
        cb.onLog(String(msg.line || ''));
      } else if (msg.type === 'progress') {
        cb.onProgress(Number(msg.pct || 0));
      } else if (msg.type === 'paused') {
        cb.onPaused?.(Boolean(msg.paused));
      } else if (msg.type === 'done') {
        finish(() =>
          resolve({
            provider: (msg.provider as OnnxProvider) || 'cpu',
            usedTileSize: Number(msg.usedTileSize || workerData.tileSize),
            retries: Number(msg.retries || 0),
            outputWidth: Number(msg.outputWidth || 0),
            outputHeight: Number(msg.outputHeight || 0),
            bytes: Number(msg.bytes || 0),
            stats: msg.stats as PixelStats,
          }),
        );
      } else if (msg.type === 'error') {
        const message = String(msg.message || 'ONNX worker failed');
        const resumeDir = typeof msg.resumeDir === 'string' ? msg.resumeDir : undefined;
        const failedTileIndex = typeof msg.failedTileIndex === 'number' ? msg.failedTileIndex : 0;
        finish(() => {
          if (cb.isCancelled()) {
            reject(new Error('cancelled'));
          } else if (resumeDir) {
            reject(new TileFailureError(message, resumeDir, failedTileIndex));
          } else {
            reject(new Error(message));
          }
        });
      }
    });

    worker.on('error', (err) => {
      finish(() => reject(cb.isCancelled() ? new Error('cancelled') : err));
    });

    worker.on('exit', (code) => {
      if (!settled) {
        finish(() =>
          reject(
            cb.isCancelled()
              ? new Error('cancelled')
              : new Error(`ONNX worker exited unexpectedly with code ${code}`),
          ),
        );
      }
    });
  });
}
