import * as path from 'path';
import { Worker } from 'worker_threads';
import type { FaceWorkerInput } from './face-worker';

export interface FaceRunResult {
  facesDetected: number;
  facesRestored: number;
  provider: string;
}

export interface FaceRunCallbacks {
  onWorker: (worker: Worker | null) => void;
  onLog: (line: string) => void;
  isCancelled: () => boolean;
}

export function runFaceRestoreInWorker(workerData: FaceWorkerInput, cb: FaceRunCallbacks): Promise<FaceRunResult> {
  return new Promise<FaceRunResult>((resolve, reject) => {
    const workerPath = path.join(__dirname, 'face-worker.js');
    const worker = new Worker(workerPath, { workerData });
    let settled = false;

    cb.onWorker(worker);

    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      cb.onWorker(null);
      fn();
    };

    worker.on('message', (msg: Record<string, unknown>) => {
      if (msg.type === 'log') {
        cb.onLog(String(msg.line || ''));
      } else if (msg.type === 'done') {
        finish(() =>
          resolve({
            facesDetected: Number(msg.facesDetected || 0),
            facesRestored: Number(msg.facesRestored || 0),
            provider: String(msg.provider || 'none'),
          }),
        );
      } else if (msg.type === 'error') {
        const message = String(msg.message || 'Face restore worker failed');
        finish(() => reject(cb.isCancelled() ? new Error('cancelled') : new Error(message)));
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
              : new Error(`Face restore worker exited unexpectedly with code ${code}`),
          ),
        );
      }
    });
  });
}
