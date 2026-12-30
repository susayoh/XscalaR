import * as fs from 'fs';
import * as path from 'path';
import { isImagePath, shouldSkipWatchFile } from '../src/lib/engine';

export interface WatchFolderStatus {
  active: boolean;
  paused: boolean;
  folder: string;
  bufferedCount: number;
}

export interface WatchFolderCallbacks {
  onFile: (filePath: string) => void;
  onStatus: (status: WatchFolderStatus) => void;
  onLog?: (line: string) => void;
}

export interface WatchFolderOptions {
  pollIntervalMs?: number;
  stabilityIntervalMs?: number;
  requiredStableChecks?: number;
}

/**
 * Watches a single folder for newly dropped images with stability polling
 * (waits until file size stays >0 and unchanged across consecutive checks),
 * pause/resume buffering, and loop protection against XscalaR's own outputs.
 */
export class WatchFolderService {
  private watcher: fs.FSWatcher | null = null;
  private pollTimer: NodeJS.Timeout | null = null;
  private stabilityTimer: NodeJS.Timeout | null = null;
  private folder = '';
  private outputDir = '';
  private paused = false;
  private seen = new Set<string>();
  private knownOutputs = new Set<string>();
  private pending = new Map<string, { size: number; stableChecks: number }>();
  private buffered: string[] = [];
  private readonly cb: WatchFolderCallbacks;
  private readonly pollIntervalMs: number;
  private readonly stabilityIntervalMs: number;
  private readonly requiredStableChecks: number;

  constructor(cb: WatchFolderCallbacks, opts: WatchFolderOptions = {}) {
    this.cb = cb;
    this.pollIntervalMs = opts.pollIntervalMs ?? 2500;
    this.stabilityIntervalMs = opts.stabilityIntervalMs ?? 500;
    this.requiredStableChecks = Math.max(1, opts.requiredStableChecks ?? 2);
  }

  private key(p: string): string {
    return path.normalize(p).toLowerCase();
  }

  getStatus(): WatchFolderStatus {
    return {
      active: Boolean(this.watcher),
      paused: this.paused,
      folder: this.folder,
      bufferedCount: this.buffered.length,
    };
  }

  private emitStatus(): void {
    this.cb.onStatus(this.getStatus());
  }

  markKnownOutput(filePath: string): void {
    if (!filePath) return;
    this.knownOutputs.add(this.key(filePath));
  }

  setOutputDir(outputDir: string): void {
    this.outputDir = outputDir || '';
  }

  start(folderPath: string, opts?: { outputDir?: string; ignoreExisting?: boolean }): WatchFolderStatus {
    this.stopInternal(false);
    const trimmed = (folderPath || '').trim();
    if (!trimmed || !fs.existsSync(trimmed) || !fs.statSync(trimmed).isDirectory()) {
      throw new Error(`Watch folder does not exist: ${trimmed || '(empty)'}`);
    }

    this.folder = path.resolve(trimmed);
    this.outputDir = opts?.outputDir || '';
    this.paused = false;
    this.seen.clear();
    this.pending.clear();
    this.buffered = [];

    if (opts?.ignoreExisting !== false) {
      try {
        for (const entry of fs.readdirSync(this.folder, { withFileTypes: true })) {
          if (entry.isFile() && isImagePath(entry.name)) {
            this.seen.add(this.key(path.join(this.folder, entry.name)));
          }
        }
      } catch {
        // ignore read error on initial snapshot
      }
    }

    this.watcher = fs.watch(this.folder, { persistent: false }, (_event, fileName) => {
      if (!fileName) return;
      const full = path.join(this.folder, String(fileName));
      this.considerCandidate(full);
    });
    this.watcher.on('error', (err) => {
      this.cb.onLog?.(`Watch folder error: ${err.message}`);
    });

    // Fallback scan handles files missed by OS fs.watch (e.g. OneDrive / network drives)
    this.pollTimer = setInterval(() => this.scanFolder(), this.pollIntervalMs);
    this.stabilityTimer = setInterval(() => this.checkPendingStability(), this.stabilityIntervalMs);

    this.cb.onLog?.(`Watching folder: ${this.folder} (existing files skipped: ${this.seen.size})`);
    this.emitStatus();
    return this.getStatus();
  }

  private stopInternal(emit: boolean): WatchFolderStatus {
    if (this.watcher) {
      this.watcher.close();
      this.watcher = null;
    }
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.stabilityTimer) {
      clearInterval(this.stabilityTimer);
      this.stabilityTimer = null;
    }
    this.pending.clear();
    this.buffered = [];
    this.paused = false;
    if (emit) this.emitStatus();
    return this.getStatus();
  }

  stop(): WatchFolderStatus {
    return this.stopInternal(true);
  }

  pause(): WatchFolderStatus {
    if (!this.watcher) return this.getStatus();
    this.paused = true;
    this.cb.onLog?.('Watch folder paused (new images will buffer until resumed).');
    this.emitStatus();
    return this.getStatus();
  }

  resume(): WatchFolderStatus {
    if (!this.watcher) return this.getStatus();
    this.paused = false;
    const queued = this.buffered.slice();
    this.buffered = [];
    this.cb.onLog?.(
      queued.length > 0
        ? `Watch folder resumed — releasing ${queued.length} buffered image(s).`
        : 'Watch folder resumed.',
    );
    this.emitStatus();
    for (const filePath of queued) {
      this.cb.onFile(filePath);
    }
    return this.getStatus();
  }

  private scanFolder(): void {
    if (!this.watcher || !this.folder) return;
    try {
      for (const entry of fs.readdirSync(this.folder, { withFileTypes: true })) {
        if (!entry.isFile()) continue;
        this.considerCandidate(path.join(this.folder, entry.name));
      }
    } catch {
      // ignore transient folder errors
    }
  }

  private considerCandidate(fullPath: string): void {
    const k = this.key(fullPath);
    if (this.seen.has(k) || this.pending.has(k)) return;
    if (
      shouldSkipWatchFile({
        filePath: fullPath,
        watchDir: this.folder,
        outputDir: this.outputDir,
        knownOutputs: this.knownOutputs,
      })
    ) {
      return;
    }
    if (!fs.existsSync(fullPath)) return;
    this.pending.set(k, { size: -1, stableChecks: 0 });
  }

  private checkPendingStability(): void {
    if (this.pending.size === 0) return;
    // Read directory listing once per tick instead of once per pending file
    const dirMap = new Map<string, string>();
    try {
      for (const name of fs.readdirSync(this.folder)) {
        const full = path.join(this.folder, name);
        dirMap.set(this.key(full), full);
      }
    } catch {
      this.pending.clear();
      return;
    }

    const nowEntries = [...this.pending.entries()];
    for (const [k, state] of nowEntries) {
      const resolved = dirMap.get(k);
      if (!resolved) {
        this.pending.delete(k);
        continue;
      }
      let size = 0;
      try {
        const st = fs.statSync(resolved);
        if (!st.isFile()) {
          this.pending.delete(k);
          continue;
        }
        size = st.size;
      } catch {
        continue;
      }
      if (size <= 0) continue;
      if (size === state.size) {
        state.stableChecks += 1;
        if (state.stableChecks >= this.requiredStableChecks) {
          this.pending.delete(k);
          this.seen.add(k);
          if (this.paused) {
            this.buffered.push(resolved);
            this.emitStatus();
          } else {
            this.cb.onFile(resolved);
          }
        }
      } else {
        state.size = size;
        state.stableChecks = 0;
      }
    }
  }
}
