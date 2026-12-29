/// <reference types="vite/client" />
import type { HistoryEntry, ImageStat, Job, JobStatus, Settings } from './lib/engine';

export interface EngineDownloadProgress {
  stage: 'downloading' | 'extracting' | 'done' | 'error' | 'cancelled';
  percent: number;
  receivedBytes?: number;
  totalBytes?: number;
  exePath?: string;
  message?: string;
}

export interface EngineDetectionResult {
  found: string | null;
  candidates: string[];
}

export interface JobStatusEvent {
  id: string;
  status: JobStatus;
  error?: string;
  progress?: number;
  etaSeconds?: number;
  elapsedMs?: number;
  outputStat?: ImageStat;
  resumeDir?: string;
  failedTileIndex?: number;
  flaggedTiles?: number[];
  rerunTiles?: number[];
  usedTileSize?: number;
}

export interface XscalarBridge {
  getSettings(): Promise<Settings>;
  setSettings(s: Settings): Promise<Settings>;
  detectEngine(): Promise<EngineDetectionResult>;
  downloadEngine(): Promise<{ exePath: string; settings: Settings }>;
  cancelEngineDownload(): Promise<boolean>;
  getQueue(): Promise<Job[]>;
  setQueue(jobs: Job[]): Promise<boolean>;
  getHistory(): Promise<HistoryEntry[]>;
  addHistory(e: HistoryEntry): Promise<HistoryEntry[]>;
  clearHistory(): Promise<HistoryEntry[]>;
  pickExe(): Promise<string | null>;
  pickFiles(): Promise<string[]>;
  pickFolder(): Promise<string | null>;
  expand(paths: string[]): Promise<string[]>;
  stat(p: string): Promise<ImageStat>;
  fileExists(p: string): Promise<boolean>;
  mediaUrl?(p: string): Promise<string | null>;
  dataUrl(p: string): Promise<string | null>;
  pasteImage(): Promise<string | null>;
  runQueue(jobs: Job[], settings: Settings): Promise<boolean>;
  resumeJob?(job: Job, settings: Settings): Promise<boolean>;
  cancelQueue(): Promise<boolean>;
  cancelJob(jobId: string): Promise<boolean>;
  openOutput(p: string): Promise<boolean>;
  copy(t: string): Promise<boolean>;
  pathForFile(f: File): string;
  onLog(cb: (line: string) => void): () => void;
  onJobStatus(cb: (s: JobStatusEvent) => void): () => void;
  onSettingsUpdated?(cb: (s: Settings) => void): () => void;
  onQueueDone(cb: () => void): () => void;
  onEngineDownloadProgress(cb: (p: EngineDownloadProgress) => void): () => void;
}

declare global {
  interface Window {
    xscalar?: XscalarBridge;
  }
}
