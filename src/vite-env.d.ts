/// <reference types="vite/client" />
import type { QualityScorecard } from './lib/auto-mode';
import type { CropPreviewVariant, HistoryEntry, ImageStat, Job, JobStatus, Settings } from './lib/engine';
import type { EngineKind, ModelSpec } from './lib/models';

export interface OnnxDownloadProgress {
  modelId: string;
  stage: 'downloading' | 'verifying' | 'done' | 'error' | 'cancelled';
  percent: number;
  receivedBytes?: number;
  totalBytes?: number;
  resumedBytes?: number;
  filePath?: string;
  message?: string;
}

export interface OnnxModelStatus {
  id: string;
  displayName: string;
  fileName: string;
  filePath: string;
  downloaded: boolean;
  bytes: number;
  expectedBytes?: number;
  sha256?: string;
  sha256Verified: boolean;
  isCustom: boolean;
}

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
  engine?: EngineKind;
  provider?: string;
  qualityScore?: QualityScorecard;
  autoSummary?: string;
}

export interface CropPreviewRequest {
  inputPath: string;
  cropX: number;
  cropY: number;
  cropSize: number;
  variants: CropPreviewVariant[];
  settings: Settings;
}

export interface CropPreviewProgressEvent {
  stage: 'crop-ready' | 'variant' | 'done';
  cropDataUrl?: string;
  cropRect?: { left: number; top: number; width: number; height: number };
  variantId?: string;
  status?: 'running' | 'done' | 'error' | 'cancelled';
  dataUrl?: string;
  elapsedMs?: number;
  provider?: string;
  engine?: EngineKind;
  width?: number;
  height?: number;
  error?: string;
}

export interface DiskCategoryStat {
  bytes: number;
  fileCount: number;
}

export interface DiskUsageReport {
  engine: DiskCategoryStat;
  onnxModels: DiskCategoryStat;
  faceModels: DiskCategoryStat;
  pasted: DiskCategoryStat;
  thumbs: DiskCategoryStat;
  temp: DiskCategoryStat;
  totalBytes: number;
}

export interface WatchFolderStatus {
  active: boolean;
  paused: boolean;
  folder: string;
  bufferedCount: number;
}

export interface XscalarBridge {
  getSettings(): Promise<Settings>;
  setSettings(s: Settings): Promise<Settings>;
  detectEngine(): Promise<EngineDetectionResult>;
  downloadEngine(): Promise<{ exePath: string; settings: Settings }>;
  cancelEngineDownload(): Promise<boolean>;
  listNcnnModels?(exePath?: string): Promise<string[] | null>;
  listOnnxModels?(): Promise<OnnxModelStatus[]>;
  downloadOnnxModel?(modelId: string): Promise<{ filePath: string; models: OnnxModelStatus[] }>;
  cancelOnnxDownload?(): Promise<boolean>;
  deleteOnnxModel?(modelId: string): Promise<{ models: OnnxModelStatus[]; settings: Settings }>;
  pickCustomOnnx?(): Promise<{ srcPath: string; fileName: string } | null>;
  importCustomOnnx?(
    srcPath: string,
    scale: 2 | 3 | 4,
    displayName: string,
  ): Promise<{ spec: ModelSpec; settings: Settings; models: OnnxModelStatus[] }>;
  listFaceModels?(): Promise<OnnxModelStatus[]>;
  downloadFaceModel?(modelId: string): Promise<{ filePath: string; models: OnnxModelStatus[] }>;
  cancelFaceDownload?(): Promise<boolean>;
  deleteFaceModel?(modelId: string): Promise<{ models: OnnxModelStatus[] }>;
  getQueue(): Promise<Job[]>;
  setQueue(jobs: Job[]): Promise<boolean>;
  getHistory(): Promise<HistoryEntry[]>;
  addHistory(e: HistoryEntry): Promise<HistoryEntry[]>;
  removeHistory?(target: { id?: string; index?: number }): Promise<HistoryEntry[]>;
  clearHistory(): Promise<HistoryEntry[]>;
  pickExe(): Promise<string | null>;
  pickFiles(): Promise<string[]>;
  pickFolder(): Promise<string | null>;
  expand(paths: string[]): Promise<string[]>;
  stat(p: string): Promise<ImageStat>;
  fileExists(p: string): Promise<boolean>;
  mediaUrl?(p: string): Promise<string | null>;
  thumbUrl?(p: string): Promise<string | null>;
  dataUrl(p: string): Promise<string | null>;
  pasteImage(): Promise<string | null>;
  runQueue(jobs: Job[], settings: Settings): Promise<boolean>;
  resumeJob?(job: Job, settings: Settings): Promise<boolean>;
  pauseQueue?(): Promise<boolean>;
  resumeQueue?(): Promise<boolean>;
  cancelQueue(): Promise<boolean>;
  cancelJob(jobId: string): Promise<boolean>;
  runCropPreview?(req: CropPreviewRequest): Promise<boolean>;
  cancelCropPreview?(): Promise<boolean>;
  saveComparisonImage?(req: {
    defaultName: string;
    format: 'png' | 'jpg';
    dataUrl: string;
  }): Promise<{ savedPath: string | null }>;
  getDiskUsage?(): Promise<DiskUsageReport>;
  cleanupTempFiles?(): Promise<{
    freedBytes: number;
    removedEntries: number;
    skippedProtected?: number;
    usage: DiskUsageReport;
  }>;
  clearThumbCache?(): Promise<{
    removed: number;
    freedBytes: number;
    usage: DiskUsageReport;
  }>;
  openUserData?(): Promise<boolean>;
  watchStart?(folder: string, opts?: { outputDir?: string; ignoreExisting?: boolean }): Promise<WatchFolderStatus>;
  watchStop?(): Promise<WatchFolderStatus>;
  watchPause?(): Promise<WatchFolderStatus>;
  watchResume?(): Promise<WatchFolderStatus>;
  watchStatus?(): Promise<WatchFolderStatus>;
  openOutput(p: string): Promise<boolean>;
  copy(t: string): Promise<boolean>;
  pathForFile(f: File): string;
  onLog(cb: (line: string) => void): () => void;
  onJobStatus(cb: (s: JobStatusEvent) => void): () => void;
  onSettingsUpdated?(cb: (s: Settings) => void): () => void;
  onQueueDone(cb: () => void): () => void;
  onQueuePaused?(cb: (p: { paused: boolean }) => void): () => void;
  onEngineDownloadProgress(cb: (p: EngineDownloadProgress) => void): () => void;
  onOnnxDownloadProgress?(cb: (p: OnnxDownloadProgress) => void): () => void;
  onFaceDownloadProgress?(cb: (p: OnnxDownloadProgress) => void): () => void;
  onCropPreviewProgress?(cb: (p: CropPreviewProgressEvent) => void): () => void;
  onWatchStatus?(cb: (s: WatchFolderStatus) => void): () => void;
  onWatchFile?(cb: (filePath: string) => void): () => void;
}

declare global {
  interface Window {
    xscalar?: XscalarBridge;
  }
}
