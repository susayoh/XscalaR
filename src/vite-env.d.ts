/// <reference types="vite/client" />
interface XscalarBridge {
  getSettings(): Promise<import('./lib/engine').Settings>;
  setSettings(s: unknown): Promise<unknown>;
  getHistory(): Promise<unknown[]>;
  addHistory(e: unknown): Promise<unknown[]>;
  pickExe(): Promise<string | null>;
  pickFiles(): Promise<string[]>;
  pickFolder(): Promise<string | null>;
  expand(paths: string[]): Promise<string[]>;
  stat(p: string): Promise<{ path: string; bytes?: number; width?: number; height?: number }>;
  dataUrl(p: string): Promise<string | null>;
  pasteImage(): Promise<string | null>;
  runQueue(jobs: unknown, settings: unknown): Promise<boolean>;
  cancelQueue(): Promise<boolean>;
  openOutput(p: string): Promise<boolean>;
  copy(t: string): Promise<boolean>;
  pathForFile(f: File): string;
  onLog(cb: (line: string) => void): void;
  onJobStatus(cb: (s: { id: string; status: string; error?: string; outputStat?: { bytes?: number; width?: number; height?: number } }) => void): void;
  onQueueDone(cb: () => void): void;
}
interface Window { xscalar?: XscalarBridge; }
