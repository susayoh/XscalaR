export const MODELS = ['realesrgan-x4plus', 'realesrnet-x4plus', 'realesrgan-x4plus-anime'] as const;
export type Model = (typeof MODELS)[number];
export type Format = 'png' | 'jpg' | 'webp';
export interface Settings { exePath: string; model: Model; scale: 2 | 3 | 4; format: Format; outputDir: string; tileSize: number; }
export const DEFAULT_SETTINGS: Settings = { exePath: '', model: 'realesrgan-x4plus', scale: 4, format: 'png', outputDir: '', tileSize: 0 };
export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled';
export interface Job { id: string; input: string; output: string; status: JobStatus; error?: string; }
export function outputPath(input: string, outputDir: string, format: Format, scale: number): string {
  const sep = input.includes('\\') ? '\\' : '/';
  const name = input.split(/[\\/]/).pop() || 'image';
  const base = name.replace(/\.[^.]+$/, '');
  const dir = outputDir || input.slice(0, Math.max(0, input.length - name.length - 1));
  const joiner = dir.endsWith('\\') || dir.endsWith('/') ? '' : sep;
  return `${dir}${joiner}${base}_x${scale}.${format}`;
}
export function buildArgs(job: Pick<Job, 'input' | 'output'>, s: Settings): string[] {
  const args = ['-i', job.input, '-o', job.output, '-n', s.model, '-s', String(s.scale), '-f', s.format];
  if (s.tileSize > 0) args.push('-t', String(s.tileSize));
  return args;
}
export function isImagePath(p: string): boolean { return /\.(png|jpe?g|webp|bmp)$/i.test(p); }
export function nextQueued(jobs: Job[]): Job | undefined { return jobs.find((j) => j.status === 'queued'); }
export function formatBytes(n?: number): string {
  if (n == null) return '—';
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}
