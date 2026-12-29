export const MODELS = ['realesrgan-x4plus', 'realesrnet-x4plus', 'realesrgan-x4plus-anime'] as const;
export type Model = (typeof MODELS)[number];
export type Format = 'png' | 'jpg' | 'webp';
export type Density = 'comfortable' | 'compact';

export const DEFAULT_NAME_TEMPLATE = '{name}_x{scale}_{model}';
export const NAME_TEMPLATE_PRESETS = [
  '{name}_x{scale}_{model}',
  '{name}_x{scale}',
  '{name}_{model}_x{scale}',
  '{name}',
] as const;

export interface Settings {
  exePath: string;
  model: Model;
  scale: 2 | 3 | 4;
  format: Format;
  outputDir: string;
  tileSize: number;
  nameTemplate: string;
  skipExisting: boolean;
  density: Density;
  postDownscale: boolean;
  jpgQuality: number;
}

export const DEFAULT_SETTINGS: Settings = {
  exePath: '',
  model: 'realesrgan-x4plus',
  scale: 4,
  format: 'png',
  outputDir: '',
  tileSize: 0,
  nameTemplate: DEFAULT_NAME_TEMPLATE,
  skipExisting: false,
  density: 'comfortable',
  postDownscale: false,
  jpgQuality: 92,
};

export function clampJpgQuality(q: number): number {
  if (!Number.isFinite(q)) return DEFAULT_SETTINGS.jpgQuality;
  return Math.max(1, Math.min(100, Math.round(q)));
}

export function effectiveScale(s: Pick<Settings, 'scale' | 'postDownscale'>): 2 | 3 | 4 {
  return s.postDownscale ? 2 : s.scale;
}

export function needsPostProcess(s: Pick<Settings, 'postDownscale' | 'format'>): boolean {
  return Boolean(s.postDownscale) || s.format === 'jpg';
}

export function downscaleHalfSize(width: number, height: number): { width: number; height: number } {
  return {
    width: Math.max(1, Math.round(width / 2)),
    height: Math.max(1, Math.round(height / 2)),
  };
}

export type JobStatus = 'queued' | 'running' | 'done' | 'skipped' | 'error' | 'cancelled';

export interface ImageStat {
  path?: string;
  bytes?: number;
  width?: number;
  height?: number;
}

export interface Job {
  id: string;
  input: string;
  output: string;
  status: JobStatus;
  error?: string;
  progress?: number;
  etaSeconds?: number;
  elapsedMs?: number;
  inStat?: ImageStat;
  outStat?: ImageStat;
}

export interface HistoryItemSnapshot {
  input: string;
  output: string;
  status: JobStatus;
  inStat?: ImageStat;
  outStat?: ImageStat;
}

export interface HistoryEntry {
  id?: string;
  at: string;
  count: number;
  completed?: number;
  failed?: number;
  skipped?: number;
  model: Model;
  scale: 2 | 3 | 4;
  format?: Format;
  nameTemplate?: string;
  items?: HistoryItemSnapshot[];
}

export function sanitizeFilename(name: string): string {
  return name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/^\.+|\.+$/g, '').trim() || 'image';
}

export function formatOutputName(
  baseName: string,
  template: string,
  options: { model: string; scale: number; format: Format },
): string {
  const rawTemplate = (template || '').trim() || DEFAULT_NAME_TEMPLATE;
  const hasExplicitExt = /\{(format|ext)\}/i.test(rawTemplate);
  const replaced = rawTemplate
    .replace(/\{name\}/gi, baseName)
    .replace(/\{scale\}/gi, String(options.scale))
    .replace(/\{model\}/gi, options.model)
    .replace(/\{format\}/gi, options.format)
    .replace(/\{ext\}/gi, options.format);
  const clean = sanitizeFilename(replaced);
  if (hasExplicitExt) return clean;
  const suffix = `.${options.format}`;
  return clean.toLowerCase().endsWith(suffix.toLowerCase()) ? clean : `${clean}${suffix}`;
}

export function outputPath(
  input: string,
  outputDir: string,
  format: Format,
  scale: number,
  options?: { model?: string; nameTemplate?: string },
): string {
  const sep = input.includes('\\') || (outputDir && outputDir.includes('\\')) ? '\\' : '/';
  const name = input.split(/[\\/]/).pop() || 'image';
  const base = name.replace(/\.[^.]+$/, '');
  const dir = outputDir || input.slice(0, Math.max(0, input.length - name.length - 1));
  const joiner = !dir || dir.endsWith('\\') || dir.endsWith('/') ? '' : sep;
  const tpl = options?.nameTemplate || (options?.model ? DEFAULT_NAME_TEMPLATE : '{name}_x{scale}');
  const fileName = formatOutputName(base, tpl, {
    model: options?.model || DEFAULT_SETTINGS.model,
    scale,
    format,
  });
  return `${dir}${joiner}${fileName}`;
}

export function buildArgs(
  job: Pick<Job, 'input' | 'output'>,
  s: Settings,
  overrides?: { scale?: 2 | 3 | 4; format?: Format },
): string[] {
  const runScale = overrides?.scale ?? (s.postDownscale ? 4 : s.scale);
  const runFormat = overrides?.format ?? s.format;
  const args = ['-i', job.input, '-o', job.output, '-n', s.model, '-s', String(runScale), '-f', runFormat];
  if (s.tileSize > 0) args.push('-t', String(s.tileSize));
  return args;
}

export function isImagePath(p: string): boolean {
  return /\.(png|jpe?g|webp|bmp)$/i.test(p);
}

export function nextQueued(jobs: Job[]): Job | undefined {
  return jobs.find((j) => j.status === 'queued');
}

export function parseProgress(chunk: string): number | null {
  const matches = [...chunk.matchAll(/(\d{1,3}(?:\.\d{1,2})?)\s*%/g)];
  if (!matches.length) return null;
  for (let i = matches.length - 1; i >= 0; i--) {
    const val = Number(matches[i][1]);
    if (Number.isFinite(val) && val >= 0 && val <= 100) {
      return val;
    }
  }
  return null;
}

export function estimateEtaSeconds(progress: number | undefined, elapsedMs: number): number | null {
  if (progress == null || !Number.isFinite(progress) || !Number.isFinite(elapsedMs)) return null;
  if (progress < 2 || progress >= 100 || elapsedMs < 400) return null;
  const remainingMs = (elapsedMs / progress) * (100 - progress);
  if (!Number.isFinite(remainingMs) || remainingMs < 0) return null;
  return Math.max(0, Math.round(remainingMs / 1000));
}

export function formatDuration(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) return `${hrs}h ${String(mins).padStart(2, '0')}m`;
  return `${mins}m ${String(secs).padStart(2, '0')}s`;
}

export function formatBytes(n?: number): string {
  if (n == null) return '—';
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

export function reorderItems<T>(list: T[], fromIndex: number, toIndex: number): T[] {
  if (
    fromIndex < 0 ||
    toIndex < 0 ||
    fromIndex >= list.length ||
    toIndex >= list.length ||
    fromIndex === toIndex
  ) {
    return list;
  }
  const next = list.slice();
  const [moved] = next.splice(fromIndex, 1);
  next.splice(toIndex, 0, moved);
  return next;
}

export function removeCompleted<T extends { status: JobStatus }>(list: T[]): T[] {
  return list.filter((item) => item.status !== 'done' && item.status !== 'skipped');
}

export function normalizeRestoredJobs(jobs: Job[]): Job[] {
  return jobs.map((job) =>
    job.status === 'running'
      ? { ...job, status: 'queued', progress: undefined, etaSeconds: undefined }
      : { ...job, etaSeconds: undefined },
  );
}

export function isProgressOnlyLine(line: string): boolean {
  const trimmed = line.trim();
  return !trimmed || /^\d{1,3}(?:\.\d{1,2})?\s*%$/.test(trimmed);
}
