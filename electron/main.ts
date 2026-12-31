import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, nativeImage, net, Notification, protocol, shell, Tray } from 'electron';
import { ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { pathToFileURL } from 'url';
import { Worker } from 'worker_threads';
import {
  blendRgbaBuffers,
  clampCropRect,
  clampEnsembleWeight,
  clampJpgQuality,
  clampMonotonicProgress,
  clampOverlap,
  computeOverallBatchProgress,
  computeTargetOutputSize,
  CropPreviewVariant,
  DEFAULT_SETTINGS,
  downscaleHalfSize,
  effectiveScale,
  formatDuration,
  gpuModelKey,
  HistoryEntry,
  isEnsembleActive,
  isImagePath,
  Job,
  ModelRunTarget,
  needsPostProcess,
  normalizeRestoredJobs,
  normalizeThreads,
  resolveEffectiveTileSize,
  resolveJobSettings,
  RollingEtaEstimator,
  Settings,
} from '../src/lib/engine';
import {
  ALL_FACE_MODELS,
  FACE_DETECTOR_SPEC,
  resolveFaceModel,
} from '../src/lib/face-restore';
import { engineForModel, NCNN_MODELS, resolveModel } from '../src/lib/models';
import { QualityScorecard } from '../src/lib/auto-mode';
import { blendAndJudgeAutoOutput, buildAutoPlan } from './auto-runner';
import { detectEngine, downloadEngine } from './engine-manager';
import { runFaceRestoreInWorker } from './face-runner';
import { cleanupTempFiles, measureDiskUsage } from './maintenance';
import { HudProgressState, MiniProgressHud } from './mini-hud';
import { WatchFolderService } from './watch-folder';
import {
  deleteModelBySpec,
  deleteOnnxModel,
  downloadOnnxModel,
  getOnnxModelFilePath,
  importCustomOnnxModel,
  listDownloadedOnnxModels,
  listModelsBySpecs,
} from './onnx-manager';
import { runOnnxInWorker } from './onnx-runner';
import {
  getImagePixelStats,
  runEngineWithRetry,
  TileFailureError,
  upscaleWithOverlappedTiles,
  validateImageFile,
} from './tiler';
import { hasPostPolish, hasPreProcess } from '../src/lib/image-ops';
import { applyPreProcessFile, shutdownImageOpsWorker, writePostPolishedFile } from './image-ops';
import { clearThumbCache, getOrCreateThumbnailPath } from './thumb-cache';
import { getImagePixelStatsAsync, shutdownVerifyWorker, validateImageFileAsync } from './verify-runner';

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'xscalar-img',
    privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, corsEnabled: true },
  },
]);

let lastDetectedGpu: string | null = null;
let currentWorker: Worker | null = null;
let onnxDownloadAbort: AbortController | null = null;

let win: BrowserWindow | null = null;
let tray: Tray | null = null;
const miniHud = new MiniProgressHud();
let lastHudState: HudProgressState | null = null;
let hudEnabledCache = DEFAULT_SETTINGS.floatingProgressHud;
let taskbarProgressCache = DEFAULT_SETTINGS.taskbarProgress;
let systemTrayCache = DEFAULT_SETTINGS.systemTray;
let current: ChildProcess | null = null;
let currentJobId: string | null = null;
let queueRunning = false;
let queuePaused = false;
let queueResumeResolvers: Array<() => void> = [];
let activePauseStartedAt: number | null = null;
let activeTotalPausedMs = 0;
let cancelledAll = false;
const cancelledJobIds = new Set<string>();
let downloadAbort: AbortController | null = null;
let cropPreviewCancelled = false;
let cropPreviewRunning = false;

function waitIfQueuePaused(): Promise<void> {
  if (!queuePaused || cancelledAll) return Promise.resolve();
  return new Promise<void>((resolve) => {
    if (!queuePaused || cancelledAll) resolve();
    else queueResumeResolvers.push(resolve);
  });
}

function wakeQueueWaiters(): void {
  const list = queueResumeResolvers;
  queueResumeResolvers = [];
  for (const r of list) r();
}

function pauseQueueRun(): boolean {
  if (!queueRunning || queuePaused) return false;
  queuePaused = true;
  if (activePauseStartedAt == null) activePauseStartedAt = Date.now();
  try {
    currentWorker?.postMessage({ type: 'pause' });
  } catch {
    // ignore if worker already exited
  }
  send('queue-paused', { paused: true });
  send('log', 'Queue paused — will hold after current step/tile finishes.');
  if (lastHudState?.running) {
    updateBackgroundProgress({ ...lastHudState, paused: true });
  } else {
    refreshTrayMenu();
  }
  return true;
}

function resumeQueueRun(): boolean {
  if (!queueRunning || !queuePaused) return false;
  queuePaused = false;
  if (activePauseStartedAt != null) {
    activeTotalPausedMs += Date.now() - activePauseStartedAt;
    activePauseStartedAt = null;
  }
  try {
    currentWorker?.postMessage({ type: 'resume' });
  } catch {
    // ignore if worker already exited
  }
  wakeQueueWaiters();
  send('queue-paused', { paused: false });
  send('log', 'Queue resumed.');
  if (lastHudState?.running) {
    updateBackgroundProgress({ ...lastHudState, paused: false });
  } else {
    refreshTrayMenu();
  }
  return true;
}

function cancelQueueRun(): void {
  cancelledAll = true;
  queuePaused = false;
  activePauseStartedAt = null;
  wakeQueueWaiters();
  send('queue-paused', { paused: false });
  onnxDownloadAbort?.abort();
  faceDownloadAbort?.abort();
  current?.kill();
  if (currentWorker) void currentWorker.terminate();
}

const watchService = new WatchFolderService({
  onFile: (filePath) => send('watch-file-detected', filePath),
  onStatus: (status) => {
    send('watch-status', status);
    refreshTrayMenu();
  },
  onLog: (line) => send('log', line),
});

function restoreMainWindow() {
  if (!win || win.isDestroyed()) {
    createWindow();
    return;
  }
  if (win.isMinimized()) win.restore();
  win.show();
  win.focus();
  miniHud.hide();
}

function isMainWindowInBackground(): boolean {
  if (!win || win.isDestroyed()) return true;
  return win.isMinimized() || !win.isVisible() || !win.isFocused();
}

function refreshTrayMenu() {
  if (!tray) return;
  const ws = watchService.getStatus();
  const statusLine = lastHudState?.running
    ? `${lastHudState.paused ? 'Paused · ' : ''}${Math.round(lastHudState.jobPercent)}% (${lastHudState.jobIndex}/${lastHudState.totalJobs}) · ${lastHudState.fileName}`
    : ws.active
      ? ws.paused
        ? 'Watch Folder paused'
        : 'Watching folder…'
      : 'Idle';
  tray.setToolTip(
    lastHudState?.running
      ? `XscalaR — ${lastHudState.paused ? 'Paused · ' : ''}${Math.round(lastHudState.overallPercent)}% (${lastHudState.jobIndex}/${lastHudState.totalJobs})${!lastHudState.paused && lastHudState.etaSeconds != null ? ` · ETA ${formatDuration(lastHudState.etaSeconds)}` : ''}`
      : `XscalaR — ${statusLine}`,
  );
  const template: Electron.MenuItemConstructorOptions[] = [
    { label: statusLine, enabled: false },
    { type: 'separator' },
    { label: 'Show XscalaR', click: () => restoreMainWindow() },
    {
      label: 'Floating mini progress bar',
      type: 'checkbox',
      checked: hudEnabledCache,
      click: (item) => {
        hudEnabledCache = item.checked;
        const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
        const next: Settings = { ...s, floatingProgressHud: item.checked };
        writeJson(settingsFile(), next);
        send('settings-updated', next);
        if (item.checked) {
          miniHud.resetDismiss();
          if (lastHudState?.running && isMainWindowInBackground()) {
            miniHud.showIfRunning(true);
          }
        } else {
          miniHud.hide();
        }
      },
    },
  ];
  if (ws.active) {
    template.push({
      label: ws.paused ? 'Resume Watch Folder' : 'Pause Watch Folder',
      click: () => {
        if (watchService.getStatus().paused) watchService.resume();
        else watchService.pause();
      },
    });
  }
  if (queueRunning) {
    template.push({
      label: queuePaused ? 'Resume Queue' : 'Pause Queue',
      click: () => {
        if (queuePaused) resumeQueueRun();
        else pauseQueueRun();
      },
    });
    template.push({
      label: 'Cancel Queue',
      click: () => cancelQueueRun(),
    });
  }
  template.push({ type: 'separator' }, { label: 'Quit XscalaR', click: () => app.quit() });
  tray.setContextMenu(Menu.buildFromTemplate(template));
}

let lastTrayMenuKey = '';

function updateBackgroundProgress(state: HudProgressState | null) {
  lastHudState = state;
  if (!state || !state.running) {
    if (win && !win.isDestroyed()) {
      win.setProgressBar(-1);
      win.setTitle('XscalaR');
    }
    miniHud.hide();
    const idleKey = `0:0:${watchService.getStatus().active ? 1 : 0}:${watchService.getStatus().paused ? 1 : 0}`;
    if (idleKey !== lastTrayMenuKey) {
      lastTrayMenuKey = idleKey;
      refreshTrayMenu();
    }
    return;
  }

  const ratio = Math.max(0, Math.min(1, state.overallPercent / 100));
  if (win && !win.isDestroyed()) {
    if (taskbarProgressCache) {
      win.setProgressBar(ratio, { mode: state.paused ? 'paused' : 'normal' });
    } else {
      win.setProgressBar(-1);
    }
    const pausedPrefix = state.paused ? 'Paused · ' : '';
    const etaPart = !state.paused && state.etaSeconds != null ? ` · ETA ${formatDuration(state.etaSeconds)}` : '';
    const countPart = state.totalJobs > 1 ? ` (${state.jobIndex}/${state.totalJobs})` : '';
    win.setTitle(`${pausedPrefix}${Math.round(state.jobPercent)}%${countPart}${etaPart} · ${state.fileName} — XscalaR`);
  }
  miniHud.update(state, hudEnabledCache && isMainWindowInBackground());
  const ws = watchService.getStatus();
  const menuKey = `1:${state.paused ? 1 : 0}:${ws.active ? 1 : 0}:${ws.paused ? 1 : 0}`;
  if (menuKey !== lastTrayMenuKey) {
    lastTrayMenuKey = menuKey;
    refreshTrayMenu();
  } else if (tray) {
    // Lightweight tooltip update without rebuilding the Win32 context menu
    tray.setToolTip(
      `XscalaR — ${state.paused ? 'Paused · ' : ''}${Math.round(state.overallPercent)}% (${state.jobIndex}/${state.totalJobs})${!state.paused && state.etaSeconds != null ? ` · ETA ${formatDuration(state.etaSeconds)}` : ''}`,
    );
  }
}

function syncSystemTray() {
  if (!systemTrayCache) {
    if (tray) {
      tray.destroy();
      tray = null;
    }
    return;
  }
  if (tray) {
    refreshTrayMenu();
    return;
  }
  const iconPath = path.join(__dirname, '../../build/icon.png');
  const icoPath = path.join(__dirname, '../../build/icon.ico');
  const src = fs.existsSync(iconPath) ? iconPath : fs.existsSync(icoPath) ? icoPath : null;
  if (!src) return;
  const img = nativeImage.createFromPath(src);
  if (img.isEmpty()) return;
  const trayImg = process.platform === 'win32' ? img.resize({ width: 16, height: 16, quality: 'best' }) : img;
  tray = new Tray(trayImg);
  tray.on('click', () => restoreMainWindow());
  tray.on('double-click', () => restoreMainWindow());
  refreshTrayMenu();
}

const settingsFile = () => path.join(app.getPath('userData'), 'settings.json');
const historyFile = () => path.join(app.getPath('userData'), 'history.json');
const queueFile = () => path.join(app.getPath('userData'), 'queue.json');
const engineDir = () => path.join(app.getPath('userData'), 'engine');
const onnxModelsDir = () => path.join(app.getPath('userData'), 'models', 'onnx');
const faceModelsDir = () => path.join(app.getPath('userData'), 'models', 'face');
let faceDownloadAbort: AbortController | null = null;

function readObjectJson<T extends object>(file: string, fallback: T): T {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return { ...fallback, ...parsed };
    }
  } catch {
    // ignore missing or corrupt file
  }
  return { ...fallback };
}

function readArrayJson<T>(file: string): T[] {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeJson(file: string, data: unknown) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(data, null, 2), 'utf8');
}

function send(channel: string, payload: unknown) {
  if (win && !win.isDestroyed()) {
    win.webContents.send(channel, payload);
  }
}

function imageSize(buf: Buffer): { width: number; height: number } | null {
  if (buf.length > 24 && buf.toString('ascii', 1, 4) === 'PNG') {
    return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
  }
  if (buf.length > 4 && buf[0] === 0xff && buf[1] === 0xd8) {
    let o = 2;
    while (o + 4 < buf.length) {
      if (buf[o] !== 0xff) break;
      const marker = buf[o + 1];
      if (marker === 0xff) {
        o += 1;
        continue;
      }
      if (marker === 0xd8 || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        o += 2;
        continue;
      }
      const len = buf.readUInt16BE(o + 2);
      if (len < 2 || o + 2 + len > buf.length) break;
      if (marker >= 0xc0 && marker <= 0xc3 && o + 9 <= buf.length) {
        return { height: buf.readUInt16BE(o + 5), width: buf.readUInt16BE(o + 7) };
      }
      o += 2 + len;
    }
  }
  if (buf.length > 30 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') {
    const chunk = buf.toString('ascii', 12, 16);
    if (chunk === 'VP8X') return { width: 1 + buf.readUIntLE(24, 3), height: 1 + buf.readUIntLE(27, 3) };
    if (chunk === 'VP8L') {
      const b = buf.readUInt32LE(21);
      return { width: 1 + (b & 0x3fff), height: 1 + ((b >> 14) & 0x3fff) };
    }
    if (chunk === 'VP8 ' && buf[23] === 0x9d && buf[24] === 0x01 && buf[25] === 0x2a) {
      return { width: buf.readUInt16LE(26) & 0x3fff, height: buf.readUInt16LE(28) & 0x3fff };
    }
  }
  return null;
}

function statImage(p: string) {
  try {
    const st = fs.statSync(p);
    const fd = fs.openSync(p, 'r');
    const buf = Buffer.alloc(65536);
    const read = fs.readSync(fd, buf, 0, buf.length, 0);
    fs.closeSync(fd);
    const dim = imageSize(buf.subarray(0, read));
    return { path: p, bytes: st.size, width: dim?.width, height: dim?.height };
  } catch {
    return { path: p };
  }
}

async function statImageAsync(p: string) {
  const fast = statImage(p);
  if (fast.width && fast.height) return fast;
  // Large EXIF/XMP/ICC headers in modern JPEGs (e.g. Gemini outputs) can push SOF past 64 KB.
  // Use sharp's header-only metadata reader so we always get exact dimensions without decoding pixels.
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const sharp = require('sharp');
    sharp.cache(false);
    const meta = await sharp(p, { limitInputPixels: false }).metadata();
    if (meta.width && meta.height) {
      return { ...fast, width: meta.width, height: meta.height };
    }
  } catch {
    // fall back to fast header result
  }
  return fast;
}

function expandPaths(paths: string[]): string[] {
  const out: string[] = [];
  for (const p of paths) {
    try {
      if (fs.statSync(p).isDirectory()) {
        for (const e of fs.readdirSync(p, { withFileTypes: true })) {
          const full = path.join(p, e.name);
          if (e.isDirectory()) out.push(...expandPaths([full]));
          else if (isImagePath(full)) out.push(full);
        }
      } else if (isImagePath(p)) {
        out.push(p);
      }
    } catch {
      // skip unreadable
    }
  }
  return out;
}

function loadSettingsWithAutoDetect(): Settings {
  const settings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  // Watcher does not auto-start across app restarts, so keep UI state accurate
  if (settings.watchFolderEnabled) {
    settings.watchFolderEnabled = false;
  }
  const exeMissing = !settings.exePath || !fs.existsSync(settings.exePath);
  if (exeMissing) {
    const detected = detectEngine(app.getPath('userData'), app.getAppPath());
    if (detected.found) {
      settings.exePath = detected.found;
      writeJson(settingsFile(), settings);
    }
  }
  return settings;
}

async function postProcessOutput(
  tempPngPath: string,
  finalOutputPath: string,
  settings: Settings,
  alreadyDownscaled: boolean,
  targetSize?: { width: number; height: number },
  referenceInputPath?: string,
): Promise<void> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');
  const meta = await sharp(tempPngPath, { limitInputPixels: false }).metadata();
  const srcW = meta.width || 0;
  const srcH = meta.height || 0;
  const shouldHalf = settings.postDownscale && !alreadyDownscaled && !targetSize;
  const desired = targetSize ?? (shouldHalf && srcW > 0 ? downscaleHalfSize(srcW, srcH) : { width: srcW, height: srcH });
  const needsResize = srcW > 0 && srcH > 0 && (desired.width !== srcW || desired.height !== srcH);
  const doPolish = hasPostPolish(settings);

  if (settings.format === 'png' && !needsResize && !doPolish) {
    fs.mkdirSync(path.dirname(finalOutputPath), { recursive: true });
    fs.copyFileSync(tempPngPath, finalOutputPath);
    return;
  }

  await writePostPolishedFile({
    sourcePath: tempPngPath,
    referenceInputPath,
    outPath: finalOutputPath,
    format: settings.format,
    jpgQuality: clampJpgQuality(settings.jpgQuality),
    targetSize: needsResize ? desired : undefined,
    polish: {
      postColorMatch: Boolean(settings.postColorMatch),
      postSharpen: settings.postSharpen || 0,
      postGrain: settings.postGrain || 0,
    },
  });
}

function persistLastTileForGpuModel(gpuName: string | null, model: Settings['model'], tileSize: number) {
  if (!gpuName || !tileSize || tileSize <= 0) return;
  const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  const key = gpuModelKey(gpuName, model);
  const map = { ...(s.lastTileByGpuModel || {}), [key]: tileSize };
  const next: Settings = { ...s, lastTileByGpuModel: map };
  writeJson(settingsFile(), next);
  send('settings-updated', next);
}

function persistLastOnnxTile(provider: string, modelId: string, tileSize: number) {
  if (!provider || !modelId || tileSize <= 0) return;
  const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  const key = `${provider.toLowerCase()}::${modelId.toLowerCase()}`;
  const map = { ...(s.lastOnnxTileByProviderModel || {}), [key]: tileSize };
  const next: Settings = { ...s, lastOnnxTileByProviderModel: map };
  writeJson(settingsFile(), next);
  send('settings-updated', next);
}

/**
 * Ensemble-ready single-model execution helper: dispatches cleanly to either
 * ONNX Runtime (DirectML/CPU in worker thread) or NCNN/Vulkan (execFile).
 */
async function executeModelTarget(
  job: Job,
  target: ModelRunTarget,
  safeSettings: Settings,
  resumeDir: string | undefined,
  callbacks: {
    onLog: (line: string) => void;
    onProgress: (pct: number) => void;
    isCancelled: () => boolean;
  },
): Promise<{
  engine: 'ncnn' | 'onnx';
  provider: string;
  usedTileSize: number;
  flaggedTiles: number[];
  rerunTiles: number[];
}> {
  const customModels = safeSettings.customOnnxModels || [];
  const spec = resolveModel(target.modelId, customModels);
  const engine = engineForModel(target.modelId, customModels);
  const modelSettings: Settings = { ...safeSettings, model: target.modelId };

  // Optional CPU pre-processing (JPEG de-block, denoise, light deblur) before inference
  let effectiveInputPath = job.input;
  let preTmpPath: string | null = null;
  if (hasPreProcess(modelSettings)) {
    preTmpPath = path.join(os.tmpdir(), `xscalar-pre-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`);
    const didPre = await applyPreProcessFile(job.input, preTmpPath, {
      preDenoise: modelSettings.preDenoise || 0,
      preDeblock: Boolean(modelSettings.preDeblock),
      preDeblur: modelSettings.preDeblur || 0,
    });
    if (didPre) {
      effectiveInputPath = preTmpPath;
      const bits: string[] = [];
      if (modelSettings.preDeblock) bits.push('de-block');
      if (modelSettings.preDenoise > 0) bits.push(`denoise ${modelSettings.preDenoise}%`);
      if (modelSettings.preDeblur > 0) bits.push(`deblur ${modelSettings.preDeblur}%`);
      callbacks.onLog(`Pre-processing (${bits.join(', ')})…`);
    }
  }

  try {
  if (engine === 'onnx') {
    if (!spec) {
      throw new Error(`Unknown ONNX model: ${target.modelId}`);
    }
    let modelPath = getOnnxModelFilePath(spec, onnxModelsDir());
    if (!fs.existsSync(modelPath)) {
      if (!spec.downloadUrl) {
        throw new Error(`ONNX model file missing: ${modelPath}`);
      }
      if (onnxDownloadAbort) {
        throw new Error('Another ONNX model download is already in progress.');
      }
      callbacks.onLog(`Model ${spec.displayName} not found locally — downloading to userData/models/onnx…`);
      const controller = new AbortController();
      onnxDownloadAbort = controller;
      try {
        modelPath = await downloadOnnxModel(
          spec,
          onnxModelsDir(),
          (p) => send('onnx-download-progress', p),
          controller.signal,
        );
      } finally {
        onnxDownloadAbort = null;
      }
    }

    const doOnnxPolish = hasPostPolish(modelSettings);
    const onnxOutPath = doOnnxPolish
      ? path.join(os.tmpdir(), `xscalar-post-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`)
      : job.output;

    let res;
    try {
      res = await runOnnxInWorker(
        {
          modelPath,
          modelSpec: spec,
          inputPath: effectiveInputPath,
          outputPath: onnxOutPath,
          preferredProvider: modelSettings.onnxProvider || 'dml',
          tileSize: modelSettings.onnxTileSize || 256,
          overlap: modelSettings.onnxOverlap ?? 32,
          targetScale: effectiveScale(modelSettings),
          postDownscale: modelSettings.postDownscale,
          format: doOnnxPolish ? 'png' : modelSettings.format,
          jpgQuality: modelSettings.jpgQuality,
          allowFp16: modelSettings.onnxAllowFp16,
          resumeDir,
        },
        {
          onWorker: (w) => {
            currentWorker = w;
            if (w && queuePaused) {
              try {
                w.postMessage({ type: 'pause' });
              } catch {
                // ignore
              }
            }
          },
          onLog: callbacks.onLog,
          onProgress: callbacks.onProgress,
          onPaused: (paused) => {
            if (lastHudState?.running) {
              updateBackgroundProgress({ ...lastHudState, paused });
            }
          },
          isCancelled: callbacks.isCancelled,
        },
      );
      if (doOnnxPolish) {
        const pNotes: string[] = [];
        if (modelSettings.postColorMatch) pNotes.push('color match');
        if (modelSettings.postSharpen > 0) pNotes.push(`sharpen ${modelSettings.postSharpen}%`);
        if (modelSettings.postGrain > 0) pNotes.push(`grain ${modelSettings.postGrain}%`);
        callbacks.onLog(`Post-polish (${pNotes.join(', ')}) → ${job.output}`);
        await writePostPolishedFile({
          sourcePath: onnxOutPath,
          referenceInputPath: job.input,
          outPath: job.output,
          format: modelSettings.format,
          jpgQuality: clampJpgQuality(modelSettings.jpgQuality),
          polish: {
            postColorMatch: Boolean(modelSettings.postColorMatch),
            postSharpen: modelSettings.postSharpen || 0,
            postGrain: modelSettings.postGrain || 0,
          },
        });
      }
    } finally {
      if (doOnnxPolish) {
        fs.rmSync(onnxOutPath, { force: true });
      }
    }

    persistLastOnnxTile(res.provider, spec.id, res.usedTileSize);
    return {
      engine: 'onnx',
      provider: res.provider === 'dml' ? 'DirectML' : 'CPU',
      usedTileSize: res.usedTileSize,
      flaggedTiles: [],
      rerunTiles: [],
    };
  }

  // NCNN/Vulkan path: always run native model scale (4x) to avoid realesrgan-ncnn-vulkan
  // segfaulting on -s 3 with 4x .param models, then Lanczos3-resize to exact 2x/3x target.
  const desiredScale: 2 | 3 | 4 = effectiveScale(modelSettings);
  const nativeScale: 2 | 3 | 4 = spec?.scale ?? 4;
  const engineScale: 2 | 3 | 4 = nativeScale;
  const needsScaleResize = desiredScale !== engineScale;
  const usePost = needsPostProcess(modelSettings) || needsScaleResize;
  const useTemp = usePost || modelSettings.overlappedTiling || modelSettings.qualityMode;
  const tempEngineOutput = useTemp
    ? path.join(os.tmpdir(), `xscalar-tmp-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`)
    : job.output;

  const ncnnCallbacks = {
    onChild: (child: ChildProcess | null) => {
      current = child;
    },
    onLog: callbacks.onLog,
    onProgress: callbacks.onProgress,
    isCancelled: callbacks.isCancelled,
    waitIfPaused: waitIfQueuePaused,
  };

  try {
    let alreadyDownscaled = false;
    let usedTileSize = resolveEffectiveTileSize(modelSettings, lastDetectedGpu);
    let flaggedTiles: number[] = [];
    let rerunTiles: number[] = [];
    let runGpu: string | null = lastDetectedGpu;

    const inputHeader = await statImageAsync(effectiveInputPath);
    const hasInputDims = Boolean(inputHeader.width && inputHeader.height);

    if ((modelSettings.overlappedTiling || modelSettings.qualityMode) && hasInputDims) {
      const result = await upscaleWithOverlappedTiles(
        effectiveInputPath,
        tempEngineOutput,
        modelSettings,
        engineScale,
        ncnnCallbacks,
        { resumeDir, knownGpuName: lastDetectedGpu },
      );
      alreadyDownscaled = Boolean(result.downscaledFrom);
      usedTileSize = result.usedTileSize;
      flaggedTiles = result.flaggedTiles;
      rerunTiles = result.rerunTiles;
      if (result.gpuName) {
        lastDetectedGpu = result.gpuName;
        runGpu = result.gpuName;
      }
      if (result.usedTiling) {
        callbacks.onLog(
          `Tiled run OK: ${result.tileCount} tiles${result.shiftedTileCount ? ` + ${result.shiftedTileCount} shifted` : ''}, ` +
            `tile=${result.usedTileSize}, retries=${result.retries}` +
            `${result.flaggedTiles.length ? `, flagged=[${result.flaggedTiles.map((x) => x + 1).join(',')}] rerun=[${result.rerunTiles.map((x) => x + 1).join(',')}]` : ''}`,
        );
      }
    } else {
      const inputStats = await getImagePixelStatsAsync(effectiveInputPath, getImagePixelStats);
      const expected =
        inputHeader.width && inputHeader.height
          ? { width: inputHeader.width * engineScale, height: inputHeader.height * engineScale }
          : undefined;
      const res = await runEngineWithRetry(
        effectiveInputPath,
        tempEngineOutput,
        modelSettings,
        { scale: engineScale, format: useTemp ? 'png' : modelSettings.format, tileSize: usedTileSize },
        ncnnCallbacks,
        inputStats,
        expected,
      );
      usedTileSize = res.usedTileSize;
      if (res.gpuName) {
        lastDetectedGpu = res.gpuName;
        runGpu = res.gpuName;
      }
      if (res.retries > 0) {
        callbacks.onLog(`Succeeded after ${res.retries} retry(s) at tile=${res.usedTileSize}`);
      }
    }

    if (!fs.existsSync(tempEngineOutput)) {
      throw new Error('Engine finished but output file was not created');
    }

    if (useTemp) {
      const targetSize =
        inputHeader.width && inputHeader.height
          ? computeTargetOutputSize(inputHeader.width, inputHeader.height, desiredScale)
          : undefined;
      const notes: string[] = [];
      if (needsScaleResize || (modelSettings.postDownscale && !alreadyDownscaled)) {
        notes.push(`${engineScale}x→${desiredScale}x Lanczos3`);
      }
      if (modelSettings.format === 'jpg') notes.push(`JPG quality ${modelSettings.jpgQuality}%`);
      if (modelSettings.postColorMatch) notes.push('color match');
      if (modelSettings.postSharpen > 0) notes.push(`sharpen ${modelSettings.postSharpen}%`);
      if (modelSettings.postGrain > 0) notes.push(`grain ${modelSettings.postGrain}%`);
      if (notes.length) {
        callbacks.onLog(`Post-processing (${notes.join(', ')}) → ${job.output}`);
      }
      await postProcessOutput(tempEngineOutput, job.output, modelSettings, alreadyDownscaled, targetSize, job.input);
    }

    if (!fs.existsSync(job.output)) {
      throw new Error('Post-processing finished but output file was not created');
    }

    const finalInputStats = await getImagePixelStatsAsync(job.input, getImagePixelStats);
    await validateImageFileAsync(job.output, finalInputStats, undefined, validateImageFile);
    persistLastTileForGpuModel(runGpu, modelSettings.model, usedTileSize);

    return {
      engine: 'ncnn',
      provider: 'Vulkan',
      usedTileSize,
      flaggedTiles,
      rerunTiles,
    };
  } finally {
    if (useTemp) {
      fs.rmSync(tempEngineOutput, { force: true });
    }
  }
  } finally {
    if (preTmpPath) {
      fs.rmSync(preTmpPath, { force: true });
    }
  }
}

async function blendImageFiles(
  primaryPath: string,
  secondaryPath: string,
  outPath: string,
  primaryWeight: number,
  format: Settings['format'],
  jpgQuality: number,
): Promise<void> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const sharp = require('sharp');
  const decA = await sharp(primaryPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const targetW = decA.info.width;
  const targetH = decA.info.height;
  const decB = await sharp(secondaryPath)
    .ensureAlpha()
    .resize(targetW, targetH, { kernel: 'lanczos3', fit: 'fill' })
    .raw()
    .toBuffer({ resolveWithObject: true });

  const blended = blendRgbaBuffers(decA.data, decB.data, primaryWeight);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  let pipeline = sharp(blended, { raw: { width: targetW, height: targetH, channels: 4 } });
  if (format === 'jpg') {
    await pipeline.removeAlpha().jpeg({ quality: clampJpgQuality(jpgQuality), mozjpeg: false }).toFile(outPath);
  } else if (format === 'webp') {
    await pipeline.webp({ quality: 92 }).toFile(outPath);
  } else {
    await pipeline.png({ compressionLevel: 6 }).toFile(outPath);
  }
}

async function executeWithOptionalEnsemble(
  job: Job,
  jobSettings: Settings,
  resumeDir: string | undefined,
  callbacks: {
    onLog: (line: string) => void;
    onProgress: (pct: number) => void;
    isCancelled: () => boolean;
  },
): Promise<{
  engine: 'ncnn' | 'onnx';
  provider: string;
  usedTileSize: number;
  flaggedTiles: number[];
  rerunTiles: number[];
  qualityScore?: QualityScorecard;
  autoSummary?: string;
  autoFaceOverride?: {
    enabled: boolean;
    model: Settings['faceRestoreModel'];
    strength: number;
    codeformerFidelity: number;
  };
}> {
  if (jobSettings.autoMode) {
    const detectorPath = getOnnxModelFilePath(FACE_DETECTOR_SPEC, faceModelsDir());
    const installedNcnn =
      jobSettings.exePath && fs.existsSync(path.join(path.dirname(jobSettings.exePath), 'models'))
        ? NCNN_MODELS.filter(
            (m) =>
              fs.existsSync(path.join(path.dirname(jobSettings.exePath), 'models', `${m.id}.param`)) &&
              fs.existsSync(path.join(path.dirname(jobSettings.exePath), 'models', `${m.id}.bin`)),
          ).map((m) => m.id)
        : [];
    const availableOnnx = listDownloadedOnnxModels(onnxModelsDir(), jobSettings.customOnnxModels || [])
      .filter((m) => m.downloaded)
      .map((m) => m.id);
    // Allow auto-download fallback if neither built-in ONNX model is downloaded yet
    const onnxList = availableOnnx.length > 0 ? availableOnnx : ['4xPurePhoto-RealPLSKR', '4x-UltraSharpV2_Lite'];

    const { profile, plan } = await buildAutoPlan(
      job.input,
      fs.existsSync(detectorPath) ? detectorPath : undefined,
      installedNcnn,
      onnxList,
    );
    const sameModel = plan.secondaryModel === plan.primaryModel;
    callbacks.onLog(
      `AUTO [${plan.category}]: ${plan.primaryModel}${sameModel ? '' : ` + ${plan.secondaryModel}`}` +
        `${plan.faceRestore ? ` + face(${plan.faceRestoreModel})` : ''} — ${plan.reason}`,
    );
    callbacks.onLog(
      `AUTO profile: edges=${(profile.edgeDensity * 100).toFixed(0)}%, flat=${(profile.flatRatio * 100).toFixed(0)}%, jpeg=${(profile.jpegBlockiness * 100).toFixed(0)}%, noise=${(profile.noiseLevel * 100).toFixed(0)}%, faces=${profile.faceCount}`,
    );

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-auto-'));
    const basePath = path.join(tmpDir, 'base.png');
    const detailPath = path.join(tmpDir, 'detail.png');
    const prePath = path.join(tmpDir, 'pre.png');
    const blendedPath = path.join(tmpDir, 'blended.png');
    // Run pre-process ONCE before both passes, and post-polish ONCE after blending
    const doAutoPre = hasPreProcess(jobSettings);
    const doAutoPost = hasPostPolish(jobSettings);
    let passInput = job.input;
    if (doAutoPre) {
      const didPre = await applyPreProcessFile(job.input, prePath, {
        preDenoise: jobSettings.preDenoise || 0,
        preDeblock: Boolean(jobSettings.preDeblock),
        preDeblur: jobSettings.preDeblur || 0,
      });
      if (didPre) {
        passInput = prePath;
        callbacks.onLog('AUTO pre-processing once for both passes…');
      }
    }
    const passSettings: Settings = {
      ...jobSettings,
      autoMode: false,
      ensembleEnabled: false,
      format: 'png',
      preDenoise: 0,
      preDeblock: false,
      preDeblur: 0,
      postColorMatch: false,
      postSharpen: 0,
      postGrain: 0,
    };

    try {
      const resA = await executeModelTarget(
        { ...job, input: passInput, output: basePath },
        { modelId: plan.primaryModel },
        passSettings,
        undefined,
        {
          onLog: callbacks.onLog,
          onProgress: (p) => callbacks.onProgress(sameModel ? Math.min(92, p * 0.92) : Math.min(46, p * 0.46)),
          isCancelled: callbacks.isCancelled,
        },
      );
      if (callbacks.isCancelled()) throw new Error('cancelled');
      await waitIfQueuePaused();
      if (callbacks.isCancelled()) throw new Error('cancelled');

      let resB = resA;
      let secondInputPath = basePath;
      if (!sameModel) {
        resB = await executeModelTarget(
          { ...job, input: passInput, output: detailPath },
          { modelId: plan.secondaryModel },
          passSettings,
          undefined,
          {
            onLog: callbacks.onLog,
            onProgress: (p) => callbacks.onProgress(46 + Math.min(46, p * 0.46)),
            isCancelled: callbacks.isCancelled,
          },
        );
        secondInputPath = detailPath;
      }
      if (callbacks.isCancelled()) throw new Error('cancelled');

      callbacks.onLog(`AUTO blending (edge-masked + halo clamp) & running Local Quality Judge…`);
      const { qualityScore } = await blendAndJudgeAutoOutput({
        inputPath: job.input,
        basePath,
        detailPath: secondInputPath,
        outPath: doAutoPost ? blendedPath : job.output,
        plan,
        format: doAutoPost ? 'png' : jobSettings.format,
        jpgQuality: jobSettings.jpgQuality,
        onLog: callbacks.onLog,
      });
      if (doAutoPost) {
        callbacks.onLog('AUTO applying post-polish once to blended output…');
        await writePostPolishedFile({
          sourcePath: blendedPath,
          referenceInputPath: job.input,
          outPath: job.output,
          format: jobSettings.format,
          jpgQuality: clampJpgQuality(jobSettings.jpgQuality),
          polish: {
            postColorMatch: Boolean(jobSettings.postColorMatch),
            postSharpen: jobSettings.postSharpen || 0,
            postGrain: jobSettings.postGrain || 0,
          },
        });
      }
      await validateImageFileAsync(job.output, await getImagePixelStatsAsync(job.input, getImagePixelStats), undefined, validateImageFile);
      callbacks.onProgress(100);

      const autoSummary = `Auto [${plan.category}] · ${sameModel ? plan.primaryModel : `${plan.primaryModel}+${plan.secondaryModel}`}`;
      return {
        engine: resA.engine,
        provider: sameModel ? `Auto (${resA.provider})` : `Auto (${resA.provider}+${resB.provider})`,
        usedTileSize: Math.min(resA.usedTileSize, resB.usedTileSize),
        flaggedTiles: [...new Set([...resA.flaggedTiles, ...resB.flaggedTiles])],
        rerunTiles: [...new Set([...resA.rerunTiles, ...resB.rerunTiles])],
        qualityScore,
        autoSummary,
        autoFaceOverride: plan.faceRestore
          ? {
              enabled: true,
              model: plan.faceRestoreModel,
              strength: plan.faceRestoreStrength,
              codeformerFidelity: plan.codeformerFidelity,
            }
          : { enabled: false, model: jobSettings.faceRestoreModel, strength: 0, codeformerFidelity: 0.7 },
      };
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  if (!isEnsembleActive(jobSettings)) {
    return executeModelTarget(job, { modelId: jobSettings.model }, jobSettings, resumeDir, callbacks);
  }

  const primaryWeight = clampEnsembleWeight(jobSettings.ensembleWeight);
  const pctA = Math.round(primaryWeight * 100);
  const pctB = 100 - pctA;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-ensemble-'));
  const passAPath = path.join(tmpDir, 'passA.png');
  const passBPath = path.join(tmpDir, 'passB.png');
  const prePath = path.join(tmpDir, 'pre.png');
  const blendedPath = path.join(tmpDir, 'blended.png');
  const doEnsPre = hasPreProcess(jobSettings);
  const doEnsPost = hasPostPolish(jobSettings);
  let passInput = job.input;
  const passSettings: Settings = {
    ...jobSettings,
    format: 'png',
    preDenoise: 0,
    preDeblock: false,
    preDeblur: 0,
    postColorMatch: false,
    postSharpen: 0,
    postGrain: 0,
  };

  try {
    if (doEnsPre) {
      const didPre = await applyPreProcessFile(job.input, prePath, {
        preDenoise: jobSettings.preDenoise || 0,
        preDeblock: Boolean(jobSettings.preDeblock),
        preDeblur: jobSettings.preDeblur || 0,
      });
      if (didPre) {
        passInput = prePath;
        callbacks.onLog('Ensemble pre-processing once for both passes…');
      }
    }
    callbacks.onLog(
      `Ensemble blend: ${pctA}% ${jobSettings.model} + ${pctB}% ${jobSettings.ensembleSecondaryModel}`,
    );
    callbacks.onLog(`[Ensemble 1/2] Running ${jobSettings.model}…`);
    const resA = await executeModelTarget(
      { ...job, input: passInput, output: passAPath },
      { modelId: jobSettings.model, weight: primaryWeight },
      passSettings,
      undefined,
      {
        onLog: callbacks.onLog,
        onProgress: (p) => callbacks.onProgress(Math.min(48, p * 0.48)),
        isCancelled: callbacks.isCancelled,
      },
    );

    if (callbacks.isCancelled()) throw new Error('cancelled');
    await waitIfQueuePaused();
    if (callbacks.isCancelled()) throw new Error('cancelled');

    callbacks.onLog(`[Ensemble 2/2] Running ${jobSettings.ensembleSecondaryModel}…`);
    const resB = await executeModelTarget(
      { ...job, input: passInput, output: passBPath },
      { modelId: jobSettings.ensembleSecondaryModel, weight: 1 - primaryWeight },
      passSettings,
      undefined,
      {
        onLog: callbacks.onLog,
        onProgress: (p) => callbacks.onProgress(48 + Math.min(48, p * 0.48)),
        isCancelled: callbacks.isCancelled,
      },
    );

    if (callbacks.isCancelled()) throw new Error('cancelled');

    callbacks.onLog(`Blending ${pctA}% / ${pctB}% → ${job.output}`);
    await blendImageFiles(
      passAPath,
      passBPath,
      doEnsPost ? blendedPath : job.output,
      primaryWeight,
      doEnsPost ? 'png' : jobSettings.format,
      jobSettings.jpgQuality,
    );
    if (doEnsPost) {
      callbacks.onLog('Ensemble applying post-polish once to blended output…');
      await writePostPolishedFile({
        sourcePath: blendedPath,
        referenceInputPath: job.input,
        outPath: job.output,
        format: jobSettings.format,
        jpgQuality: clampJpgQuality(jobSettings.jpgQuality),
        polish: {
          postColorMatch: Boolean(jobSettings.postColorMatch),
          postSharpen: jobSettings.postSharpen || 0,
          postGrain: jobSettings.postGrain || 0,
        },
      });
    }
    await validateImageFileAsync(job.output, await getImagePixelStatsAsync(job.input, getImagePixelStats), undefined, validateImageFile);
    callbacks.onProgress(100);

    const provider =
      resA.provider === resB.provider ? `${resA.provider} (blend)` : `${resA.provider}+${resB.provider}`;
    return {
      engine: resA.engine,
      provider,
      usedTileSize: Math.min(resA.usedTileSize, resB.usedTileSize),
      flaggedTiles: [...new Set([...resA.flaggedTiles, ...resB.flaggedTiles])],
      rerunTiles: [...new Set([...resA.rerunTiles, ...resB.rerunTiles])],
    };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function ensureFaceModelFiles(
  faceRestoreModel: string,
  onLog: (line: string) => void,
  isCancelled: () => boolean = () => false,
): Promise<{ detectorPath: string; faceModelPath: string; faceSpec: NonNullable<ReturnType<typeof resolveFaceModel>> }> {
  const faceSpec = resolveFaceModel(faceRestoreModel) || resolveFaceModel('gfpgan-1.4')!;
  const ensureFile = async (spec: typeof FACE_DETECTOR_SPEC) => {
    if (isCancelled()) throw new Error('cancelled');
    const targetPath = getOnnxModelFilePath(spec, faceModelsDir());
    if (!fs.existsSync(targetPath) || (spec.expectedBytes && fs.statSync(targetPath).size !== spec.expectedBytes)) {
      if (faceDownloadAbort) throw new Error('Another face model download is already in progress.');
      onLog(`Downloading face model ${spec.displayName}…`);
      const controller = new AbortController();
      faceDownloadAbort = controller;
      try {
        await downloadOnnxModel(
          spec,
          faceModelsDir(),
          (progress) => send('face-download-progress', progress),
          controller.signal,
        );
      } finally {
        faceDownloadAbort = null;
      }
    }
    return targetPath;
  };
  const detectorPath = await ensureFile(FACE_DETECTOR_SPEC);
  const faceModelPath = await ensureFile(faceSpec);
  return { detectorPath, faceModelPath, faceSpec };
}

async function runCropPreviewBatch(req: {
  inputPath: string;
  cropX: number;
  cropY: number;
  cropSize: number;
  variants: CropPreviewVariant[];
  settings: Settings;
}): Promise<void> {
  if (cropPreviewRunning) {
    throw new Error('A crop A/B preview is already running.');
  }
  cropPreviewRunning = true;
  cropPreviewCancelled = false;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'xscalar-crop-'));

  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const sharp = require('sharp');
    const meta = await sharp(req.inputPath).rotate().metadata();
    const imgW = meta.width || 256;
    const imgH = meta.height || 256;
    const rect = clampCropRect(req.cropX, req.cropY, req.cropSize || 256, imgW, imgH);
    const cropInPath = path.join(tmpDir, 'crop-in.png');

    await sharp(req.inputPath)
      .rotate()
      .extract(rect)
      .png({ compressionLevel: 3 })
      .toFile(cropInPath);

    const cropDataUrl = `data:image/png;base64,${fs.readFileSync(cropInPath).toString('base64')}`;
    send('crop-preview-progress', { stage: 'crop-ready', cropDataUrl, cropRect: rect });

    const diskSettings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const baseSettings: Settings = {
      ...DEFAULT_SETTINGS,
      ...req.settings,
      threads: normalizeThreads(req.settings.threads),
      tileOverlap: clampOverlap(req.settings.tileOverlap),
      jpgQuality: clampJpgQuality(req.settings.jpgQuality),
      lastTileByGpuModel: diskSettings.lastTileByGpuModel || {},
      lastOnnxTileByProviderModel: diskSettings.lastOnnxTileByProviderModel || {},
      customOnnxModels: diskSettings.customOnnxModels || req.settings.customOnnxModels || [],
    };

    const variants = (req.variants || []).slice(0, 4);
    for (let i = 0; i < variants.length; i++) {
      const v = variants[i];
      if (cropPreviewCancelled) {
        send('crop-preview-progress', { stage: 'variant', variantId: v.id, status: 'cancelled' });
        continue;
      }

      send('crop-preview-progress', { stage: 'variant', variantId: v.id, status: 'running' });
      const startedAt = Date.now();
      const outPath = path.join(tmpDir, `variant-${i}.png`);
      const variantSettings: Settings = {
        ...baseSettings,
        model: v.model,
        scale: 4,
        postDownscale: false,
        format: 'png',
        overlappedTiling: false,
        qualityMode: false,
        shiftedPass: false,
        ensembleEnabled: false,
        tileSize: Math.min(256, baseSettings.tileSize > 0 ? baseSettings.tileSize : 256),
        onnxTileSize: Math.max(256, baseSettings.onnxTileSize || 256),
        faceRestore: v.faceRestore,
        faceRestoreModel: v.faceRestoreModel,
        faceRestoreStrength: v.faceRestoreStrength,
        codeformerFidelity: v.codeformerFidelity,
      };
      const fakeJob: Job = {
        id: `crop-${v.id}`,
        input: cropInPath,
        output: outPath,
        status: 'running',
      };

      try {
        const res = await executeModelTarget(
          fakeJob,
          { modelId: v.model },
          variantSettings,
          undefined,
          {
            onLog: (line) => send('log', `[A/B ${i + 1}] ${line}`),
            onProgress: () => {},
            isCancelled: () => cropPreviewCancelled,
          },
        );

        if (v.faceRestore && !cropPreviewCancelled) {
          const { detectorPath, faceModelPath, faceSpec } = await ensureFaceModelFiles(
            v.faceRestoreModel,
            (line) => send('log', `[A/B ${i + 1}] ${line}`),
            () => cropPreviewCancelled,
          );
          await runFaceRestoreInWorker(
            {
              outputPath: outPath,
              detectorPath,
              modelPath: faceModelPath,
              modelSpec: faceSpec,
              strength: v.faceRestoreStrength,
              codeformerFidelity: v.codeformerFidelity,
              preferredProvider: variantSettings.onnxProvider,
              format: 'png',
              jpgQuality: 92,
            },
            {
              onWorker: (w) => {
                currentWorker = w;
              },
              onLog: (line) => send('log', `[A/B ${i + 1}] ${line}`),
              isCancelled: () => cropPreviewCancelled,
            },
          );
        }

        if (cropPreviewCancelled) {
          send('crop-preview-progress', { stage: 'variant', variantId: v.id, status: 'cancelled' });
          continue;
        }

        const outMeta = await sharp(outPath).metadata();
        const dataUrl = `data:image/png;base64,${fs.readFileSync(outPath).toString('base64')}`;
        send('crop-preview-progress', {
          stage: 'variant',
          variantId: v.id,
          status: 'done',
          dataUrl,
          elapsedMs: Date.now() - startedAt,
          provider: res.provider,
          engine: res.engine,
          width: outMeta.width || 0,
          height: outMeta.height || 0,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        send('crop-preview-progress', {
          stage: 'variant',
          variantId: v.id,
          status: cropPreviewCancelled ? 'cancelled' : 'error',
          error: cropPreviewCancelled ? undefined : msg,
        });
      }
    }
  } finally {
    cropPreviewRunning = false;
    send('crop-preview-progress', { stage: 'done' });
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function runQueue(jobs: Job[], settings: Settings, options?: { resumeMap?: Record<string, string> }) {
  queueRunning = true;
  queuePaused = false;
  activePauseStartedAt = null;
  activeTotalPausedMs = 0;
  cancelledAll = false;
  cancelledJobIds.clear();
  miniHud.resetDismiss();
  send('queue-paused', { paused: false });
  const diskSettings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  const safeSettings: Settings = {
    ...DEFAULT_SETTINGS,
    ...settings,
    threads: normalizeThreads(settings.threads),
    tileOverlap: clampOverlap(settings.tileOverlap),
    jpgQuality: clampJpgQuality(settings.jpgQuality),
    ensembleWeight: clampEnsembleWeight(settings.ensembleWeight),
    lastTileByGpuModel: diskSettings.lastTileByGpuModel || settings.lastTileByGpuModel || {},
    lastOnnxTileByProviderModel: diskSettings.lastOnnxTileByProviderModel || settings.lastOnnxTileByProviderModel || {},
    customOnnxModels: diskSettings.customOnnxModels || settings.customOnnxModels || [],
  };
  hudEnabledCache = safeSettings.floatingProgressHud !== false;
  taskbarProgressCache = safeSettings.taskbarProgress !== false;
  systemTrayCache = safeSettings.systemTray !== false;
  syncSystemTray();

  const totalJobs = jobs.length;
  let processedJobs = 0;
  let batchCompleted = 0;
  let batchSkipped = 0;
  let batchFailed = 0;
  let firstCompletedOutputDir: string | null = null;

  try {
  for (const job of jobs) {
    await waitIfQueuePaused();
    if (cancelledAll || cancelledJobIds.has(job.id)) {
      processedJobs++;
      send('job-status', { id: job.id, status: 'cancelled', progress: undefined, etaSeconds: undefined });
      continue;
    }

    const jobSettings = resolveJobSettings(safeSettings, job);
    const resumeDir = options?.resumeMap?.[job.id] ?? job.resumeDir;
    if (!resumeDir && jobSettings.skipExisting && fs.existsSync(job.output)) {
      const outputStat = await statImageAsync(job.output);
      batchSkipped++;
      processedJobs++;
      send('job-status', { id: job.id, status: 'skipped', progress: 100, etaSeconds: undefined, elapsedMs: 0, outputStat });
      send('log', `SKIP (exists): ${job.output}`);
      continue;
    }

    currentJobId = job.id;
    activePauseStartedAt = null;
    activeTotalPausedMs = 0;
    const jobIndex = processedJobs + 1;
    const fileName = path.basename(job.input);
    const startedAt = Date.now();
    const etaEstimator = new RollingEtaEstimator();
    const activeElapsedMs = () =>
      Math.max(
        0,
        Date.now() -
          startedAt -
          activeTotalPausedMs -
          (activePauseStartedAt != null ? Date.now() - activePauseStartedAt : 0),
      );
    const jobEngine = engineForModel(jobSettings.model, jobSettings.customOnnxModels);
    const providerLabel = isEnsembleActive(jobSettings)
      ? 'Ensemble blend'
      : jobEngine === 'onnx'
        ? `ONNX · ${jobSettings.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}`
        : 'NCNN · Vulkan';

    send('job-status', {
      id: job.id,
      status: 'running',
      progress: 0,
      etaSeconds: undefined,
      error: undefined,
      engine: jobEngine,
    });
    updateBackgroundProgress({
      running: true,
      fileName,
      jobIndex,
      totalJobs,
      jobPercent: 0,
      overallPercent: computeOverallBatchProgress(processedJobs, totalJobs, 0),
      provider: providerLabel,
    });

    const isCancelled = () => cancelledAll || cancelledJobIds.has(job.id);
    let currentPhaseLabel = providerLabel;
    let lastReportedPct = 0;

    try {
      fs.mkdirSync(path.dirname(job.output), { recursive: true });
      watchService.markKnownOutput(job.output);
      const res = await executeWithOptionalEnsemble(job, jobSettings, resumeDir, {
        onLog: (line) => {
          send('log', line);
          // Show exact phase name in Mini-HUD / tray tooltip so user always knows what step is running
          if (/^AUTO \[.*?\]:/.test(line)) currentPhaseLabel = line.replace(/^AUTO /, 'Auto ');
          else if (/^\[Ensemble 1\/2\]/.test(line)) currentPhaseLabel = 'Pass 1/2';
          else if (/^\[Ensemble 2\/2\]/.test(line)) currentPhaseLabel = 'Pass 2/2';
          else if (/^AUTO blending|^Blending /.test(line)) currentPhaseLabel = 'Blending & judging…';
          else if (/^Re-running flagged tile/.test(line)) currentPhaseLabel = 'Refining flagged tile…';
        },
        onProgress: (pct) => {
          const elapsedMs = activeElapsedMs();
          const scaled = jobSettings.faceRestore || jobSettings.autoMode ? pct * 0.92 : pct;
          const displayPct = clampMonotonicProgress(lastReportedPct, scaled, 99);
          lastReportedPct = displayPct;
          const etaSeconds = queuePaused ? undefined : (etaEstimator.update(displayPct, elapsedMs) ?? undefined);
          send('job-status', { id: job.id, status: 'running', progress: displayPct, etaSeconds, elapsedMs, engine: jobEngine });
          updateBackgroundProgress({
            running: true,
            paused: queuePaused,
            fileName,
            jobIndex,
            totalJobs,
            jobPercent: displayPct,
            overallPercent: computeOverallBatchProgress(processedJobs, totalJobs, displayPct),
            etaSeconds,
            provider: currentPhaseLabel,
          });
        },
        isCancelled,
      });

      const effectiveFace = res.autoFaceOverride
        ? {
            enabled: res.autoFaceOverride.enabled || jobSettings.faceRestore,
            model: jobSettings.faceRestore ? jobSettings.faceRestoreModel : res.autoFaceOverride.model,
            strength: jobSettings.faceRestore ? jobSettings.faceRestoreStrength : res.autoFaceOverride.strength,
            codeformerFidelity: jobSettings.faceRestore ? jobSettings.codeformerFidelity : res.autoFaceOverride.codeformerFidelity,
          }
        : {
            enabled: jobSettings.faceRestore,
            model: jobSettings.faceRestoreModel,
            strength: jobSettings.faceRestoreStrength,
            codeformerFidelity: jobSettings.codeformerFidelity,
          };

      if (effectiveFace.enabled && !isCancelled()) {
        await waitIfQueuePaused();
        if (isCancelled()) throw new Error('cancelled');
        const { detectorPath, faceModelPath, faceSpec } = await ensureFaceModelFiles(
          effectiveFace.model,
          (line) => send('log', line),
          isCancelled,
        );
        const facePct = clampMonotonicProgress(lastReportedPct, 94, 99);
        lastReportedPct = facePct;
        send('job-status', {
          id: job.id,
          status: 'running',
          progress: facePct,
          elapsedMs: activeElapsedMs(),
          engine: jobEngine,
        });
        updateBackgroundProgress({
          running: true,
          paused: queuePaused,
          fileName,
          jobIndex,
          totalJobs,
          jobPercent: facePct,
          overallPercent: computeOverallBatchProgress(processedJobs, totalJobs, facePct),
          provider: `Face restore (${faceSpec.displayName})`,
        });
        await runFaceRestoreInWorker(
          {
            outputPath: job.output,
            detectorPath,
            modelPath: faceModelPath,
            modelSpec: faceSpec,
            strength: effectiveFace.strength,
            codeformerFidelity: effectiveFace.codeformerFidelity,
            preferredProvider: jobSettings.onnxProvider,
            format: jobSettings.format,
            jpgQuality: jobSettings.jpgQuality,
          },
          {
            onWorker: (w) => {
              currentWorker = w;
            },
            onLog: (line) => send('log', line),
            isCancelled,
          },
        );
      }

      const elapsedMs = activeElapsedMs();
      batchCompleted++;
      if (!firstCompletedOutputDir) {
        firstCompletedOutputDir = path.dirname(job.output);
      }
      send('job-status', {
        id: job.id,
        status: 'done',
        progress: 100,
        etaSeconds: undefined,
        elapsedMs,
        outputStat: await statImageAsync(job.output),
        resumeDir: undefined,
        failedTileIndex: undefined,
        flaggedTiles: res.flaggedTiles,
        rerunTiles: res.rerunTiles,
        usedTileSize: res.usedTileSize,
        engine: res.engine,
        provider: res.provider,
        qualityScore: res.qualityScore,
        autoSummary: res.autoSummary,
      });
    } catch (e) {
      const wasCancelled = isCancelled();
      const msg = e instanceof Error ? e.message : String(e);
      const tileErr = e instanceof TileFailureError ? e : null;
      send('job-status', {
        id: job.id,
        status: wasCancelled ? 'cancelled' : 'error',
        progress: undefined,
        etaSeconds: undefined,
        elapsedMs: Date.now() - startedAt,
        error: wasCancelled ? undefined : msg,
        resumeDir: tileErr?.resumeDir,
        failedTileIndex: tileErr?.failedTileIndex,
        engine: jobEngine,
      });
      if (wasCancelled) {
        send('log', `CANCELLED ${job.input}`);
      } else {
        batchFailed++;
        send('log', `ERROR ${job.input}: ${msg}`);
      }
    } finally {
      processedJobs++;
      currentJobId = null;
    }
  }

  const totalFinished = batchCompleted + batchSkipped + batchFailed;
  if (totalFinished > 0 && !cancelledAll) {
    if (safeSettings.notifyOnComplete && Notification.isSupported()) {
      try {
        const iconPath = path.join(__dirname, '../../build/icon.png');
        const icon = fs.existsSync(iconPath) ? nativeImage.createFromPath(iconPath) : undefined;
        const parts: string[] = [];
        if (batchCompleted > 0) parts.push(`${batchCompleted} done`);
        if (batchSkipped > 0) parts.push(`${batchSkipped} skipped`);
        if (batchFailed > 0) parts.push(`${batchFailed} failed`);
        const notif = new Notification({
          title: 'XscalaR — Batch complete',
          body: parts.join(' · '),
          icon: icon && !icon.isEmpty() ? icon : undefined,
        });
        notif.on('click', () => {
          if (win && !win.isDestroyed()) {
            if (win.isMinimized()) win.restore();
            win.focus();
          }
        });
        notif.show();
      } catch {
        // ignore notification errors on unsupported desktops
      }
    }
    if (safeSettings.autoOpenOutputOnComplete && batchCompleted > 0) {
      const targetDir = firstCompletedOutputDir || safeSettings.outputDir;
      if (targetDir && fs.existsSync(targetDir)) {
        void shell.openPath(targetDir);
      }
    }
  }

  } finally {
    queueRunning = false;
    queuePaused = false;
    activePauseStartedAt = null;
    wakeQueueWaiters();
    cancelledJobIds.clear();
    send('queue-paused', { paused: false });
    updateBackgroundProgress(null);
    if (batchFailed > 0 && taskbarProgressCache && win && !win.isDestroyed()) {
      win.setProgressBar(1, { mode: 'error' });
      setTimeout(() => {
        if (!queueRunning && win && !win.isDestroyed()) win.setProgressBar(-1);
      }, 4000);
    }
    send('queue-done', {});
  }
}

function getAppIconPath(): string | undefined {
  const candidates = [
    path.join(__dirname, '../../build/icon.ico'),
    path.join(__dirname, '../../build/icon.png'),
  ];
  return candidates.find((p) => fs.existsSync(p));
}

function createWindow() {
  win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1040,
    minHeight: 680,
    backgroundColor: '#1A1917',
    autoHideMenuBar: true,
    icon: getAppIconPath(),
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.on('blur', () => {
    if (queueRunning && hudEnabledCache) miniHud.showIfRunning(true);
  });
  win.on('minimize', () => {
    if (queueRunning && hudEnabledCache) miniHud.showIfRunning(true);
  });
  win.on('focus', () => miniHud.hide());
  win.on('restore', () => {
    if (win?.isFocused()) miniHud.hide();
  });
  win.on('closed', () => {
    win = null;
    miniHud.hide();
  });
  const dev = process.env.VITE_DEV_SERVER_URL;
  if (dev) void win.loadURL(dev);
  else void win.loadFile(path.join(__dirname, '../../dist/index.html'));
}

app.whenReady().then(() => {
  if (process.platform === 'win32') {
    app.setAppUserModelId('com.susayoh.xscalar');
  }
  const startupSettings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  hudEnabledCache = startupSettings.floatingProgressHud !== false;
  taskbarProgressCache = startupSettings.taskbarProgress !== false;
  systemTrayCache = startupSettings.systemTray !== false;
  syncSystemTray();

  ipcMain.handle('hud:restore', () => {
    restoreMainWindow();
    return true;
  });
  ipcMain.handle('hud:toggle-pause', () => {
    if (queuePaused) resumeQueueRun();
    else pauseQueueRun();
    return queuePaused;
  });
  ipcMain.handle('hud:cancel', () => {
    cancelQueueRun();
    return true;
  });
  ipcMain.handle('hud:dismiss', () => {
    miniHud.dismissForCurrentRun();
    return true;
  });
  // Fast zero-base64 local image streaming for large outputs (e.g. 65 MP PNGs)
  protocol.handle('xscalar-img', (request) => {
    try {
      const url = new URL(request.url);
      const filePath = url.searchParams.get('p') || '';
      if (!filePath || !isImagePath(filePath) || !fs.existsSync(filePath)) {
        return new Response('Not found', { status: 404 });
      }
      return net.fetch(pathToFileURL(filePath).toString());
    } catch {
      return new Response('Bad request', { status: 400 });
    }
  });

  ipcMain.handle('settings:get', () => loadSettingsWithAutoDetect());
  ipcMain.handle('settings:set', (_e, s: Settings) => {
    const merged: Settings = {
      ...DEFAULT_SETTINGS,
      ...s,
      jpgQuality: clampJpgQuality(s.jpgQuality),
      tileOverlap: clampOverlap(s.tileOverlap),
      threads: normalizeThreads(s.threads),
      ensembleWeight: clampEnsembleWeight(s.ensembleWeight),
    };
    writeJson(settingsFile(), merged);
    watchService.setOutputDir(merged.outputDir);
    hudEnabledCache = merged.floatingProgressHud !== false;
    taskbarProgressCache = merged.taskbarProgress !== false;
    systemTrayCache = merged.systemTray !== false;
    if (!hudEnabledCache) miniHud.hide();
    if (!taskbarProgressCache && win && !win.isDestroyed()) win.setProgressBar(-1);
    syncSystemTray();
    if (lastHudState?.running) updateBackgroundProgress(lastHudState);
    return merged;
  });

  ipcMain.handle('engine:detect', () => detectEngine(app.getPath('userData'), app.getAppPath()));
  ipcMain.handle('engine:download', async () => {
    if (downloadAbort) {
      throw new Error('An engine download is already in progress.');
    }
    const controller = new AbortController();
    downloadAbort = controller;
    try {
      const exePath = await downloadEngine(
        engineDir(),
        (progress) => send('engine-download-progress', progress),
        controller.signal,
      );
      const settings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
      settings.exePath = exePath;
      writeJson(settingsFile(), settings);
      return { exePath, settings };
    } finally {
      downloadAbort = null;
    }
  });
  ipcMain.handle('engine:cancel-download', () => {
    downloadAbort?.abort();
    return true;
  });

  ipcMain.handle('ncnn:list-models', (_e, exeOverride?: string) => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const exePath = typeof exeOverride === 'string' && exeOverride ? exeOverride : s.exePath;
    if (!exePath) return null;
    const modelsDir = path.join(path.dirname(exePath), 'models');
    if (!fs.existsSync(modelsDir)) return null;
    return NCNN_MODELS.filter(
      (m) => fs.existsSync(path.join(modelsDir, `${m.id}.param`)) && fs.existsSync(path.join(modelsDir, `${m.id}.bin`)),
    ).map((m) => m.id);
  });

  ipcMain.handle('onnx:list-models', () => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    return listDownloadedOnnxModels(onnxModelsDir(), s.customOnnxModels || []);
  });
  ipcMain.handle('face:list-models', () => listModelsBySpecs(ALL_FACE_MODELS, faceModelsDir()));
  ipcMain.handle('face:download-model', async (_e, modelId: string) => {
    const spec = resolveFaceModel(modelId);
    if (!spec) throw new Error(`Unknown face restore model: ${modelId}`);
    if (faceDownloadAbort) throw new Error('Another face model download is already in progress.');
    const controller = new AbortController();
    faceDownloadAbort = controller;
    try {
      const filePath = await downloadOnnxModel(
        spec,
        faceModelsDir(),
        (progress) => send('face-download-progress', progress),
        controller.signal,
      );
      return { filePath, models: listModelsBySpecs(ALL_FACE_MODELS, faceModelsDir()) };
    } finally {
      faceDownloadAbort = null;
    }
  });
  ipcMain.handle('face:cancel-download', () => {
    faceDownloadAbort?.abort();
    return true;
  });
  ipcMain.handle('face:delete-model', (_e, modelId: string) => {
    const spec = resolveFaceModel(modelId);
    if (spec) deleteModelBySpec(spec, faceModelsDir());
    return { models: listModelsBySpecs(ALL_FACE_MODELS, faceModelsDir()) };
  });
  ipcMain.handle('onnx:download-model', async (_e, modelId: string) => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const spec = resolveModel(modelId, s.customOnnxModels || []);
    if (!spec || spec.engine !== 'onnx') {
      throw new Error(`Unknown ONNX model: ${modelId}`);
    }
    if (onnxDownloadAbort) {
      throw new Error('Another ONNX model download is already in progress.');
    }
    const controller = new AbortController();
    onnxDownloadAbort = controller;
    try {
      const filePath = await downloadOnnxModel(
        spec,
        onnxModelsDir(),
        (progress) => send('onnx-download-progress', progress),
        controller.signal,
      );
      return { filePath, models: listDownloadedOnnxModels(onnxModelsDir(), s.customOnnxModels || []) };
    } finally {
      onnxDownloadAbort = null;
    }
  });
  ipcMain.handle('onnx:cancel-download', () => {
    onnxDownloadAbort?.abort();
    return true;
  });
  ipcMain.handle('onnx:delete-model', (_e, modelId: string) => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const isCustom = (s.customOnnxModels || []).some((m) => m.id === modelId);
    deleteOnnxModel(modelId, onnxModelsDir(), s.customOnnxModels || []);
    if (isCustom) {
      const next: Settings = {
        ...s,
        customOnnxModels: (s.customOnnxModels || []).filter((m) => m.id !== modelId),
        model: s.model === modelId ? '4xPurePhoto-RealPLSKR' : s.model,
      };
      writeJson(settingsFile(), next);
      send('settings-updated', next);
    }
    const latest = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    return { models: listDownloadedOnnxModels(onnxModelsDir(), latest.customOnnxModels || []), settings: latest };
  });
  ipcMain.handle('onnx:pick-custom', async () => {
    const r = await dialog.showOpenDialog({
      title: 'Select custom .onnx model',
      filters: [{ name: 'ONNX Model', extensions: ['onnx'] }],
      properties: ['openFile'],
    });
    if (r.canceled || !r.filePaths[0]) return null;
    return { srcPath: r.filePaths[0], fileName: path.basename(r.filePaths[0]) };
  });
  ipcMain.handle('onnx:import-custom', async (_e, srcPath: string, scale: 2 | 3 | 4, displayName: string) => {
    const spec = await importCustomOnnxModel(srcPath, scale, displayName, onnxModelsDir());
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const existing = (s.customOnnxModels || []).filter((m) => m.id !== spec.id);
    const next: Settings = {
      ...s,
      customOnnxModels: [...existing, spec],
      model: spec.id,
    };
    writeJson(settingsFile(), next);
    send('settings-updated', next);
    return {
      spec,
      settings: next,
      models: listDownloadedOnnxModels(onnxModelsDir(), next.customOnnxModels || []),
    };
  });

  ipcMain.handle('queue:get', () => normalizeRestoredJobs(readArrayJson<Job>(queueFile())));
  ipcMain.handle('queue:set', (_e, jobs: Job[]) => {
    const stripped = jobs.map(
      ({ id, input, output, status, error, progress, elapsedMs, inStat, outStat, resumeDir, failedTileIndex, flaggedTiles, rerunTiles, usedTileSize, engine, provider, configOverride, qualityScore, autoSummary }) => ({
        id,
        input,
        output,
        status,
        error,
        progress,
        elapsedMs,
        inStat,
        outStat,
        resumeDir,
        failedTileIndex,
        flaggedTiles,
        rerunTiles,
        usedTileSize,
        engine,
        provider,
        configOverride,
        qualityScore,
        autoSummary,
      }),
    );
    writeJson(queueFile(), stripped);
    return true;
  });

  ipcMain.handle('history:get', () => readArrayJson<HistoryEntry>(historyFile()));
  ipcMain.handle('history:add', (_e, entry: HistoryEntry) => {
    const existing = readArrayJson<HistoryEntry>(historyFile());
    const next = [entry, ...existing].slice(0, 50);
    writeJson(historyFile(), next);
    return next;
  });
  ipcMain.handle('history:remove', (_e, target: { id?: string; index?: number }) => {
    const existing = readArrayJson<HistoryEntry>(historyFile());
    const next = target?.id
      ? existing.filter((entry) => entry.id !== target.id)
      : typeof target?.index === 'number' && target.index >= 0
        ? existing.filter((_entry, idx) => idx !== target.index)
        : existing;
    writeJson(historyFile(), next);
    return next;
  });
  ipcMain.handle('history:clear', () => {
    writeJson(historyFile(), []);
    return [];
  });

  ipcMain.handle('pick:exe', async () => {
    const r = await dialog.showOpenDialog({
      title: 'Select realesrgan-ncnn-vulkan.exe',
      filters: [{ name: 'Executable', extensions: ['exe'] }],
      properties: ['openFile'],
    });
    return r.canceled ? null : r.filePaths[0];
  });
  ipcMain.handle('pick:files', async () => {
    const r = await dialog.showOpenDialog({
      filters: [{ name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp'] }],
      properties: ['openFile', 'multiSelections'],
    });
    return r.canceled ? [] : r.filePaths;
  });
  ipcMain.handle('pick:folder', async () => {
    const r = await dialog.showOpenDialog({ properties: ['openDirectory'] });
    return r.canceled ? null : r.filePaths[0];
  });
  ipcMain.handle('expand', (_e, paths: string[]) => expandPaths(paths));
  ipcMain.handle('stat', (_e, p: string) => statImageAsync(p));
  ipcMain.handle('file-exists', (_e, p: string) => {
    try {
      return Boolean(p) && fs.existsSync(p);
    } catch {
      return false;
    }
  });
  ipcMain.handle('media-url', (_e, p: string) => {
    try {
      if (!p || !isImagePath(p) || !fs.existsSync(p)) return null;
      return `xscalar-img://local/?p=${encodeURIComponent(p)}&t=${Math.floor(fs.statSync(p).mtimeMs)}`;
    } catch {
      return null;
    }
  });
  ipcMain.handle('thumb-url', async (_e, p: string) => {
    try {
      if (!p || !isImagePath(p) || !fs.existsSync(p)) return null;
      const thumbPath = await getOrCreateThumbnailPath(p, app.getPath('userData'));
      if (thumbPath && fs.existsSync(thumbPath)) {
        return `xscalar-img://local/?p=${encodeURIComponent(thumbPath)}`;
      }
      return `xscalar-img://local/?p=${encodeURIComponent(p)}&t=${Math.floor(fs.statSync(p).mtimeMs)}`;
    } catch {
      return null;
    }
  });
  ipcMain.handle('dataurl', (_e, p: string) => {
    try {
      const ext = path.extname(p).slice(1).toLowerCase().replace('jpg', 'jpeg');
      return `data:image/${ext};base64,${fs.readFileSync(p).toString('base64')}`;
    } catch {
      return null;
    }
  });
  ipcMain.handle('paste-image', () => {
    const img = clipboard.readImage();
    if (img.isEmpty()) return null;
    const dir = path.join(app.getPath('userData'), 'pasted');
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, `paste-${Date.now()}.png`);
    fs.writeFileSync(file, img.toPNG());
    return file;
  });

  ipcMain.handle('queue:run', (_e, jobs: Job[], settings: Settings) => {
    if (queueRunning || cropPreviewRunning) {
      throw new Error(cropPreviewRunning ? 'Wait for A/B crop preview to finish before starting the queue.' : 'A queue run is already in progress.');
    }
    void runQueue(jobs, settings);
    return true;
  });
  ipcMain.handle('job:resume', (_e, job: Job, settings: Settings) => {
    if (queueRunning || cropPreviewRunning) {
      throw new Error(cropPreviewRunning ? 'Wait for A/B crop preview to finish before resuming.' : 'A queue run is already in progress.');
    }
    const resumeMap = job.resumeDir ? { [job.id]: job.resumeDir } : undefined;
    void runQueue([job], settings, { resumeMap });
    return true;
  });
  ipcMain.handle('queue:pause', () => pauseQueueRun());
  ipcMain.handle('queue:resume', () => resumeQueueRun());
  ipcMain.handle('queue:cancel', () => {
    cancelQueueRun();
    return true;
  });
  ipcMain.handle('job:cancel', (_e, jobId: string) => {
    cancelledJobIds.add(jobId);
    if (currentJobId === jobId) {
      onnxDownloadAbort?.abort();
      faceDownloadAbort?.abort();
      if (current) current.kill();
      if (currentWorker) void currentWorker.terminate();
    } else {
      send('job-status', { id: jobId, status: 'cancelled', progress: undefined, etaSeconds: undefined });
    }
    return true;
  });

  ipcMain.handle('preview:run-crop', (_e, req) => {
    if (queueRunning || currentJobId) {
      throw new Error('Wait for the active queue job to finish before running A/B crop preview.');
    }
    void runCropPreviewBatch(req);
    return true;
  });
  ipcMain.handle('preview:cancel-crop', () => {
    cropPreviewCancelled = true;
    onnxDownloadAbort?.abort();
    faceDownloadAbort?.abort();
    current?.kill();
    if (currentWorker) void currentWorker.terminate();
    return true;
  });

  ipcMain.handle(
    'export:save-image',
    async (_e, req: { defaultName: string; format: 'png' | 'jpg'; dataUrl: string }) => {
      const ext = req.format === 'jpg' ? 'jpg' : 'png';
      const filters =
        ext === 'jpg'
          ? [
              { name: 'JPEG Image', extensions: ['jpg', 'jpeg'] },
              { name: 'PNG Image', extensions: ['png'] },
            ]
          : [
              { name: 'PNG Image', extensions: ['png'] },
              { name: 'JPEG Image', extensions: ['jpg', 'jpeg'] },
            ];
      const r = await dialog.showSaveDialog({
        title: 'Export Comparison Image',
        defaultPath: req.defaultName || `comparison.${ext}`,
        filters,
      });
      if (r.canceled || !r.filePath) return { savedPath: null };
      const targetExt = path.extname(r.filePath).toLowerCase();
      const base64 = req.dataUrl.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
      const rawBuf = Buffer.from(base64, 'base64');
      if (targetExt === '.jpg' || targetExt === '.jpeg') {
        if (/^data:image\/jpeg/i.test(req.dataUrl)) {
          fs.writeFileSync(r.filePath, rawBuf);
        } else {
          const img = nativeImage.createFromBuffer(rawBuf);
          fs.writeFileSync(r.filePath, img.toJPEG(92));
        }
      } else if (targetExt === '.png' && /^data:image\/jpeg/i.test(req.dataUrl)) {
        const img = nativeImage.createFromBuffer(rawBuf);
        fs.writeFileSync(r.filePath, img.toPNG());
      } else {
        fs.writeFileSync(r.filePath, rawBuf);
      }
      return { savedPath: r.filePath };
    },
  );

  ipcMain.handle('maintenance:get-disk-usage', () =>
    measureDiskUsage({ userDataDir: app.getPath('userData'), tempDir: os.tmpdir() }),
  );
  ipcMain.handle('maintenance:cleanup-temp', () => {
    if (queueRunning || currentJobId || cropPreviewRunning) {
      throw new Error('Cannot clean temp files while an upscale or crop preview is running.');
    }
    const queued = readArrayJson<Job>(queueFile());
    const protectedPaths = queued.map((j) => j.resumeDir).filter((p): p is string => Boolean(p));
    return cleanupTempFiles({
      userDataDir: app.getPath('userData'),
      tempDir: os.tmpdir(),
      protectedPaths,
    });
  });
  ipcMain.handle('maintenance:clear-thumbs', () => {
    const res = clearThumbCache(app.getPath('userData'));
    const usage = measureDiskUsage({ userDataDir: app.getPath('userData'), tempDir: os.tmpdir() });
    return { ...res, usage };
  });
  ipcMain.handle('maintenance:open-user-data', () => {
    void shell.openPath(app.getPath('userData'));
    return true;
  });

  ipcMain.handle('watch:start', (_e, folder: string, opts?: { outputDir?: string; ignoreExisting?: boolean }) => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const status = watchService.start(folder, {
      outputDir: opts?.outputDir ?? s.outputDir,
      ignoreExisting: opts?.ignoreExisting ?? true,
    });
    const next: Settings = { ...s, watchFolderPath: folder, watchFolderEnabled: true };
    writeJson(settingsFile(), next);
    send('settings-updated', next);
    return status;
  });
  ipcMain.handle('watch:stop', () => {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    const status = watchService.stop();
    const next: Settings = { ...s, watchFolderEnabled: false };
    writeJson(settingsFile(), next);
    send('settings-updated', next);
    return status;
  });
  ipcMain.handle('watch:pause', () => watchService.pause());
  ipcMain.handle('watch:resume', () => watchService.resume());
  ipcMain.handle('watch:status', () => watchService.getStatus());

  ipcMain.handle('open-output', (_e, p: string) => {
    if (p && fs.existsSync(p)) shell.showItemInFolder(p);
    else if (p) void shell.openPath(p);
    return true;
  });
  ipcMain.handle('copy', (_e, text: string) => {
    clipboard.writeText(text);
    return true;
  });

  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('before-quit', () => {
  cancelledAll = true;
  watchService.stop();
  miniHud.destroy();
  if (tray) {
    tray.destroy();
    tray = null;
  }
  try {
    const s = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
    if (s.watchFolderEnabled) {
      writeJson(settingsFile(), { ...s, watchFolderEnabled: false });
    }
  } catch {
    // ignore settings write error during shutdown
  }
  downloadAbort?.abort();
  onnxDownloadAbort?.abort();
  faceDownloadAbort?.abort();
  current?.kill();
  if (currentWorker) void currentWorker.terminate();
  shutdownVerifyWorker();
  shutdownImageOpsWorker();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
