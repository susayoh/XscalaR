import { app, BrowserWindow, clipboard, dialog, ipcMain, nativeImage, net, protocol, shell } from 'electron';
import { ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { pathToFileURL } from 'url';
import {
  clampJpgQuality,
  clampOverlap,
  DEFAULT_SETTINGS,
  downscaleHalfSize,
  estimateEtaSeconds,
  gpuModelKey,
  HistoryEntry,
  isImagePath,
  Job,
  needsPostProcess,
  normalizeRestoredJobs,
  normalizeThreads,
  resolveEffectiveTileSize,
  Settings,
} from '../src/lib/engine';
import { detectEngine, downloadEngine } from './engine-manager';
import {
  getImagePixelStats,
  runEngineWithRetry,
  TileFailureError,
  upscaleWithOverlappedTiles,
  validateImageFile,
} from './tiler';

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'xscalar-img',
    privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, corsEnabled: true },
  },
]);

let lastDetectedGpu: string | null = null;

let win: BrowserWindow | null = null;
let current: ChildProcess | null = null;
let currentJobId: string | null = null;
let cancelledAll = false;
const cancelledJobIds = new Set<string>();
let downloadAbort: AbortController | null = null;

const settingsFile = () => path.join(app.getPath('userData'), 'settings.json');
const historyFile = () => path.join(app.getPath('userData'), 'history.json');
const queueFile = () => path.join(app.getPath('userData'), 'queue.json');
const engineDir = () => path.join(app.getPath('userData'), 'engine');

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

async function encodeWebpFromPng(pngDataUrl: string, targetW: number, targetH: number): Promise<Buffer> {
  if (!win || win.isDestroyed()) {
    throw new Error('Cannot encode WebP without an active window.');
  }
  const encoded: string = await win.webContents.executeJavaScript(`
    (async () => {
      const img = new Image();
      img.src = ${JSON.stringify(pngDataUrl)};
      await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; });
      const canvas = document.createElement('canvas');
      canvas.width = ${targetW};
      canvas.height = ${targetH};
      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, ${targetW}, ${targetH});
      return canvas.toDataURL('image/webp', 0.92);
    })()
  `);
  const base64 = encoded.replace(/^data:image\/webp;base64,/, '');
  return Buffer.from(base64, 'base64');
}

async function postProcessOutput(
  tempPngPath: string,
  finalOutputPath: string,
  settings: Settings,
  alreadyDownscaled: boolean,
): Promise<void> {
  if (settings.format === 'png' && (alreadyDownscaled || !settings.postDownscale)) {
    fs.mkdirSync(path.dirname(finalOutputPath), { recursive: true });
    fs.copyFileSync(tempPngPath, finalOutputPath);
    return;
  }

  let img = nativeImage.createFromPath(tempPngPath);
  if (img.isEmpty()) {
    throw new Error('Failed to decode intermediate PNG for post-processing');
  }
  const size = img.getSize();
  const shouldDownscale = settings.postDownscale && !alreadyDownscaled;
  const target = shouldDownscale ? downscaleHalfSize(size.width, size.height) : size;

  if (settings.format === 'webp') {
    const pngDataUrl = `data:image/png;base64,${fs.readFileSync(tempPngPath).toString('base64')}`;
    const webpBuf = await encodeWebpFromPng(pngDataUrl, target.width, target.height);
    fs.writeFileSync(finalOutputPath, webpBuf);
    return;
  }

  if (shouldDownscale) {
    img = img.resize({ width: target.width, height: target.height, quality: 'best' });
  }

  if (settings.format === 'jpg') {
    const quality = clampJpgQuality(settings.jpgQuality);
    fs.writeFileSync(finalOutputPath, img.toJPEG(quality));
  } else {
    fs.writeFileSync(finalOutputPath, img.toPNG());
  }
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

async function runQueue(jobs: Job[], settings: Settings, options?: { resumeMap?: Record<string, string> }) {
  cancelledAll = false;
  cancelledJobIds.clear();
  const diskSettings = readObjectJson(settingsFile(), DEFAULT_SETTINGS);
  const safeSettings: Settings = {
    ...DEFAULT_SETTINGS,
    ...settings,
    threads: normalizeThreads(settings.threads),
    tileOverlap: clampOverlap(settings.tileOverlap),
    jpgQuality: clampJpgQuality(settings.jpgQuality),
    lastTileByGpuModel: diskSettings.lastTileByGpuModel || settings.lastTileByGpuModel || {},
  };
  const engineScale: 2 | 3 | 4 = safeSettings.postDownscale ? 4 : safeSettings.scale;
  const usePost = needsPostProcess(safeSettings);

  for (const job of jobs) {
    if (cancelledAll || cancelledJobIds.has(job.id)) {
      send('job-status', { id: job.id, status: 'cancelled', progress: undefined, etaSeconds: undefined });
      continue;
    }

    const resumeDir = options?.resumeMap?.[job.id] ?? job.resumeDir;
    if (!resumeDir && safeSettings.skipExisting && fs.existsSync(job.output)) {
      const outputStat = statImage(job.output);
      send('job-status', { id: job.id, status: 'skipped', progress: 100, etaSeconds: undefined, elapsedMs: 0, outputStat });
      send('log', `SKIP (exists): ${job.output}`);
      continue;
    }

    currentJobId = job.id;
    const startedAt = Date.now();
    const useTemp = usePost || safeSettings.overlappedTiling || safeSettings.qualityMode;
    const tempEngineOutput = useTemp
      ? path.join(os.tmpdir(), `xscalar-tmp-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`)
      : job.output;

    send('job-status', { id: job.id, status: 'running', progress: 0, etaSeconds: undefined, error: undefined });

    const isCancelled = () => cancelledAll || cancelledJobIds.has(job.id);
    const callbacks = {
      onChild: (child: ChildProcess | null) => {
        current = child;
      },
      onLog: (line: string) => send('log', line),
      onProgress: (pct: number) => {
        const elapsedMs = Date.now() - startedAt;
        const etaSeconds = estimateEtaSeconds(pct, elapsedMs) ?? undefined;
        send('job-status', { id: job.id, status: 'running', progress: pct, etaSeconds, elapsedMs });
      },
      isCancelled,
    };

    try {
      fs.mkdirSync(path.dirname(job.output), { recursive: true });
      let alreadyDownscaled = false;
      let usedTileSize = resolveEffectiveTileSize(safeSettings, lastDetectedGpu);
      let flaggedTiles: number[] = [];
      let rerunTiles: number[] = [];
      let runGpu: string | null = lastDetectedGpu;

      if ((safeSettings.overlappedTiling || safeSettings.qualityMode) && !nativeImage.createFromPath(job.input).isEmpty()) {
        const result = await upscaleWithOverlappedTiles(
          job.input,
          tempEngineOutput,
          safeSettings,
          engineScale,
          callbacks,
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
          send(
            'log',
            `Tiled run OK: ${result.tileCount} tiles${result.shiftedTileCount ? ` + ${result.shiftedTileCount} shifted` : ''}, ` +
              `tile=${result.usedTileSize}, retries=${result.retries}` +
              `${result.flaggedTiles.length ? `, flagged=[${result.flaggedTiles.map((x) => x + 1).join(',')}] rerun=[${result.rerunTiles.map((x) => x + 1).join(',')}]` : ''}`,
          );
        }
      } else {
        const inputStats = getImagePixelStats(job.input);
        const srcSize = nativeImage.createFromPath(job.input).getSize();
        const expected = srcSize.width > 0 ? { width: srcSize.width * engineScale, height: srcSize.height * engineScale } : undefined;
        const res = await runEngineWithRetry(
          job.input,
          tempEngineOutput,
          safeSettings,
          { scale: engineScale, format: useTemp ? 'png' : safeSettings.format, tileSize: usedTileSize },
          callbacks,
          inputStats,
          expected,
        );
        usedTileSize = res.usedTileSize;
        if (res.gpuName) {
          lastDetectedGpu = res.gpuName;
          runGpu = res.gpuName;
        }
        if (res.retries > 0) {
          send('log', `Succeeded after ${res.retries} retry(s) at tile=${res.usedTileSize}`);
        }
      }

      if (!fs.existsSync(tempEngineOutput)) {
        throw new Error('Engine finished but output file was not created');
      }

      if (useTemp) {
        const notes: string[] = [];
        if (safeSettings.postDownscale && !alreadyDownscaled) notes.push('4x→2x downscale');
        if (safeSettings.format === 'jpg') notes.push(`JPG quality ${safeSettings.jpgQuality}%`);
        if (notes.length) {
          send('log', `Post-processing (${notes.join(', ')}) → ${job.output}`);
        }
        await postProcessOutput(tempEngineOutput, job.output, safeSettings, alreadyDownscaled);
      }

      if (!fs.existsSync(job.output)) {
        throw new Error('Post-processing finished but output file was not created');
      }

      // Final validation on actual written output file (catches any encoder/GPU corruption)
      const finalInputStats = getImagePixelStats(job.input);
      validateImageFile(job.output, finalInputStats);

      // Persist last successful tile size per GPU/model so future runs start there
      persistLastTileForGpuModel(runGpu, safeSettings.model, usedTileSize);

      const elapsedMs = Date.now() - startedAt;
      send('job-status', {
        id: job.id,
        status: 'done',
        progress: 100,
        etaSeconds: undefined,
        elapsedMs,
        outputStat: statImage(job.output),
        resumeDir: undefined,
        failedTileIndex: undefined,
        flaggedTiles,
        rerunTiles,
        usedTileSize,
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
      });
      if (wasCancelled) {
        send('log', `CANCELLED ${job.input}`);
      } else {
        send('log', `ERROR ${job.input}: ${msg}`);
      }
    } finally {
      if (useTemp) {
        fs.rmSync(tempEngineOutput, { force: true });
      }
      currentJobId = null;
    }
  }

  cancelledJobIds.clear();
  send('queue-done', {});
}

function createWindow() {
  win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1040,
    minHeight: 680,
    backgroundColor: '#1A1917',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  const dev = process.env.VITE_DEV_SERVER_URL;
  if (dev) void win.loadURL(dev);
  else void win.loadFile(path.join(__dirname, '../../dist/index.html'));
}

app.whenReady().then(() => {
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
    };
    writeJson(settingsFile(), merged);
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

  ipcMain.handle('queue:get', () => normalizeRestoredJobs(readArrayJson<Job>(queueFile())));
  ipcMain.handle('queue:set', (_e, jobs: Job[]) => {
    const stripped = jobs.map(
      ({ id, input, output, status, error, progress, elapsedMs, inStat, outStat, resumeDir, failedTileIndex, flaggedTiles, rerunTiles, usedTileSize }) => ({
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
  ipcMain.handle('stat', (_e, p: string) => statImage(p));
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
    void runQueue(jobs, settings);
    return true;
  });
  ipcMain.handle('job:resume', (_e, job: Job, settings: Settings) => {
    const resumeMap = job.resumeDir ? { [job.id]: job.resumeDir } : undefined;
    void runQueue([job], settings, { resumeMap });
    return true;
  });
  ipcMain.handle('queue:cancel', () => {
    cancelledAll = true;
    current?.kill();
    return true;
  });
  ipcMain.handle('job:cancel', (_e, jobId: string) => {
    cancelledJobIds.add(jobId);
    if (currentJobId === jobId && current) {
      current.kill();
    } else {
      send('job-status', { id: jobId, status: 'cancelled', progress: undefined, etaSeconds: undefined });
    }
    return true;
  });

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
  downloadAbort?.abort();
  current?.kill();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
