import { app, BrowserWindow, clipboard, dialog, ipcMain, shell } from 'electron';
import { execFile, ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { buildArgs, DEFAULT_SETTINGS, isImagePath, Job, Settings } from '../src/lib/engine';

let win: BrowserWindow | null = null;
let current: ChildProcess | null = null;
let cancelled = false;
const settingsFile = () => path.join(app.getPath('userData'), 'settings.json');
const historyFile = () => path.join(app.getPath('userData'), 'history.json');

function readJson<T>(file: string, fallback: T): T {
  try { return { ...fallback, ...JSON.parse(fs.readFileSync(file, 'utf8')) }; } catch { return fallback; }
}
function writeJson(file: string, data: unknown) { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, JSON.stringify(data, null, 2)); }
function send(channel: string, payload: unknown) { win?.webContents.send(channel, payload); }

function imageSize(buf: Buffer): { width: number; height: number } | null {
  if (buf.length > 24 && buf.toString('ascii', 1, 4) === 'PNG') return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
  if (buf[0] === 0xff && buf[1] === 0xd8) {
    let o = 2;
    while (o + 9 < buf.length) {
      if (buf[o] !== 0xff) break;
      const marker = buf[o + 1]; const len = buf.readUInt16BE(o + 2);
      if (marker >= 0xc0 && marker <= 0xc3) return { height: buf.readUInt16BE(o + 5), width: buf.readUInt16BE(o + 7) };
      o += 2 + len;
    }
  }
  if (buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') {
    if (buf.toString('ascii', 12, 16) === 'VP8X') return { width: 1 + buf.readUIntLE(24, 3), height: 1 + buf.readUIntLE(27, 3) };
    if (buf.toString('ascii', 12, 16) === 'VP8L') { const b = buf.readUInt32LE(21); return { width: 1 + (b & 0x3fff), height: 1 + ((b >> 14) & 0x3fff) }; }
  }
  return null;
}
function statImage(p: string) {
  try {
    const st = fs.statSync(p); const fd = fs.openSync(p, 'r'); const buf = Buffer.alloc(65536);
    fs.readSync(fd, buf, 0, buf.length, 0); fs.closeSync(fd);
    const dim = imageSize(buf);
    return { path: p, bytes: st.size, width: dim?.width, height: dim?.height };
  } catch { return { path: p }; }
}
function expandPaths(paths: string[]): string[] {
  const out: string[] = [];
  for (const p of paths) {
    try {
      if (fs.statSync(p).isDirectory()) {
        for (const e of fs.readdirSync(p, { withFileTypes: true })) {
          const full = path.join(p, e.name);
          if (e.isDirectory()) out.push(...expandPaths([full])); else if (isImagePath(full)) out.push(full);
        }
      } else if (isImagePath(p)) out.push(p);
    } catch { /* skip unreadable */ }
  }
  return out;
}

async function runQueue(jobs: Job[], settings: Settings) {
  cancelled = false;
  for (const job of jobs) {
    if (cancelled) { send('job-status', { id: job.id, status: 'cancelled' }); continue; }
    send('job-status', { id: job.id, status: 'running' });
    send('log', `$ ${settings.exePath} ${buildArgs(job, settings).join(' ')}`);
    try {
      fs.mkdirSync(path.dirname(job.output), { recursive: true });
      await new Promise<void>((resolve, reject) => {
        current = execFile(settings.exePath, buildArgs(job, settings), { windowsHide: true }, (err) => {
          current = null;
          if (cancelled) reject(new Error('cancelled')); else if (err) reject(err); else resolve();
        });
        current.stdout?.on('data', (d) => send('log', String(d).trimEnd()));
        current.stderr?.on('data', (d) => send('log', String(d).trimEnd()));
      });
      if (!fs.existsSync(job.output)) throw new Error('exe finished but output file missing');
      send('job-status', { id: job.id, status: 'done', outputStat: statImage(job.output) });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      send('job-status', { id: job.id, status: cancelled ? 'cancelled' : 'error', error: msg });
      send('log', `ERROR ${job.input}: ${msg}`);
    }
  }
  send('queue-done', {});
}

function createWindow() {
  win = new BrowserWindow({ width: 1440, height: 900, backgroundColor: '#0b0e13', webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false } });
  const dev = process.env.VITE_DEV_SERVER_URL;
  if (dev) void win.loadURL(dev); else void win.loadFile(path.join(__dirname, '../../dist/index.html'));
}

app.whenReady().then(() => {
  ipcMain.handle('settings:get', () => readJson(settingsFile(), DEFAULT_SETTINGS));
  ipcMain.handle('settings:set', (_e, s: Settings) => { writeJson(settingsFile(), s); return s; });
  ipcMain.handle('history:get', () => { try { return JSON.parse(fs.readFileSync(historyFile(), 'utf8')); } catch { return []; } });
  ipcMain.handle('history:add', (_e, entry: unknown) => {
    let h: unknown[] = []; try { h = JSON.parse(fs.readFileSync(historyFile(), 'utf8')); } catch { /* empty */ }
    h = [entry, ...h].slice(0, 50); writeJson(historyFile(), h); return h;
  });
  ipcMain.handle('pick:exe', async () => {
    const r = await dialog.showOpenDialog({ title: 'Select realesrgan-ncnn-vulkan.exe', filters: [{ name: 'Executable', extensions: ['exe'] }], properties: ['openFile'] });
    return r.canceled ? null : r.filePaths[0];
  });
  ipcMain.handle('pick:files', async () => {
    const r = await dialog.showOpenDialog({ filters: [{ name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp'] }], properties: ['openFile', 'multiSelections'] });
    return r.canceled ? [] : r.filePaths;
  });
  ipcMain.handle('pick:folder', async () => {
    const r = await dialog.showOpenDialog({ properties: ['openDirectory'] });
    return r.canceled ? null : r.filePaths[0];
  });
  ipcMain.handle('expand', (_e, paths: string[]) => expandPaths(paths));
  ipcMain.handle('stat', (_e, p: string) => statImage(p));
  ipcMain.handle('dataurl', (_e, p: string) => {
    try {
      const ext = path.extname(p).slice(1).toLowerCase().replace('jpg', 'jpeg');
      return `data:image/${ext};base64,${fs.readFileSync(p).toString('base64')}`;
    } catch { return null; }
  });
  ipcMain.handle('paste-image', () => {
    const img = clipboard.readImage();
    if (img.isEmpty()) return null;
    const dir = path.join(app.getPath('userData'), 'pasted'); fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, `paste-${Date.now()}.png`); fs.writeFileSync(file, img.toPNG()); return file;
  });
  ipcMain.handle('queue:run', (_e, jobs: Job[], settings: Settings) => { void runQueue(jobs, settings); return true; });
  ipcMain.handle('queue:cancel', () => { cancelled = true; current?.kill(); return true; });
  ipcMain.handle('open-output', (_e, p: string) => { if (p && fs.existsSync(p)) shell.showItemInFolder(p); else if (p) void shell.openPath(p); return true; });
  ipcMain.handle('copy', (_e, text: string) => { clipboard.writeText(text); return true; });
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
