import { execFile } from 'child_process';
import * as fs from 'fs';
import * as https from 'https';
import * as os from 'os';
import * as path from 'path';

export const ENGINE_EXE_NAME = process.platform === 'win32' ? 'realesrgan-ncnn-vulkan.exe' : 'realesrgan-ncnn-vulkan';
export const ENGINE_RELEASE_TAG = 'v0.2.5.0';
export const ENGINE_WINDOWS_ZIP_NAME = 'realesrgan-ncnn-vulkan-20220424-windows.zip';
export const ENGINE_WINDOWS_DOWNLOAD_URL = `https://github.com/xinntao/Real-ESRGAN/releases/download/${ENGINE_RELEASE_TAG}/${ENGINE_WINDOWS_ZIP_NAME}`;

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

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile();
  } catch {
    return false;
  }
}

function listDirsMatching(parentDir: string, pattern: RegExp): string[] {
  try {
    return fs
      .readdirSync(parentDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && pattern.test(entry.name))
      .map((entry) => path.join(parentDir, entry.name))
      .sort()
      .reverse(); // prefer newer dated folders first
  } catch {
    return [];
  }
}

export function findExeInDir(dir: string, exeName = ENGINE_EXE_NAME, maxDepth = 3): string | null {
  if (!dir || maxDepth < 0 || !fs.existsSync(dir)) return null;
  const direct = path.join(dir, exeName);
  if (isFile(direct)) return direct;

  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return null;
  }
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const hit = findExeInDir(path.join(dir, entry.name), exeName, maxDepth - 1);
    if (hit) return hit;
  }
  return null;
}

export function findEngineCandidates(userDataDir: string, appPath: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];

  const add = (candidate: string | null | undefined) => {
    if (!candidate) return;
    const normalized = path.normalize(candidate);
    const key = process.platform === 'win32' ? normalized.toLowerCase() : normalized;
    if (seen.has(key)) return;
    if (isFile(normalized)) {
      seen.add(key);
      out.push(normalized);
    }
  };

  // 1. Downloaded engine inside userData/engine
  add(findExeInDir(path.join(userDataDir, 'engine'), ENGINE_EXE_NAME, 2));

  // 2. Local ./engine folder next to app / cwd / packaged resources
  const localRoots = [
    path.join(appPath, 'engine'),
    path.join(process.cwd(), 'engine'),
    process.resourcesPath ? path.join(process.resourcesPath, 'engine') : '',
  ].filter(Boolean);
  for (const root of localRoots) {
    add(findExeInDir(root, ENGINE_EXE_NAME, 2));
  }

  // 3. System PATH
  const pathEnv = process.env.PATH || '';
  for (const entry of pathEnv.split(path.delimiter)) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    add(path.join(trimmed, ENGINE_EXE_NAME));
  }

  // 4. Common Windows drive-root folders: X:\realesrgan-ncnn-vulkan-*\realesrgan-ncnn-vulkan.exe
  if (process.platform === 'win32') {
    const folderRe = /^realesrgan-ncnn-vulkan/i;
    for (const drive of ['E:\\', 'D:\\', 'C:\\', 'F:\\']) {
      for (const dir of listDirsMatching(drive, folderRe)) {
        add(path.join(dir, ENGINE_EXE_NAME));
      }
    }
    const downloads = path.join(os.homedir(), 'Downloads');
    for (const dir of listDirsMatching(downloads, folderRe)) {
      add(findExeInDir(dir, ENGINE_EXE_NAME, 1));
    }
  }

  return out;
}

export function detectEngine(userDataDir: string, appPath: string): EngineDetectionResult {
  const candidates = findEngineCandidates(userDataDir, appPath);
  return {
    found: candidates[0] ?? null,
    candidates,
  };
}

function downloadWithRedirects(
  url: string,
  destPath: string,
  onProgress: (received: number, total: number) => void,
  signal: AbortSignal,
  redirects = 0,
): Promise<string> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
      return;
    }
    if (redirects > 8) {
      reject(new Error('Too many redirects while downloading Real-ESRGAN engine'));
      return;
    }

    const req = https.get(
      url,
      { headers: { 'User-Agent': 'XscalaR/1.0 (+https://github.com/susayoh/XscalaR)' } },
      (res) => {
        const status = res.statusCode ?? 0;
        if (status >= 300 && status < 400 && res.headers.location) {
          res.resume();
          const next = new URL(res.headers.location, url).toString();
          downloadWithRedirects(next, destPath, onProgress, signal, redirects + 1).then(resolve, reject);
          return;
        }
        if (status !== 200) {
          res.resume();
          reject(new Error(`Download failed with HTTP ${status}`));
          return;
        }

        const total = Number(res.headers['content-length'] || 0);
        let received = 0;
        fs.mkdirSync(path.dirname(destPath), { recursive: true });
        const out = fs.createWriteStream(destPath);

        const cleanup = () => {
          out.destroy();
          fs.rmSync(destPath, { force: true });
        };

        const onAbort = () => {
          req.destroy();
          cleanup();
          reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
        };
        signal.addEventListener('abort', onAbort, { once: true });

        res.on('data', (chunk: Buffer) => {
          received += chunk.length;
          onProgress(received, total);
        });
        res.on('error', (err) => {
          signal.removeEventListener('abort', onAbort);
          cleanup();
          reject(err);
        });
        out.on('error', (err) => {
          signal.removeEventListener('abort', onAbort);
          cleanup();
          reject(err);
        });
        out.on('finish', () => {
          signal.removeEventListener('abort', onAbort);
          out.close(() => resolve(destPath));
        });
        res.pipe(out);
      },
    );

    req.on('error', (err) => {
      if (signal.aborted) {
        reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
      } else {
        reject(err);
      }
    });
  });
}

function extractArchive(zipPath: string, destDir: string): Promise<void> {
  fs.mkdirSync(destDir, { recursive: true });
  return new Promise((resolve, reject) => {
    if (process.platform === 'win32') {
      const cmd = `$ProgressPreference = 'SilentlyContinue'; Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${destDir.replace(/'/g, "''")}' -Force`;
      execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', cmd], { windowsHide: true }, (err, _stdout, stderr) => {
        if (err) reject(new Error(stderr?.trim() || err.message));
        else resolve();
      });
    } else {
      execFile('unzip', ['-o', '-q', zipPath, '-d', destDir], (err, _stdout, stderr) => {
        if (err) reject(new Error(stderr?.trim() || err.message));
        else resolve();
      });
    }
  });
}

export async function downloadEngine(
  engineDir: string,
  onProgress: (p: EngineDownloadProgress) => void,
  signal: AbortSignal,
): Promise<string> {
  if (process.platform !== 'win32') {
    throw new Error('Automatic engine download is currently provided for Windows releases. Download manually for this OS.');
  }

  const tempZip = path.join(os.tmpdir(), `xscalar-${ENGINE_WINDOWS_ZIP_NAME}`);
  let lastEmit = 0;

  try {
    onProgress({ stage: 'downloading', percent: 0, receivedBytes: 0, totalBytes: 0, message: `Fetching ${ENGINE_RELEASE_TAG}…` });
    await downloadWithRedirects(
      ENGINE_WINDOWS_DOWNLOAD_URL,
      tempZip,
      (received, total) => {
        const now = Date.now();
        if (now - lastEmit < 100 && received < total) return;
        lastEmit = now;
        const percent = total > 0 ? Math.min(99, Math.round((received / total) * 100)) : 0;
        onProgress({
          stage: 'downloading',
          percent,
          receivedBytes: received,
          totalBytes: total,
          message: `Downloading ${ENGINE_WINDOWS_ZIP_NAME}…`,
        });
      },
      signal,
    );

    if (signal.aborted) {
      throw Object.assign(new Error('Download cancelled'), { name: 'AbortError' });
    }

    onProgress({ stage: 'extracting', percent: 99, message: 'Extracting archive into app data…' });
    await extractArchive(tempZip, engineDir);

    const exePath = findExeInDir(engineDir, ENGINE_EXE_NAME, 3);
    if (!exePath) {
      throw new Error(`Archive extracted, but ${ENGINE_EXE_NAME} was not found inside ${engineDir}.`);
    }

    onProgress({ stage: 'done', percent: 100, exePath, message: 'Engine ready.' });
    return exePath;
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      onProgress({ stage: 'cancelled', percent: 0, message: 'Download cancelled.' });
      throw err;
    }
    const msg = err instanceof Error ? err.message : String(err);
    onProgress({ stage: 'error', percent: 0, message: msg });
    throw err;
  } finally {
    fs.rmSync(tempZip, { force: true });
  }
}
