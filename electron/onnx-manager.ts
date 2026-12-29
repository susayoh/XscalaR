import * as crypto from 'crypto';
import * as fs from 'fs';
import * as https from 'https';
import * as http from 'http';
import * as path from 'path';
import { listAllModels, ModelSpec, ONNX_MODELS, resolveModel } from '../src/lib/models';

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

const VERIFIED_FILE = '.verified.json';

function readVerifiedMap(modelsDir: string): Record<string, { sha256: string; bytes: number }> {
  try {
    const p = path.join(modelsDir, VERIFIED_FILE);
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

function writeVerifiedMap(modelsDir: string, map: Record<string, { sha256: string; bytes: number }>) {
  fs.mkdirSync(modelsDir, { recursive: true });
  fs.writeFileSync(path.join(modelsDir, VERIFIED_FILE), JSON.stringify(map, null, 2), 'utf8');
}

export function getOnnxModelFilePath(spec: ModelSpec, modelsDir: string): string {
  if (spec.isCustom && spec.customPath && fs.existsSync(spec.customPath)) {
    return spec.customPath;
  }
  const fileName = spec.fileName || `${spec.id}.onnx`;
  return path.join(modelsDir, fileName);
}

export function computeFileSha256(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const rs = fs.createReadStream(filePath);
    rs.on('data', (chunk) => hash.update(chunk));
    rs.on('error', reject);
    rs.on('end', () => resolve(hash.digest('hex').toLowerCase()));
  });
}

export function listDownloadedOnnxModels(modelsDir: string, customModels: ModelSpec[] = []): OnnxModelStatus[] {
  const verified = readVerifiedMap(modelsDir);
  const onnxSpecs = listAllModels(customModels).filter((m) => m.engine === 'onnx');
  return onnxSpecs.map((spec) => {
    const filePath = getOnnxModelFilePath(spec, modelsDir);
    let downloaded = false;
    let bytes = 0;
    try {
      const st = fs.statSync(filePath);
      if (st.isFile() && st.size > 0) {
        downloaded = true;
        bytes = st.size;
      }
    } catch {
      downloaded = false;
    }
    const v = verified[spec.id];
    const sha256Verified = Boolean(
      downloaded &&
        v &&
        v.bytes === bytes &&
        (!spec.sha256 || v.sha256.toLowerCase() === spec.sha256.toLowerCase()),
    );
    return {
      id: spec.id,
      displayName: spec.displayName,
      fileName: spec.fileName || path.basename(filePath),
      filePath,
      downloaded,
      bytes,
      expectedBytes: spec.expectedBytes,
      sha256: spec.sha256,
      sha256Verified,
      isCustom: Boolean(spec.isCustom),
    };
  });
}

function requestWithRedirects(
  url: string,
  headers: Record<string, string>,
  signal: AbortSignal,
  redirects = 0,
): Promise<{ res: http.IncomingMessage; finalUrl: string }> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
      return;
    }
    if (redirects > 10) {
      reject(new Error('Too many redirects while downloading ONNX model'));
      return;
    }
    const client = url.startsWith('https:') ? https : http;
    const req = client.get(url, { headers: { 'User-Agent': 'XscalaR/1.0 (+https://github.com/susayoh/XscalaR)', ...headers } }, (res) => {
      const status = res.statusCode ?? 0;
      if (status >= 300 && status < 400 && res.headers.location) {
        res.resume();
        const nextUrl = new URL(res.headers.location, url).toString();
        requestWithRedirects(nextUrl, headers, signal, redirects + 1).then(resolve, reject);
        return;
      }
      resolve({ res, finalUrl: url });
    });
    const onAbort = () => {
      req.destroy();
      reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    req.on('close', () => signal.removeEventListener('abort', onAbort));
    req.on('error', (err) => {
      signal.removeEventListener('abort', onAbort);
      if (signal.aborted) {
        reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' }));
      } else {
        reject(err);
      }
    });
  });
}

export async function downloadOnnxModel(
  spec: ModelSpec,
  modelsDir: string,
  onProgress: (p: OnnxDownloadProgress) => void,
  signal: AbortSignal,
): Promise<string> {
  if (!spec.downloadUrl) {
    throw new Error(`Model ${spec.id} has no download URL.`);
  }
  fs.mkdirSync(modelsDir, { recursive: true });
  const destPath = getOnnxModelFilePath(spec, modelsDir);
  const partPath = `${destPath}.part`;

  let existingBytes = 0;
  if (fs.existsSync(partPath)) {
    try {
      existingBytes = fs.statSync(partPath).size;
      if (spec.expectedBytes && existingBytes > spec.expectedBytes) {
        fs.rmSync(partPath, { force: true });
        existingBytes = 0;
      }
    } catch {
      existingBytes = 0;
    }
  }

  try {
    const reqHeaders: Record<string, string> = {};
    if (existingBytes > 0) {
      reqHeaders.Range = `bytes=${existingBytes}-`;
    }
    onProgress({
      modelId: spec.id,
      stage: 'downloading',
      percent: spec.expectedBytes && existingBytes > 0 ? Math.min(99, Math.round((existingBytes / spec.expectedBytes) * 100)) : 0,
      receivedBytes: existingBytes,
      totalBytes: spec.expectedBytes || 0,
      resumedBytes: existingBytes,
      message: existingBytes > 0 ? `Resuming ${spec.displayName}…` : `Downloading ${spec.displayName}…`,
    });

    const { res } = await requestWithRedirects(spec.downloadUrl, reqHeaders, signal);
    const status = res.statusCode ?? 0;

    // 416 = range not satisfiable (maybe file already complete); restart cleanly
    if (status === 416) {
      res.resume();
      fs.rmSync(partPath, { force: true });
      return downloadOnnxModel(spec, modelsDir, onProgress, signal);
    }

    const isResumed = status === 206 && existingBytes > 0;
    if (status !== 200 && status !== 206) {
      res.resume();
      throw new Error(`Download failed with HTTP ${status} for ${spec.displayName}`);
    }

    if (!isResumed && existingBytes > 0) {
      existingBytes = 0;
    }

    const contentLength = Number(res.headers['content-length'] || 0);
    const totalBytes = isResumed
      ? existingBytes + contentLength
      : contentLength || spec.expectedBytes || 0;
    let received = existingBytes;
    let lastEmit = 0;

    await new Promise<void>((resolve, reject) => {
      const ws = fs.createWriteStream(partPath, { flags: isResumed ? 'a' : 'w' });
      const onAbort = () => {
        res.destroy();
        ws.end(() => reject(Object.assign(new Error('Download cancelled'), { name: 'AbortError' })));
      };
      signal.addEventListener('abort', onAbort, { once: true });

      res.on('data', (chunk: Buffer) => {
        received += chunk.length;
        const now = Date.now();
        if (now - lastEmit < 120 && received < totalBytes) return;
        lastEmit = now;
        const pct = totalBytes > 0 ? Math.min(98, Math.round((received / totalBytes) * 100)) : 0;
        onProgress({
          modelId: spec.id,
          stage: 'downloading',
          percent: pct,
          receivedBytes: received,
          totalBytes,
          resumedBytes: isResumed ? existingBytes : 0,
          message: `Downloading ${spec.displayName}…`,
        });
      });
      res.on('error', (err) => {
        signal.removeEventListener('abort', onAbort);
        ws.end(() => reject(err));
      });
      ws.on('error', (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      });
      ws.on('finish', () => {
        signal.removeEventListener('abort', onAbort);
        resolve();
      });
      res.pipe(ws);
    });

    if (signal.aborted) {
      throw Object.assign(new Error('Download cancelled'), { name: 'AbortError' });
    }

    // Verify expected byte size (if specified)
    const actualSize = fs.statSync(partPath).size;
    if (spec.expectedBytes && actualSize !== spec.expectedBytes) {
      fs.rmSync(partPath, { force: true });
      throw new Error(
        `Size mismatch for ${spec.displayName}: got ${actualSize} bytes, expected ${spec.expectedBytes} bytes`,
      );
    }

    // Verify SHA-256 checksum (if specified)
    onProgress({
      modelId: spec.id,
      stage: 'verifying',
      percent: 99,
      receivedBytes: actualSize,
      totalBytes: actualSize,
      message: spec.sha256 ? 'Verifying SHA-256 checksum…' : 'Finalizing model file…',
    });
    const actualSha = await computeFileSha256(partPath);
    if (spec.sha256 && actualSha.toLowerCase() !== spec.sha256.toLowerCase()) {
      fs.rmSync(partPath, { force: true });
      throw new Error(
        `SHA-256 mismatch for ${spec.displayName}: expected ${spec.sha256.slice(0, 12)}…, got ${actualSha.slice(0, 12)}…`,
      );
    }

    fs.renameSync(partPath, destPath);
    const verified = readVerifiedMap(modelsDir);
    verified[spec.id] = { sha256: actualSha, bytes: actualSize };
    writeVerifiedMap(modelsDir, verified);

    onProgress({
      modelId: spec.id,
      stage: 'done',
      percent: 100,
      receivedBytes: actualSize,
      totalBytes: actualSize,
      filePath: destPath,
      message: `${spec.displayName} ready.`,
    });
    return destPath;
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      // Preserve .part file on cancel so user can resume later!
      onProgress({
        modelId: spec.id,
        stage: 'cancelled',
        percent: 0,
        message: 'Download paused (partial file kept for resume).',
      });
      throw err;
    }
    const msg = err instanceof Error ? err.message : String(err);
    onProgress({
      modelId: spec.id,
      stage: 'error',
      percent: 0,
      message: msg,
    });
    throw err;
  }
}

export function deleteOnnxModel(modelId: string, modelsDir: string, customModels: ModelSpec[] = []): boolean {
  const spec = resolveModel(modelId, customModels);
  if (!spec || spec.engine !== 'onnx') return false;
  const resolvedModelsDir = path.resolve(modelsDir);
  const filePath = path.resolve(getOnnxModelFilePath(spec, modelsDir));
  const partPath = `${filePath}.part`;

  // Safety guard: never delete outside userData/models/onnx
  if (!filePath.toLowerCase().startsWith(resolvedModelsDir.toLowerCase() + path.sep)) {
    throw new Error('Refusing to delete file outside models/onnx directory.');
  }

  fs.rmSync(filePath, { force: true });
  fs.rmSync(partPath, { force: true });
  const verified = readVerifiedMap(modelsDir);
  delete verified[modelId];
  writeVerifiedMap(modelsDir, verified);
  return true;
}

export async function importCustomOnnxModel(
  srcPath: string,
  scale: 2 | 3 | 4,
  displayName: string,
  modelsDir: string,
): Promise<ModelSpec> {
  if (!fs.existsSync(srcPath)) {
    throw new Error(`Model file not found: ${srcPath}`);
  }
  fs.mkdirSync(modelsDir, { recursive: true });
  const origBase = path.basename(srcPath);
  const cleanName = origBase.replace(/[^a-zA-Z0-9._-]/g, '_');
  const destName = cleanName.toLowerCase().endsWith('.onnx') ? cleanName : `${cleanName}.onnx`;
  const destPath = path.join(modelsDir, destName);
  if (path.resolve(srcPath).toLowerCase() !== path.resolve(destPath).toLowerCase()) {
    fs.copyFileSync(srcPath, destPath);
  }
  const bytes = fs.statSync(destPath).size;
  const sha256 = await computeFileSha256(destPath);
  const idBase = destName.replace(/\.onnx$/i, '');
  const id = `custom-${idBase}`;
  const verified = readVerifiedMap(modelsDir);
  verified[id] = { sha256, bytes };
  writeVerifiedMap(modelsDir, verified);

  return {
    id,
    displayName: displayName.trim() || idBase,
    engine: 'onnx',
    scale,
    architecture: 'Custom ONNX',
    license: 'User-provided',
    description: `Custom ONNX model imported from ${origBase}`,
    precision: /fp16/i.test(origBase) ? 'fp16' : 'fp32',
    fileName: destName,
    expectedBytes: bytes,
    sha256,
    isCustom: true,
    customPath: destPath,
  };
}

export function isBuiltinOnnxModel(modelId: string): boolean {
  return ONNX_MODELS.some((m) => m.id === modelId);
}

export function listModelsBySpecs(specs: readonly ModelSpec[], modelsDir: string): OnnxModelStatus[] {
  const verified = readVerifiedMap(modelsDir);
  return specs.map((spec) => {
    const filePath = getOnnxModelFilePath(spec, modelsDir);
    let downloaded = false;
    let bytes = 0;
    try {
      const st = fs.statSync(filePath);
      if (st.isFile() && st.size > 0) {
        downloaded = true;
        bytes = st.size;
      }
    } catch {
      downloaded = false;
    }
    const v = verified[spec.id];
    const sha256Verified = Boolean(
      downloaded &&
        v &&
        v.bytes === bytes &&
        (!spec.sha256 || v.sha256.toLowerCase() === spec.sha256.toLowerCase()),
    );
    return {
      id: spec.id,
      displayName: spec.displayName,
      fileName: spec.fileName || path.basename(filePath),
      filePath,
      downloaded,
      bytes,
      expectedBytes: spec.expectedBytes,
      sha256: spec.sha256,
      sha256Verified,
      isCustom: false,
    };
  });
}

export function deleteModelBySpec(spec: ModelSpec, modelsDir: string): boolean {
  const resolvedModelsDir = path.resolve(modelsDir);
  const filePath = path.resolve(getOnnxModelFilePath(spec, modelsDir));
  const partPath = `${filePath}.part`;
  if (!filePath.toLowerCase().startsWith(resolvedModelsDir.toLowerCase() + path.sep)) {
    throw new Error('Refusing to delete file outside models directory.');
  }
  fs.rmSync(filePath, { force: true });
  fs.rmSync(partPath, { force: true });
  const verified = readVerifiedMap(modelsDir);
  delete verified[spec.id];
  writeVerifiedMap(modelsDir, verified);
  return true;
}
