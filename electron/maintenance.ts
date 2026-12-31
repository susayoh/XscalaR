import * as fs from 'fs';
import * as path from 'path';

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

export function isXscalarTempName(name: string): boolean {
  return /^xscalar-/i.test(name);
}

export function dirSizeRecursive(targetPath: string): DiskCategoryStat {
  let bytes = 0;
  let fileCount = 0;
  try {
    const st = fs.lstatSync(targetPath);
    if (st.isSymbolicLink()) return { bytes: 0, fileCount: 0 };
    if (st.isFile()) return { bytes: st.size, fileCount: 1 };
    if (!st.isDirectory()) return { bytes: 0, fileCount: 0 };
  } catch {
    return { bytes: 0, fileCount: 0 };
  }

  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(targetPath, { withFileTypes: true });
  } catch {
    return { bytes: 0, fileCount: 0 };
  }

  for (const entry of entries) {
    if (entry.isSymbolicLink()) continue;
    const full = path.join(targetPath, entry.name);
    if (entry.isDirectory()) {
      const sub = dirSizeRecursive(full);
      bytes += sub.bytes;
      fileCount += sub.fileCount;
    } else if (entry.isFile()) {
      try {
        bytes += fs.statSync(full).size;
        fileCount += 1;
      } catch {
        // skip unreadable file
      }
    }
  }
  return { bytes, fileCount };
}

export function measureTempUsage(tempDir: string): DiskCategoryStat {
  let bytes = 0;
  let fileCount = 0;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(tempDir, { withFileTypes: true });
  } catch {
    return { bytes: 0, fileCount: 0 };
  }
  for (const entry of entries) {
    if (!isXscalarTempName(entry.name)) continue;
    const stat = dirSizeRecursive(path.join(tempDir, entry.name));
    bytes += stat.bytes;
    fileCount += stat.fileCount;
  }
  return { bytes, fileCount };
}

export function measureDiskUsage(params: {
  userDataDir: string;
  tempDir: string;
}): DiskUsageReport {
  const engine = dirSizeRecursive(path.join(params.userDataDir, 'engine'));
  const onnxModels = dirSizeRecursive(path.join(params.userDataDir, 'models', 'onnx'));
  const faceModels = dirSizeRecursive(path.join(params.userDataDir, 'models', 'face'));
  const pasted = dirSizeRecursive(path.join(params.userDataDir, 'pasted'));
  const thumbs = dirSizeRecursive(path.join(params.userDataDir, 'thumbs'));
  const temp = measureTempUsage(params.tempDir);
  return {
    engine,
    onnxModels,
    faceModels,
    pasted,
    thumbs,
    temp,
    totalBytes: engine.bytes + onnxModels.bytes + faceModels.bytes + pasted.bytes + thumbs.bytes + temp.bytes,
  };
}

export function cleanupTempFiles(params: {
  tempDir: string;
  userDataDir: string;
  protectedPaths?: readonly string[];
}): { freedBytes: number; removedEntries: number; skippedProtected: number; usage: DiskUsageReport } {
  let freedBytes = 0;
  let removedEntries = 0;
  let skippedProtected = 0;

  const protectedSet = new Set(
    (params.protectedPaths || [])
      .filter(Boolean)
      .map((p) => path.resolve(p).toLowerCase()),
  );

  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(params.tempDir, { withFileTypes: true });
  } catch {
    entries = [];
  }

  for (const entry of entries) {
    if (!isXscalarTempName(entry.name)) continue;
    const full = path.join(params.tempDir, entry.name);
    const resolvedLower = path.resolve(full).toLowerCase();
    if (protectedSet.has(resolvedLower)) {
      skippedProtected += 1;
      continue;
    }
    const stat = dirSizeRecursive(full);
    try {
      fs.rmSync(full, { recursive: true, force: true });
      freedBytes += stat.bytes;
      removedEntries += 1;
    } catch {
      // skip locked temp files
    }
  }

  const usage = measureDiskUsage({
    userDataDir: params.userDataDir,
    tempDir: params.tempDir,
  });
  return { freedBytes, removedEntries, skippedProtected, usage };
}
