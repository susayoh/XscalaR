import * as crypto from 'crypto';
import * as fs from 'fs';
import * as path from 'path';

// eslint-disable-next-line @typescript-eslint/no-var-requires
const sharp = require('sharp');
// Release file handles immediately on Windows so Clear thumbs and deletes always succeed
sharp.cache(false);

const THUMB_SIZE = 96;
const inFlight = new Map<string, Promise<string | null>>();

export function getThumbCacheDir(userDataDir: string): string {
  return path.join(userDataDir, 'thumbs');
}

export function thumbCacheKey(filePath: string, size: number, mtimeMs: number): string {
  return crypto
    .createHash('sha1')
    .update(`${filePath}|${size}|${Math.floor(mtimeMs)}|v1`)
    .digest('hex');
}

/**
 * Generates (or reuses) a tiny 96x96 WebP thumbnail on disk under userData/thumbs.
 * Keeps queue scrolling and 100+ photo drops instant with minimal RAM usage.
 */
export async function getOrCreateThumbnailPath(
  filePath: string,
  userDataDir: string,
): Promise<string | null> {
  let st: fs.Stats;
  try {
    st = fs.statSync(filePath);
    if (!st.isFile()) return null;
  } catch {
    return null;
  }

  const key = thumbCacheKey(filePath, st.size, st.mtimeMs);
  const dir = getThumbCacheDir(userDataDir);
  const dest = path.join(dir, `${key}.webp`);
  if (fs.existsSync(dest)) return dest;

  const existing = inFlight.get(key);
  if (existing) return existing;

  const task = (async (): Promise<string | null> => {
    try {
      fs.mkdirSync(dir, { recursive: true });
      const tmp = `${dest}.${process.pid}.${Date.now()}.tmp`;
      await sharp(filePath, { limitInputPixels: false })
        .rotate()
        .resize(THUMB_SIZE, THUMB_SIZE, { fit: 'cover', position: 'attention' })
        .webp({ quality: 78 })
        .toFile(tmp);
      try {
        fs.renameSync(tmp, dest);
      } catch {
        // Another call won the race
        if (fs.existsSync(tmp)) fs.rmSync(tmp, { force: true });
      }
      return fs.existsSync(dest) ? dest : null;
    } catch {
      return null;
    } finally {
      inFlight.delete(key);
    }
  })();

  inFlight.set(key, task);
  return task;
}

export function clearThumbCache(userDataDir: string): { removed: number; freedBytes: number } {
  const dir = getThumbCacheDir(userDataDir);
  if (!fs.existsSync(dir)) return { removed: 0, freedBytes: 0 };
  let removed = 0;
  let freedBytes = 0;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const full = path.join(dir, entry.name);
    try {
      freedBytes += fs.statSync(full).size;
      fs.rmSync(full, { force: true });
      removed++;
    } catch {
      // skip locked
    }
  }
  return { removed, freedBytes };
}
