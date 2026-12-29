#!/usr/bin/env node
/**
 * Ensures the Electron binary is extracted into node_modules/electron/dist
 * and node_modules/electron/path.txt is present.
 *
 * Useful on Windows when npm install-scripts are blocked or skipped.
 * Checks the local Electron download cache first before fetching from GitHub.
 */

const { execFileSync } = require('child_process');
const fs = require('fs');
const https = require('https');
const os = require('os');
const path = require('path');

if (process.env.ELECTRON_SKIP_BINARY_DOWNLOAD === '1' || process.env.ELECTRON_SKIP_BINARY_DOWNLOAD === 'true') {
  console.log('[ensure-electron] Skipping binary check (ELECTRON_SKIP_BINARY_DOWNLOAD set).');
  process.exit(0);
}

const projectRoot = path.resolve(__dirname, '..');
const electronDir = path.join(projectRoot, 'node_modules', 'electron');
const electronPkgPath = path.join(electronDir, 'package.json');

if (!fs.existsSync(electronPkgPath)) {
  console.log('[ensure-electron] node_modules/electron not found; skipping.');
  process.exit(0);
}

const { version } = JSON.parse(fs.readFileSync(electronPkgPath, 'utf8'));
const platform = process.env.npm_config_platform || process.platform;
const arch = process.env.npm_config_arch || process.arch;

function getPlatformExecutable(plat) {
  if (plat === 'win32') return 'electron.exe';
  if (plat === 'darwin' || plat === 'mas') return 'Electron.app/Contents/MacOS/Electron';
  return 'electron';
}

const platformExe = getPlatformExecutable(platform);
const distDir = path.join(electronDir, 'dist');
const exePath = path.join(distDir, platformExe);
const pathTxt = path.join(electronDir, 'path.txt');

function isInstalled() {
  if (!fs.existsSync(exePath)) return false;
  try {
    const installedVersion = fs.readFileSync(path.join(distDir, 'version'), 'utf8').trim().replace(/^v/, '');
    const recordedPath = fs.readFileSync(pathTxt, 'utf8').trim();
    return installedVersion === version && recordedPath === platformExe;
  } catch {
    return false;
  }
}

if (isInstalled()) {
  process.exit(0);
}

const zipName = `electron-v${version}-${platform}-${arch}.zip`;

function findFilesByName(dir, targetName, maxDepth = 3) {
  const hits = [];
  if (!dir || maxDepth < 0 || !fs.existsSync(dir)) return hits;
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return hits;
  }
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === targetName) {
      hits.push(full);
    } else if (entry.isDirectory()) {
      hits.push(...findFilesByName(full, targetName, maxDepth - 1));
    }
  }
  return hits;
}

function findCachedZip() {
  const cacheDirs = [
    process.env.electron_config_cache,
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'electron', 'Cache') : null,
    path.join(os.homedir(), 'AppData', 'Local', 'electron', 'Cache'),
    process.env.XDG_CACHE_HOME ? path.join(process.env.XDG_CACHE_HOME, 'electron') : null,
    path.join(os.homedir(), '.cache', 'electron'),
    path.join(os.homedir(), 'Library', 'Caches', 'electron'),
  ].filter(Boolean);

  for (const dir of cacheDirs) {
    const matches = findFilesByName(dir, zipName, 3);
    if (matches.length > 0) return matches[0];
  }
  return null;
}

function downloadFile(url, dest, redirects = 0) {
  return new Promise((resolve, reject) => {
    if (redirects > 8) {
      reject(new Error('Too many redirects while downloading Electron archive'));
      return;
    }
    const req = https.get(
      url,
      { headers: { 'User-Agent': 'xscalar-ensure-electron/1.0' } },
      (res) => {
        if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
          res.resume();
          const next = new URL(res.headers.location, url).toString();
          downloadFile(next, dest, redirects + 1).then(resolve, reject);
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`HTTP ${res.statusCode} downloading ${url}`));
          return;
        }
        const total = Number(res.headers['content-length'] || 0);
        let received = 0;
        let lastPct = -1;
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        const out = fs.createWriteStream(dest);
        res.on('data', (chunk) => {
          received += chunk.length;
          if (total > 0) {
            const pct = Math.floor((received / total) * 10) * 10;
            if (pct !== lastPct) {
              lastPct = pct;
              console.log(`[ensure-electron] Downloading ${zipName}: ${pct}%`);
            }
          }
        });
        res.pipe(out);
        out.on('finish', () => out.close(() => resolve(dest)));
        out.on('error', (err) => {
          fs.rmSync(dest, { force: true });
          reject(err);
        });
      }
    );
    req.on('error', reject);
  });
}

async function extractZip(zipPath, targetDir) {
  fs.mkdirSync(targetDir, { recursive: true });
  if (process.platform === 'win32') {
    execFileSync(
      'powershell.exe',
      [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        `$ProgressPreference = 'SilentlyContinue'; Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${targetDir.replace(/'/g, "''")}' -Force`,
      ],
      { stdio: 'inherit' }
    );
  } else {
    execFileSync('unzip', ['-o', '-q', zipPath, '-d', targetDir], { stdio: 'inherit' });
  }
}

async function main() {
  console.log(`[ensure-electron] Electron ${version} binary missing (${exePath}).`);
  let zipPath = findCachedZip();
  let tempZip = null;

  if (zipPath) {
    console.log(`[ensure-electron] Using cached archive: ${zipPath}`);
  } else {
    const url = `https://github.com/electron/electron/releases/download/v${version}/${zipName}`;
    tempZip = path.join(os.tmpdir(), zipName);
    console.log(`[ensure-electron] Downloading from ${url}`);
    zipPath = await downloadFile(url, tempZip);
  }

  console.log(`[ensure-electron] Extracting to ${distDir}...`);
  await extractZip(zipPath, distDir);

  const srcDts = path.join(distDir, 'electron.d.ts');
  const dstDts = path.join(electronDir, 'electron.d.ts');
  if (fs.existsSync(srcDts)) {
    try {
      fs.renameSync(srcDts, dstDts);
    } catch {
      fs.copyFileSync(srcDts, dstDts);
      fs.rmSync(srcDts, { force: true });
    }
  }

  fs.writeFileSync(pathTxt, platformExe, 'utf8');

  if (tempZip) {
    fs.rmSync(tempZip, { force: true });
  }

  if (!fs.existsSync(exePath)) {
    throw new Error(`Extraction finished, but ${exePath} is still missing.`);
  }
  console.log(`[ensure-electron] Ready: ${exePath}`);
}

main().catch((err) => {
  console.error(`[ensure-electron] Failed: ${err.message}`);
  console.error('[ensure-electron] Manual fix: download the Electron zip from https://github.com/electron/electron/releases,');
  console.error(`[ensure-electron] extract it into ${distDir}, and write "${platformExe}" to ${pathTxt}.`);
  // Do not fail hard if offline during automated install — exit code 1 informs user.
  process.exit(1);
});
