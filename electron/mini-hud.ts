import { BrowserWindow, screen } from 'electron';
import * as path from 'path';

export interface HudProgressState {
  running: boolean;
  paused?: boolean;
  fileName: string;
  jobIndex: number;
  totalJobs: number;
  jobPercent: number;
  overallPercent: number;
  etaSeconds?: number;
  provider?: string;
}

const HUD_WIDTH = 348;
const HUD_HEIGHT = 86;

const HUD_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }
  html, body {
    width: 100%;
    height: 100%;
    background: #181715;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  }
  .card {
    width: 100%;
    height: 100%;
    background: #181715;
    border: 1px solid #3A3630;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    color: #ECEAE4;
    -webkit-app-region: drag;
  }
  .top {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }
  .brand {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #ECEAE4;
    flex-shrink: 0;
  }
  .brand span { color: #D97757; }
  .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #D97757;
    flex-shrink: 0;
  }
  .dot.paused { background: #E5A93C; }
  .count {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: #A6A29A;
    flex-shrink: 0;
  }
  .spacer { flex: 1; }
  .actions {
    display: flex;
    align-items: center;
    gap: 4px;
    -webkit-app-region: no-drag;
  }
  button {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 9.5px;
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid #312F2B;
    background: #22211E;
    color: #ECEAE4;
    cursor: pointer;
    line-height: 1.2;
  }
  button:hover { background: #2C2A26; border-color: #D97757; }
  button.paused { border-color: #E5A93C; color: #E5A93C; }
  button.cancel:hover { border-color: #f43f5e; color: #fda4af; }
  button.close {
    padding: 1px 5px;
    color: #A6A29A;
    border-color: transparent;
    background: transparent;
    font-size: 12px;
  }
  button.close:hover { background: #2C2A26; color: #ECEAE4; border-color: transparent; }
  .mid {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    min-width: 0;
  }
  .file {
    font-size: 11px;
    color: #ECEAE4;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    flex: 1;
    min-width: 0;
  }
  .stats {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px;
    color: #D97757;
    font-weight: 600;
    flex-shrink: 0;
  }
  .bar-track {
    width: 100%;
    height: 6px;
    background: #141311;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid #2A2824;
  }
  .bar-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #C45B3A, #D97757, #E5A93C);
    border-radius: 999px;
  }
  .bar-fill.paused { background: #E5A93C; }
  .sub {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 9.5px;
    color: #8A867E;
  }
</style>
</head>
<body>
  <div class="card">
    <div class="top">
      <span class="dot" id="dot"></span>
      <span class="brand">Xscala<span>R</span></span>
      <span class="count" id="count">1/1</span>
      <span class="spacer"></span>
      <div class="actions">
        <button id="pauseBtn" title="Pause or resume mid-generation">Pause</button>
        <button id="restoreBtn" title="Show XscalaR window">Open</button>
        <button id="cancelBtn" class="cancel" title="Cancel active queue">Cancel</button>
        <button id="closeBtn" class="close" title="Hide floating HUD">×</button>
      </div>
    </div>
    <div class="mid">
      <div class="file" id="file">Upscaling…</div>
      <div class="stats" id="pct">0%</div>
    </div>
    <div class="bar-track">
      <div class="bar-fill" id="bar"></div>
    </div>
    <div class="sub">
      <span id="provider">Working…</span>
      <span id="eta">ETA —</span>
    </div>
  </div>
<script>
  function fmtEta(sec) {
    if (sec == null || !Number.isFinite(sec) || sec < 0) return 'ETA —';
    const t = Math.round(sec);
    if (t < 60) return 'ETA ' + t + 's';
    const m = Math.floor(t / 60);
    const s = t % 60;
    return 'ETA ' + m + 'm ' + String(s).padStart(2, '0') + 's';
  }
  const elDot = document.getElementById('dot');
  const elCount = document.getElementById('count');
  const elFile = document.getElementById('file');
  const elPct = document.getElementById('pct');
  const elBar = document.getElementById('bar');
  const elEta = document.getElementById('eta');
  const elProvider = document.getElementById('provider');
  const elPauseBtn = document.getElementById('pauseBtn');

  elPauseBtn.addEventListener('click', () => window.xscalarHud.togglePause());
  document.getElementById('restoreBtn').addEventListener('click', () => window.xscalarHud.restore());
  document.getElementById('cancelBtn').addEventListener('click', () => window.xscalarHud.cancel());
  document.getElementById('closeBtn').addEventListener('click', () => window.xscalarHud.dismiss());

  window.xscalarHud.onUpdate((s) => {
    if (!s) return;
    const paused = Boolean(s.paused);
    elDot.className = paused ? 'dot paused' : 'dot';
    elBar.className = paused ? 'bar-fill paused' : 'bar-fill';
    elPauseBtn.className = paused ? 'paused' : '';
    elPauseBtn.textContent = paused ? 'Resume' : 'Pause';
    elCount.textContent = s.jobIndex + '/' + s.totalJobs;
    elFile.textContent = s.fileName || 'Upscaling…';
    const overall = Math.max(0, Math.min(100, Math.round(s.overallPercent || 0)));
    const job = Math.max(0, Math.min(100, Math.round(s.jobPercent || 0)));
    elPct.textContent = s.totalJobs > 1 ? job + '% (' + overall + '%)' : job + '%';
    elBar.style.width = Math.max(2, s.totalJobs > 1 ? overall : job) + '%';
    elEta.textContent = paused ? 'Paused' : fmtEta(s.etaSeconds);
    elProvider.textContent = paused ? 'Paused mid-generation' : (s.provider || 'Upscaling…');
  });
</script>
</body>
</html>`;

export class MiniProgressHud {
  private win: BrowserWindow | null = null;
  private lastPosition: { x: number; y: number } | null = null;
  private lastState: HudProgressState | null = null;
  private dismissedForRun = false;

  resetDismiss(): void {
    this.dismissedForRun = false;
  }

  dismissForCurrentRun(): void {
    this.dismissedForRun = true;
    this.hide();
  }

  isVisible(): boolean {
    return Boolean(this.win && !this.win.isDestroyed() && this.win.isVisible());
  }

  private savePosition(): void {
    if (!this.win || this.win.isDestroyed()) return;
    const [px, py] = this.win.getPosition();
    this.lastPosition = { x: px, y: py };
  }

  private ensureWindow(): BrowserWindow {
    if (this.win && !this.win.isDestroyed()) return this.win;

    const area = screen.getPrimaryDisplay().workArea;
    const x = this.lastPosition?.x ?? area.x + area.width - HUD_WIDTH - 16;
    const y = this.lastPosition?.y ?? area.y + area.height - HUD_HEIGHT - 16;

    // Opaque native window + DWM roundedCorners/hasShadow avoids Electron's sluggish
    // per-frame software alpha compositing when dragging transparent windows on Windows.
    this.win = new BrowserWindow({
      width: HUD_WIDTH,
      height: HUD_HEIGHT,
      x,
      y,
      frame: false,
      transparent: false,
      backgroundColor: '#181715',
      hasShadow: true,
      roundedCorners: true,
      resizable: false,
      maximizable: false,
      minimizable: false,
      skipTaskbar: true,
      alwaysOnTop: true,
      focusable: false,
      show: false,
      webPreferences: {
        preload: path.join(__dirname, 'hud-preload.js'),
        contextIsolation: true,
        nodeIntegration: false,
      },
    });
    this.win.setAlwaysOnTop(true, 'floating');
    this.win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

    // 'moved' fires once after drag completes instead of every pixel during drag
    this.win.on('moved', () => this.savePosition());

    this.win.on('closed', () => {
      this.win = null;
    });

    const pushLastState = () => {
      if (this.lastState && this.win && !this.win.isDestroyed()) {
        this.win.webContents.send('hud:update', this.lastState);
      }
    };
    this.win.webContents.on('dom-ready', pushLastState);
    this.win.webContents.on('did-finish-load', pushLastState);

    void this.win.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(HUD_HTML)}`);
    return this.win;
  }

  update(state: HudProgressState, shouldShow: boolean): void {
    this.lastState = state;
    if (!state.running || !shouldShow || this.dismissedForRun) {
      this.hide();
      return;
    }
    const w = this.ensureWindow();
    if (!w.isVisible()) {
      w.showInactive();
    }
    if (!w.webContents.isLoading()) {
      w.webContents.send('hud:update', state);
    }
  }

  showIfRunning(enabled: boolean): void {
    if (!enabled || this.dismissedForRun || !this.lastState?.running) {
      this.hide();
      return;
    }
    const w = this.ensureWindow();
    if (!w.isVisible()) {
      w.showInactive();
    }
    if (!w.webContents.isLoading()) {
      w.webContents.send('hud:update', this.lastState);
    }
  }

  hide(): void {
    if (this.win && !this.win.isDestroyed() && this.win.isVisible()) {
      this.savePosition();
      this.win.hide();
    }
  }

  destroy(): void {
    if (this.win && !this.win.isDestroyed()) {
      this.win.destroy();
    }
    this.win = null;
  }
}
