import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  clampJpgQuality,
  DEFAULT_SETTINGS,
  effectiveScale,
  formatBytes,
  formatOutputName,
  normalizeThreads,
  outputPath,
  removeCompleted,
  reorderItems,
} from './lib/engine';
import type { Format, HistoryEntry, Settings } from './lib/engine';
import {
  engineForModel,
  NCNN_MODELS,
  ONNX_MODELS,
  ONNX_OVERLAP_OPTIONS,
  ONNX_PRESETS,
  ONNX_TILE_OPTIONS,
  resolveModel,
} from './lib/models';
import type { OnnxProvider } from './lib/models';
import type { EngineDownloadProgress, OnnxDownloadProgress, OnnxModelStatus } from './vite-env';
import { CompareViewer } from './components/CompareViewer';
import { QueueSidebar } from './components/QueueSidebar';
import type { QueueItem } from './components/QueueSidebar';
import { SettingsModal } from './components/SettingsModal';

const bridge = () => window.xscalar;

const btn =
  'inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const labelCls = 'text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold';
const fieldCls =
  'w-full px-2 py-1.5 text-xs font-mono text-[#ECEAE4] bg-[#141311] border border-[#2A2824] rounded-md';

function basename(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

export default function App() {
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [items, setItems] = useState<QueueItem[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [engineExists, setEngineExists] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<EngineDownloadProgress | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [onnxModels, setOnnxModels] = useState<OnnxModelStatus[]>([]);
  const [installedNcnnIds, setInstalledNcnnIds] = useState<string[] | null>(null);
  const [onnxDownload, setOnnxDownload] = useState<OnnxDownloadProgress | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const hydratedQueueRef = useRef(false);
  const activeRunMetaRef = useRef<{ ids: string[]; model: string; scale: 2 | 3 | 4; format: Format; nameTemplate: string } | null>(null);
  const persistTimerRef = useRef<number | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const logEndRef = useRef<HTMLDivElement>(null);

  const showNotice = useCallback((msg: string) => {
    setNotice(msg);
    if (noticeTimerRef.current) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => setNotice(null), 3200);
  }, []);

  const refreshEngineExists = useCallback(async (exePath: string) => {
    const b = bridge();
    if (!b || !exePath) {
      setEngineExists(false);
      setInstalledNcnnIds(null);
      return false;
    }
    const ok = await b.fileExists(exePath);
    setEngineExists(ok);
    if (ok && b.listNcnnModels) {
      void b.listNcnnModels(exePath).then(setInstalledNcnnIds);
    } else {
      setInstalledNcnnIds(null);
    }
    return ok;
  }, []);

  const loadImageUrl = useCallback(async (filePath: string): Promise<string | null> => {
    const b = bridge();
    if (!b) return null;
    if (b.mediaUrl) {
      const m = await b.mediaUrl(filePath);
      if (m) return m;
    }
    return b.dataUrl(filePath);
  }, []);

  const hydrateItemAssets = useCallback(async (list: QueueItem[]) => {
    const b = bridge();
    if (!b) return;
    for (const item of list) {
      const [inStat, thumb, outExists] = await Promise.all([
        b.stat(item.input),
        loadImageUrl(item.input),
        item.status === 'done' || item.status === 'skipped' ? b.fileExists(item.output) : Promise.resolve(false),
      ]);
      let outStat = item.outStat;
      let outThumb: string | undefined;
      if (outExists) {
        [outStat, outThumb] = await Promise.all([
          b.stat(item.output),
          loadImageUrl(item.output).then((u) => u || undefined),
        ]);
      }
      setItems((prev) =>
        prev.map((x) =>
          x.id === item.id
            ? {
                ...x,
                inStat: inStat.width ? inStat : x.inStat,
                thumb: thumb || x.thumb,
                outStat: outStat || x.outStat,
                outThumb: outThumb || x.outThumb,
              }
            : x,
        ),
      );
    }
  }, [loadImageUrl]);

  // Load settings, history, persisted queue, and subscribe to IPC events
  useEffect(() => {
    const b = bridge();
    if (!b) {
      setLog(['Electron bridge unavailable — launch via npm start.']);
      return;
    }

    void b.getSettings().then((s) => {
      setSettings(s);
      void refreshEngineExists(s.exePath);
      if (s.exePath) {
        setLog((l) => [...l, `Engine ready: ${basename(s.exePath)}`]);
      }
    });
    void b.getHistory().then(setHistory);
    if (b.listOnnxModels) void b.listOnnxModels().then(setOnnxModels);
    void b.getQueue().then((restored) => {
      hydratedQueueRef.current = true;
      if (restored.length) {
        setItems(restored);
        setSelected(restored[0].id);
        void hydrateItemAssets(restored);
      }
    });

    const offLog = b.onLog((line) => {
      if (!line) return;
      setLog((l) => [...l.slice(-300), line]);
    });

    const offJobStatus = b.onJobStatus((s) => {
      setItems((prev) =>
        prev.map((it) =>
          it.id === s.id
            ? {
                ...it,
                status: s.status,
                error: s.error,
                progress: s.progress ?? (s.status === 'done' || s.status === 'skipped' ? 100 : undefined),
                etaSeconds: s.etaSeconds,
                elapsedMs: s.elapsedMs ?? it.elapsedMs,
                outStat: s.outputStat || it.outStat,
                resumeDir: s.status === 'done' || s.status === 'skipped' ? undefined : (s.resumeDir ?? it.resumeDir),
                failedTileIndex: s.status === 'done' || s.status === 'skipped' ? undefined : (s.failedTileIndex ?? it.failedTileIndex),
                flaggedTiles: s.flaggedTiles ?? it.flaggedTiles,
                rerunTiles: s.rerunTiles ?? it.rerunTiles,
                usedTileSize: s.usedTileSize ?? it.usedTileSize,
                engine: s.engine ?? it.engine,
                provider: s.provider ?? it.provider,
              }
            : it,
        ),
      );
      if (s.status === 'done' || s.status === 'skipped') {
        const it = itemsRef.current.find((x) => x.id === s.id);
        if (it) {
          void loadImageUrl(it.output).then((u) => {
            if (!u) return;
            setItems((prev) => prev.map((x) => (x.id === s.id ? { ...x, outThumb: u } : x)));
          });
        }
      }
    });

    const offSettingsUpdated = b.onSettingsUpdated ? b.onSettingsUpdated((next) => setSettings(next)) : () => {};

    const offQueueDone = b.onQueueDone(() => {
      setRunning(false);
      const runMeta = activeRunMetaRef.current;
      activeRunMetaRef.current = null;
      if (runMeta) {
        const latest = itemsRef.current.filter((i) => runMeta.ids.includes(i.id));
        const completed = latest.filter((i) => i.status === 'done').length;
        const skipped = latest.filter((i) => i.status === 'skipped').length;
        const failed = latest.filter((i) => i.status === 'error').length;
        const entry: HistoryEntry = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          at: new Date().toISOString(),
          count: latest.length,
          completed,
          skipped,
          failed,
          model: runMeta.model,
          scale: runMeta.scale,
          format: runMeta.format,
          nameTemplate: runMeta.nameTemplate,
          items: latest.map((i) => ({
            input: i.input,
            output: i.output,
            status: i.status,
            inStat: i.inStat,
            outStat: i.outStat,
          })),
        };
        void b.addHistory(entry).then(setHistory);
        showNotice(`Queue finished: ${completed} done${skipped ? `, ${skipped} skipped` : ''}${failed ? `, ${failed} failed` : ''}`);
      }
    });

    const offDownload = b.onEngineDownloadProgress((p) => {
      setDownloadProgress(p);
      if (p.stage === 'done' || p.stage === 'error' || p.stage === 'cancelled') {
        setDownloading(false);
      }
    });

    const offOnnxDownload = b.onOnnxDownloadProgress
      ? b.onOnnxDownloadProgress((p) => {
          setOnnxDownload(p);
          if (p.stage === 'done' && b.listOnnxModels) {
            void b.listOnnxModels().then(setOnnxModels);
          }
        })
      : () => {};

    return () => {
      offLog();
      offJobStatus();
      offSettingsUpdated();
      offQueueDone();
      offDownload();
      offOnnxDownload();
    };
  }, [hydrateItemAssets, loadImageUrl, refreshEngineExists, showNotice]);

  // Persist queue to userData (debounced so frequent progress ticks don't thrash disk)
  useEffect(() => {
    const b = bridge();
    if (!b || !hydratedQueueRef.current) return;
    if (persistTimerRef.current) window.clearTimeout(persistTimerRef.current);
    persistTimerRef.current = window.setTimeout(() => {
      void b.setQueue(items);
    }, 250);
    return () => {
      if (persistTimerRef.current) window.clearTimeout(persistTimerRef.current);
    };
  }, [items]);

  // Auto-scroll log tail
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ block: 'end' });
  }, [log]);

  const save = useCallback(
    (next: Settings) => {
      setSettings(next);
      void bridge()?.setSettings(next);
      if (next.exePath !== settingsRef.current.exePath) {
        void refreshEngineExists(next.exePath);
      }
      // Keep queued item output paths in sync with current template/output settings
      setItems((prev) =>
        prev.map((it) =>
          it.status === 'queued'
            ? {
                ...it,
                output: outputPath(it.input, next.outputDir, next.format, effectiveScale(next), {
                  model: next.model,
                  nameTemplate: next.nameTemplate,
                }),
              }
            : it,
        ),
      );
    },
    [refreshEngineExists],
  );

  const addPaths = useCallback(async (paths: string[]) => {
    const b = bridge();
    if (!b || !paths.length) return;
    const expanded = await b.expand(paths);
    if (!expanded.length) return;
    const s = settingsRef.current;
    const fresh: QueueItem[] = [];
    for (const input of expanded) {
      if (itemsRef.current.some((i) => i.input === input)) continue;
      const item: QueueItem = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        input,
        output: outputPath(input, s.outputDir, s.format, effectiveScale(s), {
          model: s.model,
          nameTemplate: s.nameTemplate,
        }),
        status: 'queued',
      };
      const [inStat, thumb] = await Promise.all([b.stat(input), loadImageUrl(input)]);
      item.inStat = inStat;
      item.thumb = thumb || undefined;
      fresh.push(item);
    }
    if (fresh.length) {
      setItems((p) => [...p, ...fresh]);
      setSelected((cur) => cur || fresh[0].id);
    }
  }, [loadImageUrl]);

  const runAll = useCallback(async () => {
    const b = bridge();
    if (!b) return;
    const s = settingsRef.current;
    const isOnnx = engineForModel(s.model, s.customOnnxModels || []) === 'onnx';
    if (!isOnnx && (!s.exePath || !(await b.fileExists(s.exePath)))) {
      setSettingsOpen(true);
      setLog((l) => [...l, 'Configure realesrgan-ncnn-vulkan.exe first (auto-detect, browse, or download).']);
      return;
    }
    const finalScale = effectiveScale(s);
    const jobs = itemsRef.current
      .filter((i) => i.status !== 'done' && i.status !== 'skipped')
      .map((i) => ({
        ...i,
        output: outputPath(i.input, s.outputDir, s.format, finalScale, {
          model: s.model,
          nameTemplate: s.nameTemplate,
        }),
        status: 'queued' as const,
        error: undefined,
        progress: undefined,
        etaSeconds: undefined,
      }));
    if (!jobs.length) {
      showNotice('All items are already completed.');
      return;
    }

    setItems((p) =>
      p.map((i) => {
        const updated = jobs.find((j) => j.id === i.id);
        return updated ? { ...i, ...updated, outThumb: undefined, outStat: undefined } : i;
      }),
    );
    activeRunMetaRef.current = {
      ids: jobs.map((j) => j.id),
      model: s.model,
      scale: finalScale,
      format: s.format,
      nameTemplate: s.nameTemplate,
    };
    setRunning(true);
    await b.runQueue(
      jobs.map(({ thumb: _t, outThumb: _ot, ...job }) => job),
      s,
    );
  }, [showNotice]);

  const handleDetectEngine = useCallback(async () => {
    const b = bridge();
    if (!b) return null;
    const res = await b.detectEngine();
    if (res.found) {
      save({ ...settingsRef.current, exePath: res.found });
      setEngineExists(true);
      showNotice(`Detected engine: ${basename(res.found)}`);
    } else {
      showNotice('No local engine binary detected.');
    }
    return res;
  }, [save, showNotice]);

  const handleDownloadEngine = useCallback(async () => {
    const b = bridge();
    if (!b) return;
    setDownloading(true);
    setDownloadProgress({ stage: 'downloading', percent: 0, message: 'Starting download…' });
    try {
      const res = await b.downloadEngine();
      setSettings(res.settings);
      setEngineExists(true);
      if (b.listNcnnModels) void b.listNcnnModels(res.exePath).then(setInstalledNcnnIds);
      showNotice('Real-ESRGAN engine downloaded and ready.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setLog((l) => [...l, `Engine download: ${msg}`]);
    } finally {
      setDownloading(false);
    }
  }, [showNotice]);

  const handleResumeItem = useCallback(
    async (id: string) => {
      const b = bridge();
      if (!b || !b.resumeJob) return;
      const target = itemsRef.current.find((i) => i.id === id);
      if (!target || !target.resumeDir) return;
      const s = settingsRef.current;
      const isOnnx = engineForModel(s.model, s.customOnnxModels || []) === 'onnx';
      if (!isOnnx && (!s.exePath || !(await b.fileExists(s.exePath)))) {
        setSettingsOpen(true);
        return;
      }
      setItems((prev) =>
        prev.map((x) => (x.id === id ? { ...x, status: 'queued', error: undefined, progress: 0 } : x)),
      );
      activeRunMetaRef.current = {
        ids: [id],
        model: s.model,
        scale: effectiveScale(s),
        format: s.format,
        nameTemplate: s.nameTemplate,
      };
      setRunning(true);
      const { thumb: _t, outThumb: _ot, ...jobOnly } = target;
      await b.resumeJob({ ...jobOnly, status: 'queued', error: undefined }, s);
    },
    [],
  );

  const handleReopenHistory = useCallback(
    (entry: HistoryEntry) => {
      if (!entry.items || !entry.items.length) return;
      const restored: QueueItem[] = entry.items.map((it, idx) => ({
        id: `hist-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
        input: it.input,
        output: it.output,
        status: it.status,
        inStat: it.inStat,
        outStat: it.outStat,
      }));
      setItems(restored);
      const preferred = restored.find((r) => r.status === 'done' || r.status === 'skipped') || restored[0];
      setSelected(preferred.id);
      void hydrateItemAssets(restored);
      showNotice(`Re-opened ${restored.length} item${restored.length === 1 ? '' : 's'} from history.`);
    },
    [hydrateItemAssets, showNotice],
  );

  // Global keyboard shortcuts & paste
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        void bridge()?.pickFiles().then((p) => p && addPaths(p));
      } else if (e.ctrlKey && e.key === ',') {
        e.preventDefault();
        setSettingsOpen((o) => !o);
      } else if (e.ctrlKey && e.key === 'Enter') {
        e.preventDefault();
        if (!settingsOpen) void runAll();
      } else if (e.key === 'Escape') {
        if (settingsOpen) setSettingsOpen(false);
        else if (running) void bridge()?.cancelQueue();
      }
    };
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA'].includes(target.tagName)) return;
      void bridge()?.pasteImage().then((p) => (p ? addPaths([p]) : undefined));
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('paste', onPaste);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('paste', onPaste);
    };
  }, [addPaths, runAll, running, settingsOpen]);

  const sel = useMemo(() => items.find((i) => i.id === selected) || items[0] || null, [items, selected]);
  const completedCount = items.filter((i) => i.status === 'done' || i.status === 'skipped').length;
  const compact = settings.density === 'compact';

  const visibleNcnnModels = useMemo(() => {
    if (installedNcnnIds === null) return NCNN_MODELS;
    return NCNN_MODELS.filter((m) => installedNcnnIds.includes(m.id) || m.id === settings.model);
  }, [installedNcnnIds, settings.model]);

  const activeEngine = engineForModel(settings.model, settings.customOnnxModels || []);
  const activeModelSpec = resolveModel(settings.model, settings.customOnnxModels || []);
  const activeOnnxStatus = onnxModels.find((m) => m.id === settings.model);
  const engineBadgeReady = activeEngine === 'onnx' ? true : engineExists;

  const finalScale = effectiveScale(settings);
  const scaleLabel = settings.postDownscale ? '4x→2x' : `${settings.scale}x`;
  const previewFilename = sel
    ? basename(
        outputPath(sel.input, settings.outputDir, settings.format, finalScale, {
          model: settings.model,
          nameTemplate: settings.nameTemplate,
        }),
      )
    : formatOutputName('image', settings.nameTemplate, {
        model: settings.model,
        scale: finalScale,
        format: settings.format,
      });

  return (
    <div
      className="h-screen flex flex-col bg-[#1A1917] text-[#ECEAE4] overflow-hidden"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes('Files')) e.preventDefault();
      }}
      onDrop={(e) => {
        if (!e.dataTransfer.files.length) return;
        e.preventDefault();
        const b = bridge();
        if (b) void addPaths([...e.dataTransfer.files].map((f) => b.pathForFile(f)));
      }}
    >
      {/* Header */}
      <header
        className={`flex items-center gap-2 ${compact ? 'px-2.5 py-1.5' : 'px-3 py-2'} bg-[#141311] border-b border-[#2A2824] shrink-0`}
      >
        <span className="text-lg font-serif-editorial font-semibold tracking-tight">
          Xscala<span className="text-[#D97757]">R</span>
        </span>
        <span className="px-2 py-0.5 rounded-full bg-[#D4A853]/15 border border-[#D4A853]/50 text-[10px] font-mono text-[#D4A853]">
          {activeEngine === 'onnx'
            ? `ONNX Runtime · ${settings.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}`
            : 'Real-ESRGAN · NCNN/Vulkan'}
        </span>
        <button
          onClick={() => setSettingsOpen(true)}
          title={activeEngine === 'onnx' ? 'ONNX Runtime DirectML/CPU engine' : settings.exePath || 'Click to configure Real-ESRGAN engine'}
          className={`px-2 py-0.5 rounded-full text-[10px] font-mono border cursor-pointer transition-colors ${
            engineBadgeReady
              ? 'bg-[#6B9E78]/10 border-[#6B9E78]/40 text-[#6B9E78] hover:bg-[#6B9E78]/20'
              : 'bg-amber-400/10 border-amber-400/40 text-amber-300 hover:bg-amber-400/20'
          }`}
        >
          {activeEngine === 'onnx'
            ? activeOnnxStatus?.downloaded
              ? '● Model ready'
              : '○ Auto-download'
            : engineExists
              ? '● Engine ready'
              : '○ Set engine'}
        </button>

        {notice && (
          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#22211E] border border-[#312F2B] text-[#ECEAE4] truncate max-w-[260px]">
            {notice}
          </span>
        )}

        <div className="flex-1" />

        <span className="text-[11px] font-mono text-[#A6A29A] mr-1">
          {completedCount}/{items.length} done
        </span>
        <button className={btn} onClick={() => void bridge()?.pickFiles().then((p) => p && addPaths(p))}>
          Open images
        </button>
        <button className={btn} onClick={() => void bridge()?.pickFolder().then((p) => (p ? addPaths([p]) : undefined))}>
          Open folder
        </button>
        <button
          className={
            btn +
            ' !bg-[#D97757] hover:!bg-[#E28769] !border-[#D97757] text-white font-semibold'
          }
          disabled={running || !items.length}
          onClick={() => void runAll()}
        >
          {running ? 'Upscaling…' : 'Upscale All'}
        </button>
        <button className={btn} disabled={!running} onClick={() => void bridge()?.cancelQueue()}>
          Cancel All
        </button>
        <button className={btn} onClick={() => setSettingsOpen(true)} title="Settings (Ctrl+,)">
          Settings
        </button>
      </header>

      {/* Main 3-pane workspace */}
      <div className="flex-1 flex min-h-0">
        <QueueSidebar
          items={items}
          selectedId={sel?.id ?? null}
          history={history}
          running={running}
          compact={compact}
          onSelect={setSelected}
          onReorder={(from, to) => setItems((prev) => reorderItems(prev, from, to))}
          onRemoveItem={(id) => {
            setItems((prev) => prev.filter((x) => x.id !== id));
            setSelected((cur) => (cur === id ? null : cur));
          }}
          onCancelItem={(id) => void bridge()?.cancelJob(id)}
          onResumeItem={(id) => void handleResumeItem(id)}
          onRemoveDone={() => {
            setItems((prev) => removeCompleted(prev));
            setSelected(null);
          }}
          onClearQueue={() => {
            setItems([]);
            setSelected(null);
          }}
          onReopenHistory={handleReopenHistory}
          onClearHistory={() => void bridge()?.clearHistory().then(setHistory)}
        />

        {/* Center preview + log */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0">
          <CompareViewer
            beforeSrc={sel?.thumb}
            afterSrc={sel?.outThumb}
            beforeStat={sel?.inStat}
            afterStat={sel?.outStat}
            scaleLabel={scaleLabel}
            status={sel?.status}
            compact={compact}
            onCopyOutput={
              sel
                ? () => {
                    void bridge()?.copy(sel.output);
                    showNotice('Output path copied.');
                  }
                : undefined
            }
            onOpenOutput={sel ? () => void bridge()?.openOutput(sel.output) : undefined}
          />

          <div
            className={`${compact ? 'h-20' : 'h-24'} shrink-0 border-t border-[#2A2824] bg-[#141311] overflow-y-auto px-3 py-1.5`}
          >
            <div className="flex items-center justify-between mb-0.5">
              <span className="text-[9px] font-mono uppercase tracking-wider text-[#6E6A63]">Engine Log</span>
              {!!log.length && (
                <button
                  onClick={() => setLog([])}
                  className="text-[9px] font-mono text-[#6E6A63] hover:text-[#A6A29A] cursor-pointer"
                >
                  clear
                </button>
              )}
            </div>
            {!log.length && <div className="text-[10px] font-mono text-[#6E6A63]">Idle.</div>}
            {log.slice(-80).map((l, i) => (
              <div key={i} className="text-[10px] font-mono text-[#A6A29A] whitespace-pre-wrap break-all leading-tight">
                {l}
              </div>
            ))}
            <div ref={logEndRef} />
          </div>
        </main>

        {/* Right quick inspector */}
        <aside
          className={`${compact ? 'w-56 p-2.5 space-y-3' : 'w-60 p-3 space-y-4'} shrink-0 bg-[#141311] border-l border-[#2A2824] overflow-y-auto`}
        >
          <div className="flex items-center justify-between">
            <span className={labelCls}>Quick Preset</span>
            <button
              onClick={() => setSettingsOpen(true)}
              className="text-[10px] font-mono text-[#A6A29A] hover:text-[#D97757] cursor-pointer"
            >
              All settings →
            </button>
          </div>

          <div>
            <div className={labelCls}>Engine</div>
            {activeEngine === 'onnx' ? (
              <>
                <div className="text-[10px] font-mono break-all my-1 text-[#6B9E78]">
                  ONNX Runtime · {settings.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}
                </div>
                <div className="text-[9.5px] font-mono text-[#6E6A63] mb-1">
                  {activeOnnxStatus?.downloaded
                    ? `Model ready (${formatBytes(activeOnnxStatus.bytes)})`
                    : 'Auto-downloads on first run'}
                </div>
                <div className="flex gap-1">
                  <button className={btn + ' flex-1 justify-center'} onClick={() => setSettingsOpen(true)}>
                    Configure
                  </button>
                </div>
              </>
            ) : (
              <>
                <div
                  className={`text-[10px] font-mono break-all my-1 ${engineExists ? 'text-[#6B9E78]' : 'text-amber-300'}`}
                >
                  {settings.exePath ? basename(settings.exePath) : 'not configured'}
                </div>
                <div className="flex gap-1">
                  <button className={btn + ' flex-1 justify-center'} onClick={() => void handleDetectEngine()}>
                    Detect
                  </button>
                  <button className={btn + ' flex-1 justify-center'} onClick={() => setSettingsOpen(true)}>
                    Configure
                  </button>
                </div>
              </>
            )}
          </div>

          <div>
            <div className={labelCls}>Model</div>
            <select
              className={fieldCls + ' mt-1'}
              value={settings.model}
              onChange={(e) => save({ ...settings, model: e.target.value })}
            >
              <optgroup label="ONNX (DirectML / CPU)">
                {ONNX_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    [ONNX] {m.displayName}{m.nonCommercial ? ' (NC)' : ''}
                  </option>
                ))}
                {(settings.customOnnxModels || []).map((m) => (
                  <option key={m.id} value={m.id}>
                    [ONNX Custom] {m.displayName}
                  </option>
                ))}
              </optgroup>
              <optgroup label="NCNN / Vulkan">
                {visibleNcnnModels.map((m) => {
                  const missing = installedNcnnIds !== null && !installedNcnnIds.includes(m.id);
                  return (
                    <option key={m.id} value={m.id} disabled={missing}>
                      [NCNN] {m.displayName}{missing ? ' (not installed)' : ''}
                    </option>
                  );
                })}
              </optgroup>
            </select>
            {activeModelSpec && (
              <div className="text-[10px] text-[#6E6A63] mt-1 leading-snug">
                {activeModelSpec.architecture} ·{' '}
                <span className={activeModelSpec.nonCommercial ? 'text-amber-300' : 'text-[#A6A29A]'}>
                  {activeModelSpec.license}
                </span>
              </div>
            )}
            {activeModelSpec?.slowWarning && (
              <div className="mt-1 px-2 py-1 rounded bg-amber-400/10 border border-amber-400/35 text-[9.5px] font-mono text-amber-300 leading-snug">
                ⚠ {activeModelSpec.slowWarning}
              </div>
            )}
            {activeEngine === 'ncnn' && installedNcnnIds !== null && !installedNcnnIds.includes(settings.model) && (
              <div className="mt-1 px-2 py-1 rounded bg-amber-400/10 border border-amber-400/35 text-[9.5px] font-mono text-amber-300 leading-snug">
                ⚠ Model files missing from engine models/ folder. Pick an installed model.
              </div>
            )}
            {activeEngine === 'onnx' && activeModelSpec && !activeOnnxStatus?.downloaded && (
              <div className="mt-1.5 space-y-1">
                {onnxDownload?.modelId === activeModelSpec.id &&
                (onnxDownload.stage === 'downloading' || onnxDownload.stage === 'verifying') ? (
                  <>
                    <div className="flex justify-between text-[9px] font-mono text-[#A6A29A]">
                      <span>{onnxDownload.stage === 'verifying' ? 'Verifying…' : `${onnxDownload.percent}%`}</span>
                      <button
                        onClick={() => void bridge()?.cancelOnnxDownload?.()}
                        className="text-amber-300 hover:underline cursor-pointer"
                      >
                        cancel
                      </button>
                    </div>
                    <div className="h-1 rounded-full bg-[#141311] overflow-hidden">
                      <div className="h-full bg-[#D97757]" style={{ width: `${Math.max(4, onnxDownload.percent)}%` }} />
                    </div>
                  </>
                ) : (
                  <button
                    className={btn + ' w-full justify-center !py-1 !text-[10px]'}
                    onClick={() => void bridge()?.downloadOnnxModel?.(activeModelSpec.id).then((r) => setOnnxModels(r.models))}
                  >
                    Download ({formatBytes(activeModelSpec.expectedBytes)})
                  </button>
                )}
              </div>
            )}
          </div>

          <div>
            <div className="flex items-center justify-between">
              <div className={labelCls}>Scale</div>
              {settings.postDownscale && (
                <span className="text-[10px] font-mono text-[#D97757]">4x→2x</span>
              )}
            </div>
            <div className="flex gap-1 mt-1">
              {([2, 3, 4] as const).map((s) => (
                <button
                  key={s}
                  disabled={settings.postDownscale}
                  onClick={() => save({ ...settings, scale: s })}
                  className={`flex-1 py-1 rounded-md text-[11px] font-mono border cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                    !settings.postDownscale && settings.scale === s
                      ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                      : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
                  }`}
                >
                  {s}x
                </button>
              ))}
            </div>
            <label className="flex items-center gap-2 mt-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.postDownscale}
                onChange={(e) => save({ ...settings, postDownscale: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#A6A29A]">4x → 2x post-downscale</span>
            </label>
          </div>

          <div>
            <div className={labelCls}>Format</div>
            <select
              className={fieldCls + ' mt-1'}
              value={settings.format}
              onChange={(e) => save({ ...settings, format: e.target.value as Format })}
            >
              <option value="png">png</option>
              <option value="jpg">jpg</option>
              <option value="webp">webp</option>
            </select>
            {settings.format === 'jpg' && (
              <div className="mt-2 space-y-1">
                <div className="flex items-center justify-between text-[10px] font-mono text-[#A6A29A]">
                  <span>JPG quality</span>
                  <span className="text-[#ECEAE4]">{clampJpgQuality(settings.jpgQuality)}%</span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={100}
                  step={1}
                  value={clampJpgQuality(settings.jpgQuality)}
                  onChange={(e) => save({ ...settings, jpgQuality: clampJpgQuality(Number(e.target.value)) })}
                  className="w-full accent-[#D97757] cursor-pointer"
                />
              </div>
            )}
          </div>

          {activeEngine === 'onnx' ? (
            <div>
              <div className={labelCls}>ONNX Tile & Provider</div>
              <div className="mt-1">
                <select
                  className={fieldCls + ' !py-1'}
                  value={settings.onnxProvider}
                  onChange={(e) => save({ ...settings, onnxProvider: e.target.value as OnnxProvider })}
                >
                  <option value="dml">DirectML (GPU)</option>
                  <option value="cpu">CPU fallback</option>
                </select>
              </div>
              <div className="flex gap-1 mt-1.5">
                <button
                  onClick={() =>
                    save({ ...settings, onnxTileSize: ONNX_PRESETS.quality.tileSize, onnxOverlap: ONNX_PRESETS.quality.overlap })
                  }
                  className={`flex-1 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                    settings.onnxTileSize === 256 && settings.onnxOverlap === 32
                      ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                      : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A]'
                  }`}
                >
                  Quality
                </button>
                <button
                  onClick={() =>
                    save({ ...settings, onnxTileSize: ONNX_PRESETS.fast.tileSize, onnxOverlap: ONNX_PRESETS.fast.overlap })
                  }
                  className={`flex-1 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                    settings.onnxTileSize === 384 && settings.onnxOverlap === 16
                      ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                      : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A]'
                  }`}
                >
                  Fast
                </button>
              </div>
              <div className="flex flex-wrap gap-1 mt-1.5">
                {ONNX_TILE_OPTIONS.map((t) => (
                  <button
                    key={t}
                    onClick={() => save({ ...settings, onnxTileSize: t })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      settings.onnxTileSize === t
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                        : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
                    }`}
                  >
                    {t}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1 mt-1.5">
                <span className="text-[10px] font-mono text-[#A6A29A]">ov</span>
                {ONNX_OVERLAP_OPTIONS.map((ov) => (
                  <button
                    key={ov}
                    onClick={() => save({ ...settings, onnxOverlap: ov })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      settings.onnxOverlap === ov
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                        : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A]'
                    }`}
                  >
                    {ov}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div>
              <div className={labelCls}>Tile & VRAM</div>
              <div className="flex flex-wrap gap-1 mt-1">
                {[64, 100, 128, 200, 256].map((preset) => (
                  <button
                    key={preset}
                    onClick={() => save({ ...settings, tileSize: preset })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      settings.tileSize === preset
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                        : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
                    }`}
                  >
                    {preset}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5 mt-1.5">
                <span className="text-[10px] font-mono text-[#A6A29A] shrink-0">-j</span>
                <input
                  type="text"
                  className={fieldCls + ' !py-1'}
                  value={settings.threads}
                  onChange={(e) => save({ ...settings, threads: e.target.value })}
                  onBlur={(e) => save({ ...settings, threads: normalizeThreads(e.target.value) })}
                />
              </div>
              <div className="space-y-1 mt-2">
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.qualityMode}
                    onChange={(e) =>
                      save({
                        ...settings,
                        qualityMode: e.target.checked,
                        ...(e.target.checked ? { overlappedTiling: true, tileOverlap: 64, tileSize: 256, threads: '1:1:1', tta: true } : {}),
                      })
                    }
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#ECEAE4] font-medium">Quality Mode</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.overlappedTiling || settings.qualityMode}
                    disabled={settings.qualityMode}
                    onChange={(e) => save({ ...settings, overlappedTiling: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">
                    Overlapped tiling ({settings.qualityMode ? 64 : settings.tileOverlap}px)
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.shiftedPass}
                    onChange={(e) => save({ ...settings, shiftedPass: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">Shifted Pass 2 (blend)</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.tta || settings.qualityMode}
                    disabled={settings.qualityMode}
                    onChange={(e) => save({ ...settings, tta: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">TTA quality mode (-x)</span>
                </label>
              </div>
            </div>
          )}

          <div>
            <div className={labelCls}>Output</div>
            <div className="text-[10px] font-mono text-[#A6A29A] break-all mt-1">
              {settings.outputDir || 'same folder as input'}
            </div>
            <div
              className="text-[10px] font-mono text-[#6B9E78] truncate mt-0.5"
              title={previewFilename}
            >
              {previewFilename}
            </div>
            <div className="flex gap-1 mt-1.5">
              <button
                className={btn + ' flex-1 justify-center'}
                onClick={() => void bridge()?.pickFolder().then((p) => p && save({ ...settings, outputDir: p }))}
              >
                Folder…
              </button>
              <button
                className={btn}
                disabled={!settings.outputDir}
                onClick={() => save({ ...settings, outputDir: '' })}
              >
                Reset
              </button>
            </div>
            <label className="flex items-center gap-2 mt-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.skipExisting}
                onChange={(e) => save({ ...settings, skipExisting: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#A6A29A]">Skip existing outputs</span>
            </label>
          </div>
        </aside>
      </div>

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          engineExists={engineExists}
          downloadProgress={downloadProgress}
          downloading={downloading}
          onnxModels={onnxModels}
          installedNcnnIds={installedNcnnIds}
          onnxDownload={onnxDownload}
          onSave={save}
          onClose={() => setSettingsOpen(false)}
          onPickExe={() => void bridge()?.pickExe().then((p) => p && save({ ...settings, exePath: p }))}
          onDetectEngine={handleDetectEngine}
          onDownloadEngine={() => void handleDownloadEngine()}
          onCancelDownload={() => void bridge()?.cancelEngineDownload()}
          onDownloadOnnx={(id) => {
            void bridge()
              ?.downloadOnnxModel?.(id)
              .then((r) => {
                setOnnxModels(r.models);
                showNotice('ONNX model downloaded & verified.');
              })
              .catch((err) => showNotice(`Download error: ${err instanceof Error ? err.message : err}`));
          }}
          onCancelOnnxDownload={() => void bridge()?.cancelOnnxDownload?.()}
          onDeleteOnnx={(id) => {
            void bridge()
              ?.deleteOnnxModel?.(id)
              .then((r) => {
                setOnnxModels(r.models);
                setSettings(r.settings);
                showNotice('ONNX model removed.');
              });
          }}
          onAddCustomOnnx={async () => (await bridge()?.pickCustomOnnx?.()) ?? null}
          onConfirmCustomOnnx={async (srcPath, scale, displayName) => {
            const res = await bridge()?.importCustomOnnx?.(srcPath, scale, displayName);
            if (res) {
              setSettings(res.settings);
              setOnnxModels(res.models);
              showNotice(`Imported ${res.spec.displayName}.`);
            }
          }}
          onPickOutputFolder={() => void bridge()?.pickFolder().then((p) => p && save({ ...settings, outputDir: p }))}
        />
      )}
    </div>
  );
}
