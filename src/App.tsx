import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BUILTIN_RECIPES,
  clampEnsembleWeight,
  clampJpgQuality,
  computeJobOutputPath,
  createCustomRecipe,
  DEFAULT_SETTINGS,
  detectUpscaleMode,
  effectiveModelLabel,
  effectiveScale,
  estimateJobDuration,
  estimateQueueDuration,
  formatBytes,
  formatDuration,
  formatOutputName,
  getUpscaleModePatch,
  hasJobConfigOverride,
  isEnsembleActive,
  isRecipeActive,
  normalizeThreads,
  pickJobConfigOverride,
  removeCompleted,
  reorderItems,
  resolveJobSettings,
  UPSCALE_MODE_INFO,
} from './lib/engine';
import type { Format, HistoryEntry, RecipePreset, Settings } from './lib/engine';
import { clampPct, detectFinishPreset, FINISH_PRESETS, hasPostPolish, hasPreProcess } from './lib/image-ops';
import {
  clampCodeformerFidelity,
  clampFaceStrength,
  FACE_RESTORE_MODELS,
} from './lib/face-restore';
import type { FaceRestoreModelId } from './lib/face-restore';
import {
  engineForModel,
  getModelGuideEntry,
  NCNN_MODELS,
  ONNX_MODELS,
  ONNX_OVERLAP_OPTIONS,
  ONNX_PRESETS,
  ONNX_TILE_OPTIONS,
  resolveModel,
} from './lib/models';
import type { OnnxProvider } from './lib/models';
import type { EngineDownloadProgress, JobStatusEvent, OnnxDownloadProgress, OnnxModelStatus, WatchFolderStatus } from './vite-env';
import { CompareViewer } from './components/CompareViewer';
import { CropPreviewModal } from './components/CropPreviewModal';
import { ModelGuideModal } from './components/ModelGuideModal';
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
  const [paused, setPaused] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [modelGuideOpen, setModelGuideOpen] = useState(false);
  const [cropPreviewOpen, setCropPreviewOpen] = useState(false);
  const [zenMode, setZenMode] = useState(false);
  const [engineExists, setEngineExists] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<EngineDownloadProgress | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [onnxModels, setOnnxModels] = useState<OnnxModelStatus[]>([]);
  const [installedNcnnIds, setInstalledNcnnIds] = useState<string[] | null>(null);
  const [onnxDownload, setOnnxDownload] = useState<OnnxDownloadProgress | null>(null);
  const [faceModels, setFaceModels] = useState<OnnxModelStatus[]>([]);
  const [faceDownload, setFaceDownload] = useState<OnnxDownloadProgress | null>(null);
  const [editScope, setEditScope] = useState<'global' | 'item'>('global');
  const [notice, setNotice] = useState<string | null>(null);
  const [watchStatus, setWatchStatus] = useState<WatchFolderStatus>({
    active: false,
    paused: false,
    folder: '',
    bufferedCount: 0,
  });
  const [logHeight, setLogHeight] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem('xscalar.logHeight'));
      return Number.isFinite(saved) && saved >= 56 && saved <= 480 ? saved : 120;
    } catch {
      return 120;
    }
  });
  const [logCollapsed, setLogCollapsed] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('xscalar.logCollapsed');
      return saved === null ? true : saved === '1';
    } catch {
      return true;
    }
  });
  const [advancedOpen, setAdvancedOpen] = useState<boolean>(() => {
    try {
      return localStorage.getItem('xscalar.advancedOpen') === '1';
    } catch {
      return false;
    }
  });
  const [resizingLog, setResizingLog] = useState(false);
  const [savingRecipe, setSavingRecipe] = useState(false);
  const [recipeName, setRecipeName] = useState('');
  const [polishSlidersOpen, setPolishSlidersOpen] = useState(false);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const itemsRef = useRef(items);
  itemsRef.current = items;
  const runningRef = useRef(running);
  runningRef.current = running;
  const watchStatusRef = useRef(watchStatus);
  watchStatusRef.current = watchStatus;
  const addPathsRef = useRef<(paths: string[]) => Promise<void>>(async () => {});
  const runAllRef = useRef<() => Promise<void>>(async () => {});
  const inFlightAddsRef = useRef<Set<string>>(new Set());
  const hydratedQueueRef = useRef(false);
  const activeRunMetaRef = useRef<{ ids: string[]; model: string; scale: 2 | 3 | 4; format: Format; nameTemplate: string } | null>(null);
  const persistTimerRef = useRef<number | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const logEndRef = useRef<HTMLDivElement>(null);
  const logDragRef = useRef<{ startY: number; startH: number } | null>(null);

  useEffect(() => {
    if (!resizingLog) return;
    const onMove = (e: PointerEvent) => {
      if (!logDragRef.current) return;
      const delta = logDragRef.current.startY - e.clientY;
      const maxH = Math.max(180, Math.min(520, Math.round(window.innerHeight * 0.6)));
      const next = Math.max(56, Math.min(maxH, Math.round(logDragRef.current.startH + delta)));
      setLogHeight(next);
      if (logCollapsed && next >= 56) setLogCollapsed(false);
    };
    const onUp = () => {
      setResizingLog(false);
      logDragRef.current = null;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [logCollapsed, resizingLog]);

  useEffect(() => {
    try {
      localStorage.setItem('xscalar.logHeight', String(logHeight));
      localStorage.setItem('xscalar.logCollapsed', logCollapsed ? '1' : '0');
    } catch {
      // ignore storage quota/privacy errors
    }
  }, [logCollapsed, logHeight]);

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

  const loadThumbUrl = useCallback(async (filePath: string): Promise<string | null> => {
    const b = bridge();
    if (!b) return null;
    if (b.thumbUrl) {
      const t = await b.thumbUrl(filePath);
      if (t) return t;
    }
    return loadImageUrl(filePath);
  }, [loadImageUrl]);

  const hydrateItemAssets = useCallback(async (list: QueueItem[]) => {
    const b = bridge();
    if (!b) return;
    for (const item of list) {
      const [inStat, thumb, smallThumb, outExists] = await Promise.all([
        b.stat(item.input),
        loadImageUrl(item.input),
        loadThumbUrl(item.input),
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
                smallThumb: smallThumb || x.smallThumb,
                outStat: outStat || x.outStat,
                outThumb: outThumb || x.outThumb,
              }
            : x,
        ),
      );
    }
  }, [loadImageUrl, loadThumbUrl]);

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
    if (b.watchStatus) void b.watchStatus().then(setWatchStatus);
    if (b.listOnnxModels) void b.listOnnxModels().then(setOnnxModels);
    if (b.listFaceModels) void b.listFaceModels().then(setFaceModels);
    void b.getQueue().then((restored) => {
      hydratedQueueRef.current = true;
      if (restored.length) {
        setItems(restored);
        setSelected(restored[0].id);
        void hydrateItemAssets(restored);
      }
    });

    let pendingLogs: string[] = [];
    let logFlushTimer: number | null = null;
    const flushLogs = () => {
      logFlushTimer = null;
      if (!pendingLogs.length) return;
      const batch = pendingLogs;
      pendingLogs = [];
      setLog((l) => [...l, ...batch].slice(-300));
    };
    const offLog = b.onLog((line) => {
      if (!line) return;
      pendingLogs.push(line);
      if (logFlushTimer === null) {
        logFlushTimer = window.setTimeout(flushLogs, 150);
      }
    });

    const pendingStatusById = new Map<string, JobStatusEvent>();
    let statusFlushTimer: number | null = null;
    const flushStatuses = () => {
      statusFlushTimer = null;
      if (pendingStatusById.size === 0) return;
      const updates = new Map(pendingStatusById);
      pendingStatusById.clear();
      setItems((prev) =>
        prev.map((it) => {
          const s = updates.get(it.id);
          if (!s) return it;
          return {
            ...it,
            status: s.status,
            error: s.error,
            progress: s.progress ?? (s.status === 'done' || s.status === 'skipped' ? 100 : undefined),
            etaSeconds:
              s.status === 'running'
                ? (s.etaSeconds ?? it.etaSeconds)
                : undefined,
            elapsedMs: s.elapsedMs ?? it.elapsedMs,
            outStat: s.outputStat || it.outStat,
            resumeDir: s.status === 'done' || s.status === 'skipped' ? undefined : (s.resumeDir ?? it.resumeDir),
            failedTileIndex: s.status === 'done' || s.status === 'skipped' ? undefined : (s.failedTileIndex ?? it.failedTileIndex),
            flaggedTiles: s.flaggedTiles ?? it.flaggedTiles,
            rerunTiles: s.rerunTiles ?? it.rerunTiles,
            usedTileSize: s.usedTileSize ?? it.usedTileSize,
            engine: s.engine ?? it.engine,
            provider: s.provider ?? it.provider,
            qualityScore: s.qualityScore ?? it.qualityScore,
            autoSummary: s.autoSummary ?? it.autoSummary,
          };
        }),
      );
    };

    const offJobStatus = b.onJobStatus((s) => {
      pendingStatusById.set(s.id, s);
      // Flush immediately on status transitions; throttle frequent running progress ticks
      if (s.status !== 'running') {
        if (statusFlushTimer !== null) {
          window.clearTimeout(statusFlushTimer);
          statusFlushTimer = null;
        }
        flushStatuses();
      } else if (statusFlushTimer === null) {
        statusFlushTimer = window.setTimeout(flushStatuses, 120);
      }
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
      setPaused(false);
      const runMeta = activeRunMetaRef.current;
      activeRunMetaRef.current = null;
      if (runMeta) {
        const latest = itemsRef.current.filter((i) => runMeta.ids.includes(i.id));
        const completed = latest.filter((i) => i.status === 'done').length;
        const skipped = latest.filter((i) => i.status === 'skipped').length;
        const failed = latest.filter((i) => i.status === 'error').length;
        const sampleDone = latest.find((i) => i.status === 'done');
        const entry: HistoryEntry = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          at: new Date().toISOString(),
          count: latest.length,
          completed,
          skipped,
          failed,
          model: runMeta.model,
          engine: sampleDone?.engine,
          provider: sampleDone?.provider,
          scale: runMeta.scale,
          format: runMeta.format,
          nameTemplate: runMeta.nameTemplate,
          items: latest.map((i) => ({
            input: i.input,
            output: i.output,
            status: i.status,
            inStat: i.inStat,
            outStat: i.outStat,
            elapsedMs: i.elapsedMs,
          })),
        };
        void b.addHistory(entry).then(setHistory);
        showNotice(`Queue finished: ${completed} done${skipped ? `, ${skipped} skipped` : ''}${failed ? `, ${failed} failed` : ''}`);
      }
      // If Watch Folder mode is actively running with auto-run, drain any images dropped while busy
      const ws = watchStatusRef.current;
      const s = settingsRef.current;
      if (ws.active && !ws.paused && s.watchFolderAutoRun) {
        const queuedLeft = itemsRef.current.some((i) => i.status === 'queued');
        if (queuedLeft) {
          window.setTimeout(() => {
            if (!runningRef.current && watchStatusRef.current.active && !watchStatusRef.current.paused) {
              void runAllRef.current();
            }
          }, 250);
        }
      }
    });

    const offQueuePaused = b.onQueuePaused
      ? b.onQueuePaused((p) => setPaused(Boolean(p.paused)))
      : () => {};

    const offWatchStatus = b.onWatchStatus ? b.onWatchStatus(setWatchStatus) : () => {};
    const offWatchFile = b.onWatchFile
      ? b.onWatchFile((filePath) => {
          void addPathsRef.current([filePath]).then(() => {
            showNotice(`Watch detected: ${basename(filePath)}`);
            const s = settingsRef.current;
            if (s.watchFolderAutoRun && !watchStatusRef.current.paused && !runningRef.current) {
              window.setTimeout(() => {
                if (!runningRef.current && itemsRef.current.some((i) => i.status === 'queued')) {
                  void runAllRef.current();
                }
              }, 150);
            }
          });
        })
      : () => {};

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

    const offFaceDownload = b.onFaceDownloadProgress
      ? b.onFaceDownloadProgress((p) => {
          setFaceDownload(p);
          if (p.stage === 'done' && b.listFaceModels) {
            void b.listFaceModels().then(setFaceModels);
          }
        })
      : () => {};

    return () => {
      if (logFlushTimer !== null) window.clearTimeout(logFlushTimer);
      if (statusFlushTimer !== null) window.clearTimeout(statusFlushTimer);
      offLog();
      offJobStatus();
      offSettingsUpdated();
      offQueueDone();
      offDownload();
      offOnnxDownload();
      offFaceDownload();
      offWatchStatus();
      offWatchFile();
      offQueuePaused();
    };
  }, [hydrateItemAssets, loadImageUrl, refreshEngineExists, showNotice]);

  // Persist queue to userData (debounced so frequent progress ticks don't thrash disk)
  useEffect(() => {
    const b = bridge();
    if (!b || !hydratedQueueRef.current) return;
    if (persistTimerRef.current) window.clearTimeout(persistTimerRef.current);
    persistTimerRef.current = window.setTimeout(() => {
      void b.setQueue(items.map(({ thumb: _t, smallThumb: _st, outThumb: _ot, ...job }) => job));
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
      // Keep queued item output paths in sync while preserving per-item overrides
      setItems((prev) =>
        prev.map((it) =>
          it.status === 'queued'
            ? {
                ...it,
                output: computeJobOutputPath(it.input, next, it),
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
      const cmp = input.toLowerCase();
      if (inFlightAddsRef.current.has(cmp) || itemsRef.current.some((i) => i.input.toLowerCase() === cmp)) {
        continue;
      }
      inFlightAddsRef.current.add(cmp);
      try {
        const item: QueueItem = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          input,
          output: computeJobOutputPath(input, s, null),
          status: 'queued',
        };
        const [inStat, thumb, smallThumb] = await Promise.all([
          b.stat(input),
          loadImageUrl(input),
          loadThumbUrl(input),
        ]);
        item.inStat = inStat;
        item.thumb = thumb || undefined;
        item.smallThumb = smallThumb || undefined;
        fresh.push(item);
      } finally {
        inFlightAddsRef.current.delete(cmp);
      }
    }
    if (fresh.length) {
      setItems((p) => {
        const existing = new Set(p.map((i) => i.input.toLowerCase()));
        const unique = fresh.filter((f) => !existing.has(f.input.toLowerCase()));
        return unique.length ? [...p, ...unique] : p;
      });
      setSelected((cur) => cur || fresh[0].id);
    }
  }, [loadImageUrl, loadThumbUrl]);
  addPathsRef.current = addPaths;

  const runAll = useCallback(async () => {
    const b = bridge();
    if (!b) return;
    const s = settingsRef.current;
    const pending = itemsRef.current.filter((i) => i.status !== 'done' && i.status !== 'skipped');
    if (!pending.length) {
      showNotice('All items are already completed.');
      return;
    }
    const needsNcnn = pending.some((i) => {
      const rs = resolveJobSettings(s, i);
      if (rs.autoMode) return false; // Auto Mode automatically falls back to ONNX if NCNN is absent
      const custom = s.customOnnxModels || [];
      if (engineForModel(rs.model, custom) === 'ncnn') return true;
      return isEnsembleActive(rs) && engineForModel(rs.ensembleSecondaryModel, custom) === 'ncnn';
    });
    if (needsNcnn && (!s.exePath || !(await b.fileExists(s.exePath)))) {
      setSettingsOpen(true);
      setLog((l) => [...l, 'Configure realesrgan-ncnn-vulkan.exe first (auto-detect, browse, or download).']);
      return;
    }
    const finalScale = effectiveScale(s);
    const jobs = pending.map((i) => ({
      ...i,
      output: computeJobOutputPath(i.input, s, i),
      status: 'queued' as const,
      error: undefined,
      progress: undefined,
      etaSeconds: undefined,
    }));

    setItems((p) =>
      p.map((i) => {
        const updated = jobs.find((j) => j.id === i.id);
        return updated ? { ...i, ...updated, outThumb: undefined, outStat: undefined } : i;
      }),
    );
    activeRunMetaRef.current = {
      ids: jobs.map((j) => j.id),
      model: effectiveModelLabel(s),
      scale: finalScale,
      format: s.format,
      nameTemplate: s.nameTemplate,
    };
    setRunning(true);
    try {
      await b.runQueue(
        jobs.map(({ thumb: _t, smallThumb: _st, outThumb: _ot, ...job }) => job),
        s,
      );
    } catch (err) {
      activeRunMetaRef.current = null;
      setRunning(false);
      showNotice(err instanceof Error ? err.message : String(err));
    }
  }, [showNotice]);
  runAllRef.current = runAll;

  const handlePickWatchFolder = useCallback(async () => {
    const b = bridge();
    if (!b) return;
    const picked = await b.pickFolder();
    if (!picked) return;
    const next = { ...settingsRef.current, watchFolderPath: picked };
    save(next);
    if (watchStatusRef.current.active && b.watchStart) {
      try {
        const st = await b.watchStart(picked, { outputDir: next.outputDir, ignoreExisting: true });
        setWatchStatus(st);
        showNotice(`Watching: ${basename(picked)}`);
      } catch (err) {
        showNotice(`Watch error: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  }, [save, showNotice]);

  const handleToggleWatch = useCallback(async () => {
    const b = bridge();
    if (!b?.watchStart || !b?.watchStop) return;
    if (watchStatusRef.current.active) {
      const st = await b.watchStop();
      setWatchStatus(st);
      showNotice('Watch Folder stopped.');
      return;
    }
    let folder = settingsRef.current.watchFolderPath;
    if (!folder) {
      const picked = await b.pickFolder();
      if (!picked) return;
      folder = picked;
      save({ ...settingsRef.current, watchFolderPath: picked });
    }
    try {
      const st = await b.watchStart(folder, { outputDir: settingsRef.current.outputDir, ignoreExisting: true });
      setWatchStatus(st);
      showNotice(`Watching: ${basename(folder)}`);
    } catch (err) {
      showNotice(`Watch error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [save, showNotice]);

  const handleToggleWatchPause = useCallback(async () => {
    const b = bridge();
    if (!b?.watchPause || !b?.watchResume) return;
    if (watchStatusRef.current.paused) {
      const st = await b.watchResume();
      setWatchStatus(st);
      showNotice('Watch Folder resumed.');
    } else {
      const st = await b.watchPause();
      setWatchStatus(st);
      showNotice('Watch Folder paused.');
    }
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
      const targetSettings = resolveJobSettings(s, target);
      const isOnnx = engineForModel(targetSettings.model, s.customOnnxModels || []) === 'onnx';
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
      const { thumb: _t, smallThumb: _st, outThumb: _ot, ...jobOnly } = target;
      try {
        await b.resumeJob({ ...jobOnly, status: 'queued', error: undefined }, s);
      } catch (err) {
        activeRunMetaRef.current = null;
        setRunning(false);
        showNotice(err instanceof Error ? err.message : String(err));
      }
    },
    [showNotice],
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
      const target = e.target as HTMLElement | null;
      const inInput = Boolean(target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));
      if (e.ctrlKey && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        void bridge()?.pickFiles().then((p) => p && addPaths(p));
      } else if (e.ctrlKey && e.key === ',') {
        e.preventDefault();
        setSettingsOpen((o) => !o);
      } else if (e.ctrlKey && e.key === 'Enter') {
        e.preventDefault();
        if (!settingsOpen) void runAll();
      } else if (!inInput && !e.ctrlKey && !e.metaKey && !e.altKey && (e.key.toLowerCase() === 'f' || e.key === 'F11')) {
        if (!settingsOpen && !cropPreviewOpen && itemsRef.current.length > 0) {
          e.preventDefault();
          setZenMode((z) => !z);
        }
      } else if (e.key === 'Escape') {
        if (modelGuideOpen) setModelGuideOpen(false);
        else if (settingsOpen) setSettingsOpen(false);
        else if (zenMode) setZenMode(false);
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
  }, [addPaths, cropPreviewOpen, modelGuideOpen, runAll, running, settingsOpen, zenMode]);

  const sel = useMemo(() => items.find((i) => i.id === selected) || items[0] || null, [items, selected]);
  const completedCount = items.filter((i) => i.status === 'done' || i.status === 'skipped').length;
  const compact = settings.density === 'compact';

  const isItemScope = editScope === 'item' && Boolean(sel);
  const selHasCustom = hasJobConfigOverride(sel);
  const itemLocked = isItemScope && sel?.status === 'running';
  const activeCfg = useMemo(
    () => (isItemScope && sel ? resolveJobSettings(settings, sel) : settings),
    [isItemScope, sel, settings],
  );

  const updateCfg = useCallback(
    (patch: Partial<Settings>) => {
      if (isItemScope && sel) {
        if (sel.status === 'running') return;
        const delta = pickJobConfigOverride(patch);
        if (!Object.keys(delta).length) return;
        setItems((prev) =>
          prev.map((it) => {
            if (it.id !== sel.id) return it;
            const nextOverride = { ...(it.configOverride || {}), ...delta };
            return {
              ...it,
              configOverride: nextOverride,
              output: computeJobOutputPath(it.input, settingsRef.current, { configOverride: nextOverride }),
            };
          }),
        );
      } else {
        save({ ...settingsRef.current, ...patch });
      }
    },
    [isItemScope, save, sel],
  );

  const resetSelectedOverride = useCallback(() => {
    if (!sel || sel.status === 'running') return;
    setItems((prev) =>
      prev.map((it) =>
        it.id === sel.id
          ? {
              ...it,
              configOverride: undefined,
              output: computeJobOutputPath(it.input, settingsRef.current, null),
            }
          : it,
      ),
    );
    showNotice('Image reset to shared global settings.');
  }, [sel, showNotice]);

  const applySelectedToAll = useCallback(() => {
    if (!sel) return;
    const ov = pickJobConfigOverride(resolveJobSettings(settingsRef.current, sel));
    const nextGlobal: Settings = { ...settingsRef.current, ...ov };
    setSettings(nextGlobal);
    void bridge()?.setSettings(nextGlobal);
    setItems((prev) =>
      prev.map((it) =>
        it.status === 'queued'
          ? {
              ...it,
              configOverride: undefined,
              output: computeJobOutputPath(it.input, nextGlobal, null),
            }
          : it,
      ),
    );
    setEditScope('global');
    showNotice('Applied this image’s settings to all queued images.');
  }, [sel, showNotice]);

  const visibleNcnnModels = useMemo(() => {
    if (installedNcnnIds === null) return NCNN_MODELS;
    return NCNN_MODELS.filter((m) => installedNcnnIds.includes(m.id) || m.id === activeCfg.model);
  }, [installedNcnnIds, activeCfg.model]);

  const activeEngine = engineForModel(activeCfg.model, settings.customOnnxModels || []);
  const activeMode = detectUpscaleMode(activeCfg, activeEngine);
  const activeModelSpec = resolveModel(activeCfg.model, settings.customOnnxModels || []);
  const activeOnnxStatus = onnxModels.find((m) => m.id === activeCfg.model);
  const engineBadgeReady = activeEngine === 'onnx' ? true : engineExists;
  const activeEngineLabel =
    activeEngine === 'onnx'
      ? `ONNX · ${activeCfg.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}`
      : 'NCNN/Vulkan';
  const toggleAdvanced = useCallback(() => {
    setAdvancedOpen((prev) => {
      const next = !prev;
      try {
        localStorage.setItem('xscalar.advancedOpen', next ? '1' : '0');
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);

  const finalScale = effectiveScale(activeCfg);
  const scaleLabel = activeCfg.postDownscale ? '4x→2x' : `${activeCfg.scale}x`;
  const queuedItems = useMemo(
    () => items.filter((it) => it.status === 'queued' || it.status === 'error' || it.status === 'cancelled'),
    [items],
  );
  const preRunQueueEta = useMemo(
    () =>
      estimateQueueDuration(queuedItems, settings, {
        customOnnxModels: settings.customOnnxModels || [],
        history,
      }),
    [queuedItems, settings, history],
  );
  const preRunSelectedEta = useMemo(
    () =>
      sel
        ? estimateJobDuration(sel.inStat, resolveJobSettings(settings, sel), {
            customOnnxModels: settings.customOnnxModels || [],
            history,
          })
        : null,
    [sel, settings, history],
  );
  const shownEta = isItemScope && preRunSelectedEta ? preRunSelectedEta : preRunQueueEta;
  const previewFilename = sel
    ? basename(computeJobOutputPath(sel.input, settings, sel))
    : formatOutputName('image', activeCfg.nameTemplate, {
        model: effectiveModelLabel(activeCfg),
        scale: finalScale,
        format: activeCfg.format,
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
      {/* Header (hidden in distraction-free Full View mode) */}
      {!zenMode && (
      <header
        className={`flex items-center gap-2 ${compact ? 'px-2.5 py-1.5' : 'px-3.5 py-2'} bg-gradient-to-b from-[#171613] to-[#131210] border-b border-[#2A2722] shrink-0 shadow-[0_1px_0_rgba(255,248,235,0.03)]`}
      >
        <div className="flex items-center gap-2 pr-1">
          <div className="w-6 h-6 rounded-md bg-gradient-to-br from-[#D97757] to-[#B8593A] grid place-items-center shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_2px_8px_rgba(217,119,87,0.3)] shrink-0">
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="#141311" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M3 13 13 3" />
              <path d="M8 3h5v5" />
              <path d="M3 3l2.5 2.5" />
              <path d="M10.5 10.5 13 13" />
            </svg>
          </div>
          <span className="text-[19px] leading-none font-serif-editorial font-semibold tracking-tight text-[#F3F1EB]">
            Xscala<span className="text-[#D97757]">R</span>
          </span>
        </div>
        <span className="px-2 py-0.5 rounded-full bg-[#D4A853]/12 border border-[#D4A853]/40 text-[10px] font-mono text-[#E0B96B] tracking-tight">
          {activeMode === 'auto'
            ? 'Auto · Edge Blend + Judge'
            : `${activeMode === 'quality' ? 'Quality' : activeMode === 'fast' ? 'Fast' : 'Custom'} · ${activeEngineLabel}`}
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

        <span className="text-[11px] font-mono text-[#A6A29A] mr-1 whitespace-nowrap">
          {items.length > 0 ? `${completedCount}/${items.length} done` : ''}
          {!running && preRunQueueEta && queuedItems.length > 0
            ? `${items.length > 0 ? ' · ' : ''}Est. ${preRunQueueEta.label}`
            : ''}
        </span>
        <button className={btn} onClick={() => void bridge()?.pickFiles().then((p) => p && addPaths(p))}>
          Open images
        </button>
        <button className={btn} onClick={() => void bridge()?.pickFolder().then((p) => (p ? addPaths([p]) : undefined))}>
          Folder
        </button>
        <button
          className={
            btn +
            ' btn-primary-glow !text-white font-semibold'
          }
          disabled={running || !items.length}
          onClick={() => void runAll()}
        >
          {running ? (paused ? 'Paused' : 'Upscaling…') : 'Upscale All'}
        </button>
        {running && (
          <>
            <button
              className={
                paused
                  ? btn + ' !border-[#E5A93C]/70 !bg-[#E5A93C]/15 !text-[#E5A93C]'
                  : btn
              }
              onClick={() =>
                void (paused ? bridge()?.resumeQueue?.() : bridge()?.pauseQueue?.())
              }
              title={paused ? 'Resume upscaling from next tile' : 'Pause upscaling after the current tile finishes'}
            >
              {paused ? 'Resume' : 'Pause'}
            </button>
            <button className={btn} onClick={() => void bridge()?.cancelQueue()}>
              Cancel
            </button>
          </>
        )}
        <div className="w-px h-4 bg-[#2A2824] mx-0.5 shrink-0" />
        <button className={btn} onClick={() => setSettingsOpen(true)} title="Settings (Ctrl+,)">
          Settings
        </button>
      </header>
      )}

      {/* Main 3-pane workspace */}
      <div className="flex-1 flex min-h-0">
        {!zenMode && (
        <QueueSidebar
          items={items}
          selectedId={sel?.id ?? null}
          history={history}
          running={running}
          compact={compact}
          customOnnxModels={settings.customOnnxModels || []}
          watchStatus={watchStatus}
          watchFolderPath={settings.watchFolderPath}
          onSelect={setSelected}
          onToggleWatch={() => void handleToggleWatch()}
          onToggleWatchPause={() => void handleToggleWatchPause()}
          onPickWatchFolder={() => void handlePickWatchFolder()}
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
          onRemoveHistoryItem={(target) => {
            const b = bridge();
            if (b?.removeHistory) {
              void b.removeHistory(target).then(setHistory);
            } else {
              setHistory((prev) =>
                target.id
                  ? prev.filter((e) => e.id !== target.id)
                  : prev.filter((_e, idx) => idx !== target.index),
              );
            }
          }}
          onClearHistory={() => void bridge()?.clearHistory().then(setHistory)}
        />
        )}

        {/* Center preview + log */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0">
          <CompareViewer
            beforeSrc={sel?.thumb}
            afterSrc={sel?.outThumb}
            beforeStat={sel?.inStat}
            afterStat={sel?.outStat}
            scaleLabel={scaleLabel}
            modelLabel={sel ? effectiveModelLabel(resolveJobSettings(settings, sel)) : effectiveModelLabel(activeCfg)}
            baseName={sel ? basename(sel.input) : undefined}
            status={sel?.status}
            compact={compact}
            zenMode={zenMode}
            onToggleZen={() => setZenMode((z) => !z)}
            onOpenCropPreview={sel ? () => setCropPreviewOpen(true) : undefined}
            onExportNotice={showNotice}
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

          {/* Draggable splitter to resize Engine Log (double-click resets height) */}
          {!zenMode && (
          <>
          <div
            role="separator"
            aria-orientation="horizontal"
            title="Drag to resize Engine Log (double-click to reset)"
            onPointerDown={(e) => {
              e.preventDefault();
              logDragRef.current = { startY: e.clientY, startH: logCollapsed ? 24 : logHeight };
              setResizingLog(true);
            }}
            onDoubleClick={() => {
              setLogCollapsed(false);
              setLogHeight(120);
            }}
            className={`h-1.5 shrink-0 cursor-row-resize border-t border-[#2A2824] transition-colors ${
              resizingLog ? 'bg-[#D97757]/60' : 'bg-[#181715] hover:bg-[#D97757]/40'
            }`}
          />

          <div
            style={{ height: logCollapsed ? 26 : logHeight }}
            className="shrink-0 bg-[#141311] flex flex-col min-h-0"
          >
            <div className="flex items-center justify-between px-3 py-1 shrink-0 border-b border-[#2A2824]/50">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setLogCollapsed((c) => !c)}
                  className="text-[9px] font-mono uppercase tracking-wider text-[#6E6A63] hover:text-[#ECEAE4] cursor-pointer"
                  title={logCollapsed ? 'Expand Engine Log' : 'Collapse Engine Log'}
                >
                  {logCollapsed ? '▸' : '▾'} Engine Log
                </button>
                {!!log.length && (
                  <span className="text-[9px] font-mono text-[#6E6A63]/70">({log.length})</span>
                )}
              </div>
              {!!log.length && (
                <button
                  onClick={() => setLog([])}
                  className="text-[9px] font-mono text-[#6E6A63] hover:text-[#A6A29A] cursor-pointer"
                >
                  clear
                </button>
              )}
            </div>
            {!logCollapsed && (
              <div className="flex-1 overflow-y-auto px-3 py-1.5 min-h-0">
                {!log.length && <div className="text-[10px] font-mono text-[#6E6A63]">Idle.</div>}
                {log.slice(-200).map((l, i) => (
                  <div key={i} className="text-[10px] font-mono text-[#A6A29A] whitespace-pre-wrap break-all leading-tight">
                    {l}
                  </div>
                ))}
                <div ref={logEndRef} />
              </div>
            )}
          </div>
          </>
          )}
        </main>

        {/* Right quick inspector */}
        {!zenMode && (
        <aside
          className={`${compact ? 'w-60 p-2.5 space-y-2.5' : 'w-64 p-3 space-y-2.5'} shrink-0 bg-[#131210] border-l border-[#2A2722] overflow-y-auto`}
        >
          <div className="flex items-center justify-between">
            <span className={labelCls}>Controls</span>
          </div>

          {sel && (
            <div className="space-y-1.5 -mt-1">
              <div className="flex rounded-md overflow-hidden border border-[#2A2824] bg-[#1A1917]">
                <button
                  onClick={() => setEditScope('global')}
                  className={`flex-1 py-1 text-[10px] font-mono cursor-pointer transition-colors ${
                    !isItemScope
                      ? 'bg-[#D97757]/20 text-[#D97757] font-semibold'
                      : 'text-[#A6A29A] hover:text-[#ECEAE4]'
                  }`}
                >
                  All images
                </button>
                <button
                  onClick={() => setEditScope('item')}
                  className={`flex-1 py-1 text-[10px] font-mono cursor-pointer transition-colors border-l border-[#2A2824] ${
                    isItemScope
                      ? 'bg-[#D97757]/20 text-[#D97757] font-semibold'
                      : 'text-[#A6A29A] hover:text-[#ECEAE4]'
                  }`}
                >
                  This image{selHasCustom ? ' ●' : ''}
                </button>
              </div>
              {isItemScope && (
                <div className="space-y-1 px-2 py-1.5 rounded bg-[#1A1917] border border-[#2A2824]">
                  <div className="text-[9.5px] font-mono text-[#ECEAE4] truncate" title={sel.input}>
                    {basename(sel.input)}
                  </div>
                  <div className="text-[9px] font-mono text-[#A6A29A]">
                    {itemLocked
                      ? 'Running — wait or cancel to edit'
                      : selHasCustom
                        ? 'Custom override active'
                        : 'Inheriting global — edit to override'}
                  </div>
                  <div className="flex gap-1 pt-0.5">
                    <button
                      className={btn + ' flex-1 justify-center !py-0.5 !text-[9.5px]'}
                      disabled={!selHasCustom || itemLocked}
                      onClick={resetSelectedOverride}
                    >
                      Use global
                    </button>
                    <button
                      className={btn + ' flex-1 justify-center !py-0.5 !text-[9.5px]'}
                      disabled={itemLocked}
                      onClick={applySelectedToAll}
                    >
                      Apply to all
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className={itemLocked ? 'opacity-50 pointer-events-none space-y-2.5' : 'space-y-2.5'}>
          <div className="studio-card rounded-lg p-2.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className={labelCls}>Recipes</span>
              <button
                type="button"
                onClick={() => {
                  setSavingRecipe((v) => !v);
                  setRecipeName('');
                }}
                className="text-[9.5px] font-mono text-[#A6A29A] hover:text-[#D97757] cursor-pointer"
              >
                {savingRecipe ? 'Cancel' : '+ Save'}
              </button>
            </div>
            {savingRecipe && (
              <div className="flex gap-1">
                <input
                  type="text"
                  className={fieldCls + ' !py-1 !text-[10.5px]'}
                  placeholder="Recipe name…"
                  value={recipeName}
                  onChange={(e) => setRecipeName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && recipeName.trim()) {
                      const next = createCustomRecipe(recipeName, activeCfg);
                      save({ ...settingsRef.current, customRecipes: [...(settingsRef.current.customRecipes || []), next] });
                      setSavingRecipe(false);
                      setRecipeName('');
                      showNotice(`Saved recipe "${next.name}".`);
                    }
                  }}
                />
                <button
                  type="button"
                  disabled={!recipeName.trim()}
                  className={btn + ' !py-1 !px-2 !text-[10px]'}
                  onClick={() => {
                    const next = createCustomRecipe(recipeName, activeCfg);
                    save({ ...settingsRef.current, customRecipes: [...(settingsRef.current.customRecipes || []), next] });
                    setSavingRecipe(false);
                    setRecipeName('');
                    showNotice(`Saved recipe "${next.name}".`);
                  }}
                >
                  Save
                </button>
              </div>
            )}
            <div className="flex flex-wrap gap-1">
              {[...BUILTIN_RECIPES, ...(settings.customRecipes || [])].map((r: RecipePreset) => {
                const active = isRecipeActive(r, activeCfg);
                return (
                  <button
                    key={r.id}
                    type="button"
                    title={r.description}
                    onClick={() => {
                      updateCfg(r.patch);
                      showNotice(`Applied recipe "${r.name}".`);
                    }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer transition-colors ${
                      active
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757] font-semibold'
                        : 'bg-[#1A1917] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4] hover:border-[#D97757]/50'
                    }`}
                  >
                    {r.name}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="studio-card rounded-lg p-2.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className={labelCls}>Mode</span>
              {activeMode === 'custom' && (
                <span className="text-[9.5px] font-mono px-1.5 py-px rounded bg-[#22211E] border border-[#312F2B] text-[#A6A29A]">
                  Custom
                </span>
              )}
            </div>
            <div className="grid grid-cols-3 rounded-md overflow-hidden border border-[#2A2824] bg-[#1A1917]">
              {(['fast', 'quality', 'auto'] as const).map((m, idx) => {
                const selected = activeMode === m;
                const activeCls =
                  m === 'auto'
                    ? 'bg-[#D4A853]/20 text-[#D4A853] font-semibold'
                    : m === 'quality'
                      ? 'bg-[#D97757]/20 text-[#D97757] font-semibold'
                      : 'bg-[#6B9E78]/20 text-[#6B9E78] font-semibold';
                return (
                  <button
                    key={m}
                    onClick={() => updateCfg(getUpscaleModePatch(m))}
                    className={`py-1.5 text-[11px] font-medium cursor-pointer transition-colors ${
                      idx > 0 ? 'border-l border-[#2A2824]' : ''
                    } ${selected ? activeCls : 'text-[#A6A29A] hover:text-[#ECEAE4]'}`}
                  >
                    {UPSCALE_MODE_INFO[m].label}
                  </button>
                );
              })}
            </div>
            <p className="text-[10px] text-[#A6A29A] leading-snug">
              {activeMode === 'custom'
                ? 'Custom advanced settings active. Pick Fast, Quality, or Auto above to simplify.'
                : UPSCALE_MODE_INFO[activeMode].summary}
            </p>
            {shownEta && (
              <div className="space-y-1">
                <div
                  className="flex items-center justify-between gap-2 px-2 py-1 rounded-md bg-[#1A1917] border border-[#2A2824]"
                  title={`Range: ~${formatDuration(shownEta.lowSeconds)}–${formatDuration(shownEta.highSeconds)}${shownEta.tiles > 0 ? ` · ${shownEta.tiles} tiles` : ''} · ${shownEta.basis === 'calibrated' ? `calibrated from ${shownEta.sampleCount} recent run(s)` : 'heuristic estimate (improves after first run)'}`}
                >
                  <span className="text-[10px] font-mono text-[#A6A29A]">
                    {isItemScope ? 'Est. image' : `Est. (${queuedItems.length})`}
                  </span>
                  <span className="text-[10.5px] font-mono text-[#ECEAE4] font-medium">
                    {shownEta.label}
                    <span className="ml-1 text-[9px] font-normal text-[#6E6A63]">
                      {shownEta.basis === 'calibrated' ? 'cal.' : 'est.'}
                    </span>
                  </span>
                </div>
                {shownEta.seconds >= 300 && (activeCfg.qualityMode || activeCfg.tta) && (
                  <p className="text-[9.5px] font-mono text-amber-300/90 leading-snug px-0.5">
                    ⚠ {shownEta.tiles} tiles with Quality (TTA) — try Fast for much quicker results.
                  </p>
                )}
              </div>
            )}
          </div>

          <div className={`studio-card rounded-lg p-2.5 ${activeCfg.autoMode ? 'opacity-50' : ''}`}>
            <div className="flex items-center justify-between gap-2">
              <div className={labelCls}>Model</div>
              <div className="flex items-center gap-1.5">
                {activeCfg.autoMode && (
                  <span className="text-[9.5px] font-mono text-[#D4A853]">Auto picks 2</span>
                )}
                <button
                  type="button"
                  onClick={() => setModelGuideOpen(true)}
                  className="text-[9.5px] font-mono text-[#A6A29A] hover:text-[#D97757] cursor-pointer"
                  title="Open plain-English Model Guide"
                >
                  Guide
                </button>
              </div>
            </div>
            <select
              className={fieldCls + ' mt-1'}
              value={activeCfg.model}
              onChange={(e) => updateCfg({ model: e.target.value })}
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
            {(() => {
              const g = getModelGuideEntry(activeCfg.model);
              return g ? (
                <div className="mt-1 text-[9.5px] text-[#8D887F] leading-snug">
                  <span className="text-[#D4A853] font-medium">Best for:</span> {g.bestFor}
                </div>
              ) : null;
            })()}
            {activeModelSpec?.slowWarning && (
              <div className="mt-1 px-2 py-1 rounded bg-amber-400/10 border border-amber-400/35 text-[9.5px] font-mono text-amber-300 leading-snug">
                ⚠ {activeModelSpec.slowWarning}
              </div>
            )}
            {activeEngine === 'ncnn' && installedNcnnIds !== null && !installedNcnnIds.includes(activeCfg.model) && (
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

          <div className="studio-card rounded-lg p-2.5 space-y-1.5">
            {(() => {
              const activeFinish = detectFinishPreset(activeCfg);
              const finishInfo = FINISH_PRESETS.find((p) => p.id === activeFinish);
              return (
                <>
                  <div className="flex items-center justify-between">
                    <span className={labelCls}>Finish</span>
                    {activeFinish === 'custom' && (
                      <span className="text-[9px] font-mono px-1.5 py-px rounded bg-[#22211E] border border-[#312F2B] text-[#A6A29A]">
                        Custom
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {FINISH_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => updateCfg(p.patch)}
                        className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer transition-colors ${
                          activeFinish === p.id
                            ? 'bg-[#D97757]/18 border-[#D97757]/60 text-[#E58A6B] font-semibold'
                            : 'bg-[#1A1917] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                  <p className="text-[9.5px] text-[#8D887F] leading-snug">
                    {finishInfo ? finishInfo.summary : 'Custom sliders active — pick a preset above to simplify.'}
                  </p>
                </>
              );
            })()}
          </div>

          <div className="studio-card rounded-lg p-2.5">
            <div className="flex items-center justify-between">
              <div className={labelCls}>Scale</div>
              {activeCfg.postDownscale && (
                <button
                  onClick={() => updateCfg({ postDownscale: false })}
                  title="Click to turn off 4x→2x post-downscale"
                  className="text-[9.5px] font-mono px-1.5 py-px rounded bg-[#D97757]/15 border border-[#D97757]/40 text-[#D97757] hover:bg-[#D97757]/25 cursor-pointer"
                >
                  4x→2x ×
                </button>
              )}
            </div>
            <div className="flex gap-1 mt-1">
              {([2, 3, 4] as const).map((s) => (
                <button
                  key={s}
                  onClick={() => updateCfg({ scale: s, postDownscale: false })}
                  className={`flex-1 py-1 rounded-md text-[11px] font-mono border cursor-pointer ${
                    !activeCfg.postDownscale && activeCfg.scale === s
                      ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                      : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
                  }`}
                >
                  {s}x
                </button>
              ))}
            </div>
          </div>

          <div className="studio-card rounded-lg p-2.5">
            <div className={labelCls}>Format</div>
            <select
              className={fieldCls + ' mt-1'}
              value={activeCfg.format}
              onChange={(e) => updateCfg({ format: e.target.value as Format })}
            >
              <option value="png">png</option>
              <option value="jpg">jpg</option>
              <option value="webp">webp</option>
            </select>
            {activeCfg.format === 'jpg' && (
              <div className="mt-2 space-y-1">
                <div className="flex items-center justify-between text-[10px] font-mono text-[#A6A29A]">
                  <span>JPG quality</span>
                  <span className="text-[#ECEAE4]">{clampJpgQuality(activeCfg.jpgQuality)}%</span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={100}
                  step={1}
                  value={clampJpgQuality(activeCfg.jpgQuality)}
                  onChange={(e) => updateCfg({ jpgQuality: clampJpgQuality(Number(e.target.value)) })}
                  className="w-full accent-[#D97757] cursor-pointer"
                />
              </div>
            )}
          </div>

          <div className="studio-card rounded-lg p-2.5">
            <div className={labelCls}>Output</div>
            <div className="text-[10px] font-mono text-[#A6A29A] break-all mt-1">
              {activeCfg.outputDir || 'same folder as input'}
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
                onClick={() => void bridge()?.pickFolder().then((p) => p && updateCfg({ outputDir: p }))}
              >
                Folder…
              </button>
              <button
                className={btn}
                disabled={!activeCfg.outputDir}
                onClick={() => updateCfg({ outputDir: '' })}
              >
                Reset
              </button>
            </div>
            <label className="flex items-center gap-2 mt-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={activeCfg.skipExisting}
                onChange={(e) => updateCfg({ skipExisting: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#A6A29A]">Skip existing outputs</span>
            </label>
          </div>

          <div className="border-t border-[#2A2824] pt-2.5">
            <button
              type="button"
              onClick={toggleAdvanced}
              className="w-full flex items-center justify-between text-[10.5px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer select-none py-0.5"
            >
              <span>{advancedOpen ? '▾' : '▸'} Advanced settings</span>
              {!advancedOpen && (
                <span className="text-[9.5px] text-[#6E6A63]">
                  {[
                    activeEngine === 'onnx' ? 'ONNX' : 'NCNN',
                    hasPreProcess(activeCfg) ? 'Pre' : null,
                    hasPostPolish(activeCfg) ? 'Polish' : null,
                    activeCfg.ensembleEnabled && !activeCfg.autoMode ? 'Blend' : null,
                    activeCfg.faceRestore ? 'Face' : null,
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </span>
              )}
            </button>

            {advancedOpen && (
              <div className="mt-2.5 space-y-3">
          <div className={activeCfg.autoMode ? 'opacity-50 space-y-3' : 'space-y-3'}>
          <div>
            <div className={labelCls}>Engine</div>
            {activeEngine === 'onnx' ? (
              <>
                <div className="text-[10px] font-mono break-all my-1 text-[#6B9E78]">
                  ONNX Runtime · {activeCfg.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}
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
          </div>

          <label className="flex items-center gap-2 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={activeCfg.postDownscale}
              onChange={(e) => updateCfg({ postDownscale: e.target.checked })}
              className="accent-[#D97757] w-3.5 h-3.5"
            />
            <span className="text-[11px] text-[#A6A29A]">4x → 2x post-downscale</span>
          </label>

          {activeEngine === 'onnx' ? (
            <div>
              <div className={labelCls}>ONNX Tile & Provider</div>
              <div className="mt-1">
                <select
                  className={fieldCls + ' !py-1'}
                  value={activeCfg.onnxProvider}
                  onChange={(e) => updateCfg({ onnxProvider: e.target.value as OnnxProvider })}
                >
                  <option value="dml">DirectML (GPU)</option>
                  <option value="cpu">CPU fallback</option>
                </select>
              </div>
              <div className="flex flex-wrap gap-1 mt-1.5">
                {ONNX_TILE_OPTIONS.map((t) => (
                  <button
                    key={t}
                    onClick={() => updateCfg({ onnxTileSize: t })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      activeCfg.onnxTileSize === t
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
                    onClick={() => updateCfg({ onnxOverlap: ov })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      activeCfg.onnxOverlap === ov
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
                    onClick={() => updateCfg({ tileSize: preset })}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                      activeCfg.tileSize === preset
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
                  value={activeCfg.threads}
                  onChange={(e) => updateCfg({ threads: e.target.value })}
                  onBlur={(e) => updateCfg({ threads: normalizeThreads(e.target.value) })}
                />
              </div>
              <div className="space-y-1 mt-2">
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={activeCfg.qualityMode}
                    onChange={(e) =>
                      updateCfg({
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
                    checked={activeCfg.overlappedTiling || activeCfg.qualityMode}
                    disabled={activeCfg.qualityMode}
                    onChange={(e) => updateCfg({ overlappedTiling: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">
                    Overlapped tiling ({activeCfg.qualityMode ? 64 : activeCfg.tileOverlap}px)
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={activeCfg.shiftedPass}
                    onChange={(e) => updateCfg({ shiftedPass: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">Shifted Pass 2 (blend)</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={activeCfg.tta || activeCfg.qualityMode}
                    disabled={activeCfg.qualityMode}
                    onChange={(e) => updateCfg({ tta: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-[11px] text-[#A6A29A]">TTA quality mode (-x)</span>
                </label>
              </div>
            </div>
          )}

          <div className={activeCfg.autoMode ? 'opacity-50' : ''}>
            <div className={labelCls}>Ensemble Blend</div>
            <label className="flex items-center gap-2 mt-1 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={activeCfg.ensembleEnabled}
                onChange={(e) => updateCfg({ ensembleEnabled: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#ECEAE4]">Blend two models</span>
            </label>
            {activeCfg.ensembleEnabled && (
              <div className="mt-1.5 space-y-1.5">
                <select
                  className={fieldCls + ' !py-1'}
                  value={activeCfg.ensembleSecondaryModel}
                  onChange={(e) => updateCfg({ ensembleSecondaryModel: e.target.value })}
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
                {activeCfg.ensembleSecondaryModel === activeCfg.model ? (
                  <div className="text-[9.5px] font-mono text-amber-300">
                    Pick a different secondary model to blend.
                  </div>
                ) : (
                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                      <span>Primary {Math.round(clampEnsembleWeight(activeCfg.ensembleWeight) * 100)}%</span>
                      <span>Secondary {100 - Math.round(clampEnsembleWeight(activeCfg.ensembleWeight) * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={Math.round(clampEnsembleWeight(activeCfg.ensembleWeight) * 100)}
                      onChange={(e) => updateCfg({ ensembleWeight: Number(e.target.value) / 100 })}
                      className="w-full accent-[#D97757] cursor-pointer"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="space-y-1.5 pt-1 border-t border-[#2A2824]/60">
            <button
              type="button"
              onClick={() => setPolishSlidersOpen((v) => !v)}
              className="w-full flex items-center justify-between text-[10px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer py-0.5"
            >
              <span>{polishSlidersOpen ? '▾' : '▸'} Fine-tune cleanup & polish</span>
              <span className="text-[9px] text-[#6E6A63] capitalize">{detectFinishPreset(activeCfg)}</span>
            </button>
            {polishSlidersOpen && (
            <div className="space-y-2 pt-1">
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={Boolean(activeCfg.preDeblock)}
                onChange={(e) => updateCfg({ preDeblock: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#ECEAE4]">JPEG de-block (pre)</span>
            </label>
            <div className="space-y-0.5">
              <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                <span>Denoise (pre)</span>
                <span className="text-[#ECEAE4]">{clampPct(activeCfg.preDenoise)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={clampPct(activeCfg.preDenoise)}
                onChange={(e) => updateCfg({ preDenoise: Number(e.target.value) })}
                className="w-full accent-[#D97757] cursor-pointer"
              />
            </div>
            <div className="space-y-0.5">
              <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                <span>Deblur (pre)</span>
                <span className="text-[#ECEAE4]">{clampPct(activeCfg.preDeblur)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={clampPct(activeCfg.preDeblur)}
                onChange={(e) => updateCfg({ preDeblur: Number(e.target.value) })}
                className="w-full accent-[#D97757] cursor-pointer"
              />
            </div>
            <label className="flex items-center gap-2 cursor-pointer select-none pt-1">
              <input
                type="checkbox"
                checked={Boolean(activeCfg.postColorMatch)}
                onChange={(e) => updateCfg({ postColorMatch: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#ECEAE4]">Color match original (post)</span>
            </label>
            <div className="space-y-0.5">
              <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                <span>Sharpen (post)</span>
                <span className="text-[#ECEAE4]">{clampPct(activeCfg.postSharpen)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={clampPct(activeCfg.postSharpen)}
                onChange={(e) => updateCfg({ postSharpen: Number(e.target.value) })}
                className="w-full accent-[#D97757] cursor-pointer"
              />
            </div>
            <div className="space-y-0.5">
              <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                <span>Film grain (post)</span>
                <span className="text-[#ECEAE4]">{clampPct(activeCfg.postGrain)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={clampPct(activeCfg.postGrain)}
                onChange={(e) => updateCfg({ postGrain: Number(e.target.value) })}
                className="w-full accent-[#D97757] cursor-pointer"
              />
            </div>
            </div>
            )}
          </div>

          <div>
            <div className={labelCls}>Face Fix (Blurry Only)</div>
            <label className="flex items-center gap-2 mt-1 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={activeCfg.faceRestore}
                onChange={(e) => updateCfg({ faceRestore: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5"
              />
              <span className="text-[11px] text-[#ECEAE4]">Fix blurry / tiny faces</span>
            </label>
            <p className="text-[9.5px] text-[#8D887F] mt-1 leading-snug">
              Leave off on sharp photos — can smooth away freckles, pores, and natural skin.
            </p>
            {activeCfg.faceRestore && (
              <div className="mt-1.5 space-y-1.5">
                <select
                  className={fieldCls + ' !py-1'}
                  value={activeCfg.faceRestoreModel}
                  onChange={(e) => updateCfg({ faceRestoreModel: e.target.value as FaceRestoreModelId })}
                >
                  {FACE_RESTORE_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.displayName}{m.nonCommercial ? ' (NC)' : ''}
                    </option>
                  ))}
                </select>
                <div className="space-y-0.5">
                  <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                    <span>Strength</span>
                    <span className="text-[#ECEAE4]">{Math.round(clampFaceStrength(activeCfg.faceRestoreStrength) * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={Math.round(clampFaceStrength(activeCfg.faceRestoreStrength) * 100)}
                    onChange={(e) => updateCfg({ faceRestoreStrength: Number(e.target.value) / 100 })}
                    className="w-full accent-[#D97757] cursor-pointer"
                  />
                </div>
                {activeCfg.faceRestoreModel === 'codeformer' && (
                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                      <span>Fidelity (w)</span>
                      <span className="text-[#ECEAE4]">{clampCodeformerFidelity(activeCfg.codeformerFidelity).toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={Math.round(clampCodeformerFidelity(activeCfg.codeformerFidelity) * 100)}
                      onChange={(e) => updateCfg({ codeformerFidelity: Number(e.target.value) / 100 })}
                      className="w-full accent-[#D97757] cursor-pointer"
                    />
                  </div>
                )}
                {faceDownload &&
                  (faceDownload.stage === 'downloading' || faceDownload.stage === 'verifying') && (
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[9px] font-mono text-[#A6A29A]">
                        <span>{faceDownload.stage === 'verifying' ? 'Verifying…' : `Downloading ${faceDownload.percent}%`}</span>
                        <button
                          onClick={() => void bridge()?.cancelFaceDownload?.()}
                          className="text-amber-300 hover:underline cursor-pointer"
                        >
                          cancel
                        </button>
                      </div>
                      <div className="h-1 rounded-full bg-[#141311] overflow-hidden">
                        <div className="h-full bg-[#D97757]" style={{ width: `${Math.max(4, faceDownload.percent)}%` }} />
                      </div>
                    </div>
                  )}
              </div>
            )}
          </div>
              </div>
            )}
          </div>
          </div>
        </aside>
        )}
      </div>

      {cropPreviewOpen && sel && sel.thumb && (
        <CropPreviewModal
          inputPath={sel.input}
          imageSrc={sel.thumb}
          imageStat={sel.inStat}
          settings={activeCfg}
          installedNcnnIds={installedNcnnIds}
          queueRunning={running}
          onApplyVariant={(variant, scope) => {
            const patch = {
              model: variant.model,
              faceRestore: variant.faceRestore,
              faceRestoreModel: variant.faceRestoreModel,
              faceRestoreStrength: variant.faceRestoreStrength,
              codeformerFidelity: variant.codeformerFidelity,
            };
            if (scope === 'item') {
              setEditScope('item');
              setItems((prev) =>
                prev.map((it) => {
                  if (it.id !== sel.id) return it;
                  const nextOverride = { ...(it.configOverride || {}), ...pickJobConfigOverride(patch) };
                  return {
                    ...it,
                    configOverride: nextOverride,
                    output: computeJobOutputPath(it.input, settingsRef.current, { configOverride: nextOverride }),
                  };
                }),
              );
              showNotice(`Applied ${variant.model} to ${basename(sel.input)}.`);
            } else {
              save({ ...settingsRef.current, ...patch });
              showNotice(`Applied ${variant.model} to global settings.`);
            }
          }}
          onClose={() => setCropPreviewOpen(false)}
        />
      )}

      {modelGuideOpen && (
        <ModelGuideModal
          activeModelId={activeCfg.model}
          autoMode={activeCfg.autoMode}
          installedNcnnIds={installedNcnnIds}
          onnxModels={onnxModels}
          onSelectModel={(modelId) => {
            updateCfg({ model: modelId, autoMode: false });
            showNotice(`Selected model: ${resolveModel(modelId)?.displayName || modelId}`);
          }}
          onEnableAutoMode={() => {
            updateCfg(getUpscaleModePatch('auto'));
            showNotice('Auto Mode enabled.');
          }}
          onClose={() => setModelGuideOpen(false)}
        />
      )}

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          onOpenModelGuide={() => setModelGuideOpen(true)}
          engineExists={engineExists}
          running={running}
          watchStatus={watchStatus}
          onPickWatchFolder={() => void handlePickWatchFolder()}
          onToggleWatch={() => void handleToggleWatch()}
          onToggleWatchPause={() => void handleToggleWatchPause()}
          downloadProgress={downloadProgress}
          downloading={downloading}
          onnxModels={onnxModels}
          installedNcnnIds={installedNcnnIds}
          onnxDownload={onnxDownload}
          faceModels={faceModels}
          faceDownload={faceDownload}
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
          onDownloadFaceModel={(id) => {
            void bridge()
              ?.downloadFaceModel?.(id)
              .then((r) => {
                setFaceModels(r.models);
                showNotice('Face restore model downloaded & verified.');
              })
              .catch((err) => showNotice(`Face download error: ${err instanceof Error ? err.message : err}`));
          }}
          onCancelFaceDownload={() => void bridge()?.cancelFaceDownload?.()}
          onDeleteFaceModel={(id) => {
            void bridge()
              ?.deleteFaceModel?.(id)
              .then((r) => {
                setFaceModels(r.models);
                showNotice('Face restore model removed.');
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
