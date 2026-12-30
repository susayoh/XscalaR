import { useEffect, useState } from 'react';
import {
  clampEnsembleWeight,
  clampJpgQuality,
  clampOverlap,
  detectUpscaleMode,
  effectiveModelLabel,
  effectiveScale,
  formatBytes,
  formatOutputName,
  getUpscaleModePatch,
  NAME_TEMPLATE_PRESETS,
  normalizeThreads,
  OVERLAP_PRESETS,
  THREAD_PRESETS,
  TILE_PRESETS,
  UPSCALE_MODE_INFO,
} from '../lib/engine';
import type { Density, Format, Settings } from '../lib/engine';
import {
  ALL_FACE_MODELS,
  clampCodeformerFidelity,
  clampFaceStrength,
  FACE_RESTORE_MODELS,
} from '../lib/face-restore';
import type { FaceRestoreModelId } from '../lib/face-restore';
import {
  engineForModel,
  listAllModels,
  NCNN_MODELS,
  ONNX_MODELS,
  ONNX_OVERLAP_OPTIONS,
  ONNX_PRESETS,
  ONNX_TILE_OPTIONS,
  resolveModel,
} from '../lib/models';
import type { OnnxProvider } from '../lib/models';
import type {
  DiskUsageReport,
  EngineDetectionResult,
  EngineDownloadProgress,
  OnnxDownloadProgress,
  OnnxModelStatus,
  WatchFolderStatus,
} from '../vite-env';

interface SettingsModalProps {
  settings: Settings;
  engineExists: boolean;
  running?: boolean;
  watchStatus?: WatchFolderStatus;
  onPickWatchFolder?: () => void;
  onToggleWatch?: () => void;
  onToggleWatchPause?: () => void;
  downloadProgress: EngineDownloadProgress | null;
  downloading: boolean;
  onnxModels: OnnxModelStatus[];
  installedNcnnIds: string[] | null;
  onnxDownload: OnnxDownloadProgress | null;
  faceModels: OnnxModelStatus[];
  faceDownload: OnnxDownloadProgress | null;
  onSave: (next: Settings) => void;
  onClose: () => void;
  onPickExe: () => void;
  onDetectEngine: () => Promise<EngineDetectionResult | null>;
  onDownloadEngine: () => void;
  onCancelDownload: () => void;
  onDownloadOnnx: (modelId: string) => void;
  onCancelOnnxDownload: () => void;
  onDeleteOnnx: (modelId: string) => void;
  onDownloadFaceModel: (modelId: string) => void;
  onCancelFaceDownload: () => void;
  onDeleteFaceModel: (modelId: string) => void;
  onAddCustomOnnx: () => Promise<{ srcPath: string; fileName: string } | null>;
  onConfirmCustomOnnx: (srcPath: string, scale: 2 | 3 | 4, displayName: string) => Promise<void>;
  onPickOutputFolder: () => void;
}

const sectionCard = 'bg-[#181715] border border-[#2A2824] rounded-lg p-4 space-y-3';
const sectionTitle = 'text-[11px] font-mono uppercase tracking-wider text-[#D97757] font-semibold';
const fieldCls =
  'w-full px-2.5 py-1.5 text-xs font-mono text-[#ECEAE4] bg-[#141311] border border-[#2A2824] rounded-md';
const btnCls =
  'inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const primaryBtnCls =
  'inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#D97757] hover:bg-[#E28769] border border-[#D97757] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';

export function SettingsModal({
  settings,
  engineExists,
  running = false,
  watchStatus,
  onPickWatchFolder,
  onToggleWatch,
  onToggleWatchPause,
  downloadProgress,
  downloading,
  onnxModels,
  installedNcnnIds,
  onnxDownload,
  faceModels,
  faceDownload,
  onSave,
  onClose,
  onPickExe,
  onDetectEngine,
  onDownloadEngine,
  onCancelDownload,
  onDownloadOnnx,
  onCancelOnnxDownload,
  onDeleteOnnx,
  onDownloadFaceModel,
  onCancelFaceDownload,
  onDeleteFaceModel,
  onAddCustomOnnx,
  onConfirmCustomOnnx,
  onPickOutputFolder,
}: SettingsModalProps) {
  const [candidates, setCandidates] = useState<string[] | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [pendingCustom, setPendingCustom] = useState<{ srcPath: string; fileName: string; scale: 2 | 3 | 4; name: string } | null>(null);
  const [diskUsage, setDiskUsage] = useState<DiskUsageReport | null>(null);
  const [cleaningTemp, setCleaningTemp] = useState(false);
  const [cleanupMsg, setCleanupMsg] = useState<string | null>(null);

  const refreshDiskUsage = async () => {
    const res = await window.xscalar?.getDiskUsage?.();
    if (res) setDiskUsage(res);
  };

  useEffect(() => {
    void refreshDiskUsage();
  }, []);

  const handleCleanupTemp = async () => {
    const b = window.xscalar;
    if (!b?.cleanupTempFiles) return;
    setCleaningTemp(true);
    setCleanupMsg(null);
    try {
      const res = await b.cleanupTempFiles();
      setDiskUsage(res.usage);
      const protectedNote =
        res.skippedProtected && res.skippedProtected > 0
          ? ` (kept ${res.skippedProtected} active resume dir${res.skippedProtected === 1 ? '' : 's'})`
          : '';
      setCleanupMsg(
        res.removedEntries > 0
          ? `Cleaned ${res.removedEntries} item${res.removedEntries === 1 ? '' : 's'} (freed ${formatBytes(res.freedBytes)})${protectedNote}.`
          : `Temp directory is already clean${protectedNote}.`,
      );
    } catch (err) {
      setCleanupMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setCleaningTemp(false);
    }
  };

  const selectedSpec = resolveModel(settings.model, settings.customOnnxModels || []);
  const selectedEngine = engineForModel(settings.model, settings.customOnnxModels || []);
  const allOnnxSpecs = listAllModels(settings.customOnnxModels || []).filter((m) => m.engine === 'onnx');
  const visibleNcnnModels =
    installedNcnnIds === null
      ? NCNN_MODELS
      : NCNN_MODELS.filter((m) => installedNcnnIds.includes(m.id) || m.id === settings.model);

  const runDetect = async () => {
    setDetecting(true);
    try {
      const res = await onDetectEngine();
      setCandidates(res ? res.candidates : []);
    } finally {
      setDetecting(false);
    }
  };

  const sampleName = formatOutputName('sample_photo', settings.nameTemplate, {
    model: effectiveModelLabel(settings),
    scale: effectiveScale(settings),
    format: settings.format,
  });

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-[2px] flex items-center justify-center p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-3xl max-h-[88vh] flex flex-col bg-[#1A1917] border border-[#312F2B] rounded-xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 bg-[#141311] border-b border-[#2A2824]">
          <div>
            <h2 className="text-lg font-serif-editorial font-semibold text-[#ECEAE4]">
              Settings
            </h2>
            <p className="text-[11px] font-mono text-[#A6A29A]">
              Persisted automatically to application userData
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 rounded-full bg-[#6B9E78]/15 border border-[#6B9E78]/40 text-[10px] font-mono text-[#6B9E78]">
              Auto-saved
            </span>
            <button className={btnCls} onClick={onClose}>
              Done (Esc)
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {/* Engine section */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between">
              <span className={sectionTitle}>Real-ESRGAN Engine</span>
              <span
                className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                  engineExists
                    ? 'text-[#6B9E78] border-[#6B9E78]/50 bg-[#6B9E78]/10'
                    : 'text-amber-300 border-amber-400/40 bg-amber-400/10'
                }`}
              >
                {engineExists ? 'Ready' : settings.exePath ? 'File not found' : 'Not configured'}
              </span>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[#A6A29A]">Executable path</label>
              <input
                type="text"
                className={fieldCls}
                value={settings.exePath}
                placeholder="realesrgan-ncnn-vulkan.exe"
                onChange={(e) => onSave({ ...settings, exePath: e.target.value })}
              />
            </div>

            <div className="flex flex-wrap gap-2">
              <button className={btnCls} onClick={runDetect} disabled={detecting}>
                {detecting ? 'Scanning…' : 'Auto-detect'}
              </button>
              <button className={btnCls} onClick={onPickExe}>
                Browse exe…
              </button>
              {!downloading ? (
                <button className={primaryBtnCls} onClick={onDownloadEngine}>
                  Download engine
                </button>
              ) : (
                <button className={btnCls} onClick={onCancelDownload}>
                  Cancel download
                </button>
              )}
            </div>

            {downloadProgress && (
              <div className="space-y-1.5 pt-1">
                <div className="flex items-center justify-between text-[10px] font-mono text-[#A6A29A]">
                  <span>{downloadProgress.message || downloadProgress.stage}</span>
                  <span>
                    {downloadProgress.totalBytes
                      ? `${formatBytes(downloadProgress.receivedBytes)} / ${formatBytes(downloadProgress.totalBytes)} (${downloadProgress.percent}%)`
                      : downloadProgress.stage === 'extracting'
                        ? 'Extracting…'
                        : `${downloadProgress.percent}%`}
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-[#141311] border border-[#2A2824] overflow-hidden">
                  <div
                    className={`h-full transition-all duration-150 ${
                      downloadProgress.stage === 'error'
                        ? 'bg-rose-500'
                        : downloadProgress.stage === 'done'
                          ? 'bg-[#6B9E78]'
                          : 'bg-[#D97757]'
                    }`}
                    style={{ width: `${Math.max(4, Math.min(100, downloadProgress.percent))}%` }}
                  />
                </div>
              </div>
            )}

            {candidates !== null && (
              <div className="pt-1 space-y-1">
                {candidates.length === 0 ? (
                  <p className="text-[11px] font-mono text-[#A6A29A]">
                    No local installs found in userData/engine, ./engine, PATH, or drive roots. Use Browse or Download engine.
                  </p>
                ) : (
                  <>
                    <div className="text-[10px] font-mono text-[#A6A29A]">
                      Detected {candidates.length} candidate{candidates.length === 1 ? '' : 's'}:
                    </div>
                    <div className="space-y-1">
                      {candidates.map((c) => (
                        <button
                          key={c}
                          onClick={() => onSave({ ...settings, exePath: c })}
                          className={`w-full text-left px-2.5 py-1.5 rounded border text-[11px] font-mono truncate transition-colors ${
                            settings.exePath === c
                              ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#ECEAE4]'
                              : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4] hover:border-[#312F2B]'
                          }`}
                        >
                          {c}
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}

            <p className="text-[10px] text-[#6E6A63]">
              “Download engine” fetches the official Windows release zip (v0.2.5.0) from xinntao/Real-ESRGAN into{' '}
              <span className="font-mono text-[#A6A29A]">userData/engine</span>. Keep the <span className="font-mono">models/</span> folder alongside the exe.
            </p>
          </section>

          {/* Defaults section */}
          <section className={sectionCard}>
            <span className={sectionTitle}>Default Processing</span>
            {(() => {
              const mode = detectUpscaleMode(settings, selectedEngine);
              return (
                <div className="space-y-1.5 pb-2 border-b border-[#2A2824]/70">
                  <div className="flex items-center justify-between">
                    <label className="text-[11px] text-[#A6A29A]">Simple Mode</label>
                    {mode === 'custom' && (
                      <span className="text-[9.5px] font-mono px-1.5 py-px rounded bg-[#141311] border border-[#2A2824] text-[#A6A29A]">
                        Custom
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-3 rounded-md overflow-hidden border border-[#2A2824] bg-[#141311] max-w-sm">
                    {(['fast', 'quality', 'auto'] as const).map((m, idx) => {
                      const active = mode === m;
                      const activeCls =
                        m === 'auto'
                          ? 'bg-[#D4A853]/20 text-[#D4A853] font-semibold'
                          : m === 'quality'
                            ? 'bg-[#D97757]/20 text-[#D97757] font-semibold'
                            : 'bg-[#6B9E78]/20 text-[#6B9E78] font-semibold';
                      return (
                        <button
                          key={m}
                          onClick={() => onSave({ ...settings, ...getUpscaleModePatch(m) })}
                          className={`py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                            idx > 0 ? 'border-l border-[#2A2824]' : ''
                          } ${active ? activeCls : 'text-[#A6A29A] hover:text-[#ECEAE4]'}`}
                        >
                          {UPSCALE_MODE_INFO[m].label}
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[10px] text-[#6E6A63]">
                    {mode === 'custom'
                      ? 'Custom settings active. Click Fast, Quality, or Auto to apply a clean preset.'
                      : UPSCALE_MODE_INFO[mode].summary}
                  </p>
                </div>
              );
            })()}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Model (engine auto-selected)</label>
                <select
                  className={fieldCls}
                  value={settings.model}
                  onChange={(e) => onSave({ ...settings, model: e.target.value })}
                >
                  <optgroup label="ONNX Runtime (DirectML / CPU)">
                    {ONNX_MODELS.map((m) => (
                      <option key={m.id} value={m.id}>
                        [ONNX] {m.displayName}{m.nonCommercial ? ' (NC)' : ''}
                      </option>
                    ))}
                    {(settings.customOnnxModels || []).map((m) => (
                      <option key={m.id} value={m.id}>
                        [ONNX Custom] {m.displayName} ({m.scale}x)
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
                {selectedSpec && (
                  <p className="text-[10px] text-[#6E6A63]">
                    <span className="font-mono text-[#A6A29A]">{selectedSpec.engine.toUpperCase()}</span> · {selectedSpec.architecture} ·{' '}
                    <span className={selectedSpec.nonCommercial ? 'text-amber-300' : 'text-[#A6A29A]'}>
                      {selectedSpec.license}{selectedSpec.nonCommercial ? ' (Non-commercial)' : ''}
                    </span>{' '}
                    — {selectedSpec.description}
                  </p>
                )}
                {selectedSpec?.slowWarning && (
                  <p className="text-[10px] font-mono text-amber-300">
                    ⚠ {selectedSpec.slowWarning}
                  </p>
                )}
                {selectedEngine === 'ncnn' && installedNcnnIds !== null && !installedNcnnIds.includes(settings.model) && (
                  <p className="text-[10px] font-mono text-amber-300">
                    ⚠ Not found in engine models/ folder. Pick an installed model.
                  </p>
                )}
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Output format</label>
                <select
                  className={fieldCls}
                  value={settings.format}
                  onChange={(e) => onSave({ ...settings, format: e.target.value as Format })}
                >
                  <option value="png">png (lossless)</option>
                  <option value="jpg">jpg (smaller)</option>
                  <option value="webp">webp (balanced)</option>
                </select>
              </div>

              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] text-[#A6A29A]">Scale factor</label>
                  {settings.postDownscale && (
                    <span className="text-[10px] font-mono text-[#D97757]">4x → 2x final</span>
                  )}
                </div>
                <div className="flex gap-1.5">
                  {([2, 3, 4] as const).map((s) => (
                    <button
                      key={s}
                      disabled={settings.postDownscale}
                      onClick={() => onSave({ ...settings, scale: s })}
                      className={`flex-1 py-1.5 rounded-md text-xs font-mono border cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                        !settings.postDownscale && settings.scale === s
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757] font-semibold'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                      }`}
                    >
                      {s}x
                    </button>
                  ))}
                </div>
                <label className="flex items-center gap-2 pt-1 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.postDownscale}
                    onChange={(e) => onSave({ ...settings, postDownscale: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-[11px] text-[#ECEAE4]">
                    Post-downscale (4x engine → 2x final)
                  </span>
                </label>
              </div>

              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] text-[#A6A29A]">JPG quality</label>
                  <span className="text-[10px] font-mono text-[#ECEAE4]">
                    {clampJpgQuality(settings.jpgQuality)}%
                  </span>
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <input
                    type="range"
                    min={50}
                    max={100}
                    step={1}
                    value={clampJpgQuality(settings.jpgQuality)}
                    onChange={(e) => onSave({ ...settings, jpgQuality: clampJpgQuality(Number(e.target.value)) })}
                    className="flex-1 accent-[#D97757] cursor-pointer"
                  />
                </div>
                <p className="text-[10px] text-[#6E6A63]">
                  Applied when encoding <span className="font-mono text-[#A6A29A]">jpg</span> outputs (re-encoded from lossless PNG).
                </p>
              </div>

              <div className="space-y-1.5 md:col-span-2">
                <label className="text-[11px] text-[#A6A29A]">Tile size (0 = auto, auto-halves on VRAM error)</label>
                <div className="flex flex-wrap gap-1.5 items-center">
                  <input
                    type="number"
                    min={0}
                    step={16}
                    className={fieldCls + ' !w-24'}
                    value={settings.tileSize}
                    onChange={(e) => onSave({ ...settings, tileSize: Math.max(0, Number(e.target.value) || 0) })}
                  />
                  {TILE_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      onClick={() => onSave({ ...settings, tileSize: preset })}
                      className={`px-2.5 py-1.5 rounded text-[10px] font-mono border cursor-pointer shrink-0 ${
                        settings.tileSize === preset
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                      }`}
                    >
                      {preset === 0 ? 'Auto' : preset}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-[#A6A29A]">Threads (-j load:proc:save)</label>
                <div className="flex flex-wrap gap-1.5 items-center">
                  <input
                    type="text"
                    className={fieldCls + ' !w-24'}
                    value={settings.threads}
                    onChange={(e) => onSave({ ...settings, threads: e.target.value })}
                    onBlur={(e) => onSave({ ...settings, threads: normalizeThreads(e.target.value) })}
                  />
                  {THREAD_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      onClick={() => onSave({ ...settings, threads: preset })}
                      className={`px-2 py-1.5 rounded text-[10px] font-mono border cursor-pointer shrink-0 ${
                        settings.threads === preset
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
                <p className="text-[10px] text-[#6E6A63]">
                  Default <span className="font-mono text-[#A6A29A]">1:1:1</span> minimizes VRAM spikes on 4 GB GPUs.
                </p>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-[#A6A29A]">Reliability & Quality</label>
                <label className="flex items-center gap-2 cursor-pointer select-none pt-0.5">
                  <input
                    type="checkbox"
                    checked={settings.qualityMode}
                    onChange={(e) =>
                      onSave({
                        ...settings,
                        qualityMode: e.target.checked,
                        ...(e.target.checked
                          ? { overlappedTiling: true, tileOverlap: 64, tileSize: 256, threads: '1:1:1', tta: true }
                          : {}),
                      })
                    }
                    className="accent-[#D97757] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-[11px] text-[#ECEAE4] font-medium">
                    Quality Mode (crop=tile 256, ov 64, -j 1:1:1, TTA)
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none pt-0.5">
                  <input
                    type="checkbox"
                    checked={settings.overlappedTiling || settings.qualityMode}
                    disabled={settings.qualityMode}
                    onChange={(e) => onSave({ ...settings, overlappedTiling: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-[11px] text-[#ECEAE4]">
                    Overlapped tiling (feather-blend seams)
                  </span>
                </label>
                {(settings.overlappedTiling || settings.qualityMode) && (
                  <div className="flex items-center gap-1.5 pl-5">
                    <span className="text-[10px] font-mono text-[#A6A29A]">Overlap:</span>
                    {OVERLAP_PRESETS.map((ov) => (
                      <button
                        key={ov}
                        disabled={settings.qualityMode}
                        onClick={() => onSave({ ...settings, tileOverlap: clampOverlap(ov) })}
                        className={`px-2 py-0.5 rounded text-[10px] font-mono border cursor-pointer disabled:opacity-50 ${
                          (settings.qualityMode ? 64 : settings.tileOverlap) === ov
                            ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                            : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                        }`}
                      >
                        {ov}px
                      </button>
                    ))}
                  </div>
                )}
                <label className="flex items-center gap-2 cursor-pointer select-none pt-0.5">
                  <input
                    type="checkbox"
                    checked={settings.shiftedPass}
                    onChange={(e) => onSave({ ...settings, shiftedPass: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-[11px] text-[#ECEAE4]">
                    Shifted Pass 2 (second offset grid blended 50/50)
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer select-none pt-0.5">
                  <input
                    type="checkbox"
                    checked={settings.tta || settings.qualityMode}
                    disabled={settings.qualityMode}
                    onChange={(e) => onSave({ ...settings, tta: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-[11px] text-[#ECEAE4]">
                    TTA mode (-x, slower / higher quality)
                  </span>
                </label>
              </div>

              <div className="space-y-1.5 md:col-span-2 pb-2 border-b border-[#2A2824]/70">
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.autoMode}
                    onChange={(e) => onSave({ ...settings, autoMode: e.target.checked })}
                    className="accent-[#D4A853] w-3.5 h-3.5 rounded"
                  />
                  <span className="text-xs font-semibold text-[#D4A853]">
                    Auto Mode (Smart Model Router + Edge-Masked Blend + Local Quality Judge)
                  </span>
                </label>
                <p className="text-[10px] text-[#6E6A63] pl-5">
                  Automatically inspects image edges, compression, noise, and faces (YuNet), picks the best two fast models, blends edges sharply while keeping skin/skies clean, enables face restore only when needed, and scores/auto-rebalances the result.
                </p>
              </div>

              <div className="space-y-1.5 md:col-span-2 pt-2 border-t border-[#2A2824]/70">
                <div className="flex items-center justify-between">
                  <label className="flex items-center gap-2 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={settings.ensembleEnabled}
                      onChange={(e) => onSave({ ...settings, ensembleEnabled: e.target.checked })}
                      className="accent-[#D97757] w-3.5 h-3.5 rounded"
                    />
                    <span className="text-xs font-medium text-[#ECEAE4]">
                      Ensemble Blend Mode (dual-model weighted blend)
                    </span>
                  </label>
                  {settings.ensembleEnabled && (
                    <span className="text-[10px] font-mono text-[#D97757]">
                      {Math.round(clampEnsembleWeight(settings.ensembleWeight) * 100)}% /{' '}
                      {100 - Math.round(clampEnsembleWeight(settings.ensembleWeight) * 100)}%
                    </span>
                  )}
                </div>
                {settings.ensembleEnabled && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                    <div className="space-y-1">
                      <label className="text-[10px] text-[#A6A29A]">Secondary model</label>
                      <select
                        className={fieldCls}
                        value={settings.ensembleSecondaryModel}
                        onChange={(e) => onSave({ ...settings, ensembleSecondaryModel: e.target.value })}
                      >
                        <optgroup label="ONNX Runtime (DirectML / CPU)">
                          {ONNX_MODELS.map((m) => (
                            <option key={m.id} value={m.id}>
                              [ONNX] {m.displayName}{m.nonCommercial ? ' (NC)' : ''}
                            </option>
                          ))}
                          {(settings.customOnnxModels || []).map((m) => (
                            <option key={m.id} value={m.id}>
                              [ONNX Custom] {m.displayName} ({m.scale}x)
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
                    </div>
                    <div className="space-y-1">
                      <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                        <span>Primary ({settings.model})</span>
                        <span>Secondary ({settings.ensembleSecondaryModel})</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        step={5}
                        value={Math.round(clampEnsembleWeight(settings.ensembleWeight) * 100)}
                        onChange={(e) => onSave({ ...settings, ensembleWeight: Number(e.target.value) / 100 })}
                        className="w-full accent-[#D97757] cursor-pointer mt-2"
                      />
                    </div>
                  </div>
                )}
              </div>

              {Object.keys(settings.lastTileByGpuModel || {}).length > 0 && (
                <div className="md:col-span-2 pt-2 border-t border-[#2A2824]/70 space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-mono text-[#A6A29A]">Saved tile sizes (per GPU / model)</span>
                    <button
                      onClick={() => onSave({ ...settings, lastTileByGpuModel: {} })}
                      className="text-[10px] font-mono text-[#6E6A63] hover:text-rose-300 cursor-pointer"
                    >
                      reset
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(settings.lastTileByGpuModel).map(([k, v]) => (
                      <span
                        key={k}
                        className="px-2 py-0.5 rounded bg-[#141311] border border-[#2A2824] text-[10px] font-mono text-[#6B9E78]"
                      >
                        {k} → -t {v}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* ONNX Runtime & Models section */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span className={sectionTitle}>ONNX Runtime (DirectML / CPU)</span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full border border-[#D4A853]/40 bg-[#D4A853]/10 text-[#D4A853]">
                {selectedEngine === 'onnx' ? 'Active Engine' : 'Available'} · {settings.onnxProvider === 'dml' ? 'DirectML' : 'CPU'}
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Execution provider</label>
                <select
                  className={fieldCls}
                  value={settings.onnxProvider}
                  onChange={(e) => onSave({ ...settings, onnxProvider: e.target.value as OnnxProvider })}
                >
                  <option value="dml">DirectML (AMD/Intel/NVIDIA GPU)</option>
                  <option value="cpu">CPU fallback</option>
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">ONNX tile size</label>
                <div className="flex flex-wrap gap-1">
                  {ONNX_TILE_OPTIONS.map((t) => (
                    <button
                      key={t}
                      onClick={() => onSave({ ...settings, onnxTileSize: t })}
                      className={`px-2 py-1 rounded text-[10px] font-mono border cursor-pointer ${
                        settings.onnxTileSize === t
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                      }`}
                    >
                      {t}
                    </button>
                  ))}
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Overlap (input px)</label>
                <div className="flex flex-wrap gap-1">
                  {ONNX_OVERLAP_OPTIONS.map((ov) => (
                    <button
                      key={ov}
                      onClick={() => onSave({ ...settings, onnxOverlap: ov })}
                      className={`px-2 py-1 rounded text-[10px] font-mono border cursor-pointer ${
                        settings.onnxOverlap === ov
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                      }`}
                    >
                      {ov}px
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              <button
                className={btnCls}
                onClick={() => onSave({ ...settings, onnxTileSize: ONNX_PRESETS.quality.tileSize, onnxOverlap: ONNX_PRESETS.quality.overlap })}
              >
                Quality preset (256 / 32px)
              </button>
              <button
                className={btnCls}
                onClick={() => onSave({ ...settings, onnxTileSize: ONNX_PRESETS.fast.tileSize, onnxOverlap: ONNX_PRESETS.fast.overlap })}
              >
                Fast preset (384 / 16px)
              </button>
              <label className="flex items-center gap-2 ml-auto cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={settings.onnxAllowFp16}
                  onChange={(e) => onSave({ ...settings, onnxAllowFp16: e.target.checked })}
                  className="accent-amber-400 w-3.5 h-3.5"
                />
                <span className="text-[10px] text-amber-300">Allow FP16 ONNX (DAT2 may NaN/drift)</span>
              </label>
            </div>

            {/* Model download & management list */}
            <div className="pt-2 border-t border-[#2A2824]/70 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-mono uppercase tracking-wider text-[#A6A29A]">
                  ONNX Models (userData/models/onnx/)
                </span>
                <button
                  className={btnCls}
                  onClick={async () => {
                    const picked = await onAddCustomOnnx();
                    if (picked) {
                      setPendingCustom({
                        srcPath: picked.srcPath,
                        fileName: picked.fileName,
                        scale: 4,
                        name: picked.fileName.replace(/\.onnx$/i, ''),
                      });
                    }
                  }}
                >
                  Add custom .onnx model…
                </button>
              </div>

              {pendingCustom && (
                <div className="p-2.5 rounded-md bg-[#141311] border border-[#D97757]/50 space-y-2">
                  <div className="text-[10px] font-mono text-[#D97757]">
                    Import custom ONNX: {pendingCustom.fileName}
                  </div>
                  <div className="flex flex-wrap gap-2 items-center">
                    <input
                      type="text"
                      className={fieldCls + ' !w-56'}
                      value={pendingCustom.name}
                      onChange={(e) => setPendingCustom({ ...pendingCustom, name: e.target.value })}
                      placeholder="Display name"
                    />
                    <select
                      className={fieldCls + ' !w-24'}
                      value={pendingCustom.scale}
                      onChange={(e) => setPendingCustom({ ...pendingCustom, scale: Number(e.target.value) as 2 | 3 | 4 })}
                    >
                      <option value={2}>2x</option>
                      <option value={3}>3x</option>
                      <option value={4}>4x</option>
                    </select>
                    <button
                      className={primaryBtnCls}
                      onClick={async () => {
                        await onConfirmCustomOnnx(pendingCustom.srcPath, pendingCustom.scale, pendingCustom.name);
                        setPendingCustom(null);
                      }}
                    >
                      Import
                    </button>
                    <button className={btnCls} onClick={() => setPendingCustom(null)}>
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              <div className="space-y-1.5">
                {allOnnxSpecs.map((spec) => {
                  const st = onnxModels.find((x) => x.id === spec.id);
                  const isDl = onnxDownload && onnxDownload.modelId === spec.id && (onnxDownload.stage === 'downloading' || onnxDownload.stage === 'verifying');
                  return (
                    <div
                      key={spec.id}
                      className={`p-2.5 rounded-md border bg-[#141311] ${
                        settings.model === spec.id ? 'border-[#D97757]/60' : 'border-[#2A2824]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center flex-wrap gap-1.5">
                            <span className="text-xs font-medium text-[#ECEAE4]">{spec.displayName}</span>
                            <span className="px-1.5 py-0.5 rounded bg-[#22211E] border border-[#312F2B] text-[9px] font-mono text-[#A6A29A]">
                              {spec.architecture} · {spec.scale}x · {spec.precision || 'fp32'}
                            </span>
                            <span
                              className={`px-1.5 py-0.5 rounded border text-[9px] font-mono ${
                                spec.nonCommercial
                                  ? 'border-amber-400/40 bg-amber-400/10 text-amber-300'
                                  : 'border-[#312F2B] bg-[#22211E] text-[#A6A29A]'
                              }`}
                            >
                              {spec.license}{spec.nonCommercial ? ' · NC' : ''}
                            </span>
                            {st?.downloaded && (
                              <span className="px-1.5 py-0.5 rounded border border-[#6B9E78]/40 bg-[#6B9E78]/10 text-[9px] font-mono text-[#6B9E78]">
                                {st.sha256Verified ? 'SHA-256 OK' : 'Downloaded'} · {formatBytes(st.bytes)}
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] text-[#6E6A63] mt-0.5">
                            {spec.description}
                            {spec.expectedBytes && !st?.downloaded ? ` (~${formatBytes(spec.expectedBytes)})` : ''}
                          </div>
                          {spec.slowWarning && (
                            <div className="text-[9.5px] font-mono text-amber-300 mt-0.5">
                              ⚠ {spec.slowWarning}
                            </div>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            className={settings.model === spec.id ? btnCls + ' !border-[#D97757]/60 !text-[#D97757]' : btnCls}
                            onClick={() => onSave({ ...settings, model: spec.id })}
                          >
                            {settings.model === spec.id ? 'Selected' : 'Use'}
                          </button>
                          {isDl ? (
                            <button className={btnCls} onClick={onCancelOnnxDownload}>
                              Cancel
                            </button>
                          ) : st?.downloaded ? (
                            <button
                              className={btnCls + ' hover:!text-rose-300 hover:!border-rose-400/40'}
                              onClick={() => onDeleteOnnx(spec.id)}
                            >
                              Delete
                            </button>
                          ) : spec.downloadUrl ? (
                            <button className={primaryBtnCls} onClick={() => onDownloadOnnx(spec.id)}>
                              Download
                            </button>
                          ) : null}
                        </div>
                      </div>

                      {onnxDownload && onnxDownload.modelId === spec.id && (onnxDownload.stage !== 'done' || isDl) && (
                        <div className="mt-2 space-y-1">
                          <div className="flex items-center justify-between text-[10px] font-mono text-[#A6A29A]">
                            <span>{onnxDownload.message || onnxDownload.stage}</span>
                            <span>
                              {onnxDownload.totalBytes
                                ? `${formatBytes(onnxDownload.receivedBytes)} / ${formatBytes(onnxDownload.totalBytes)} (${onnxDownload.percent}%)`
                                : `${onnxDownload.percent}%`}
                            </span>
                          </div>
                          {isDl && (
                            <div className="h-1.5 rounded-full bg-[#181715] overflow-hidden">
                              <div
                                className="h-full bg-[#D97757] transition-all duration-150"
                                style={{ width: `${Math.max(4, Math.min(100, onnxDownload.percent))}%` }}
                              />
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {Object.keys(settings.lastOnnxTileByProviderModel || {}).length > 0 && (
                <div className="pt-1 flex flex-wrap gap-1.5 items-center">
                  <span className="text-[10px] font-mono text-[#6E6A63]">Saved ONNX tiles:</span>
                  {Object.entries(settings.lastOnnxTileByProviderModel).map(([k, v]) => (
                    <span
                      key={k}
                      className="px-2 py-0.5 rounded bg-[#141311] border border-[#2A2824] text-[10px] font-mono text-[#6B9E78]"
                    >
                      {k} → tile {v}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Face & Eye Restore section */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between gap-2">
              <span className={sectionTitle}>Face & Eye Restore (GFPGAN / CodeFormer)</span>
              <span className="text-[10px] font-mono text-[#A6A29A]">userData/models/face/</span>
            </div>

            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.faceRestore}
                onChange={(e) => onSave({ ...settings, faceRestore: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">
                Run face & eye restoration pass after upscaling (works with both NCNN & ONNX)
              </span>
            </label>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Default face model</label>
                <select
                  className={fieldCls}
                  value={settings.faceRestoreModel}
                  onChange={(e) => onSave({ ...settings, faceRestoreModel: e.target.value as FaceRestoreModelId })}
                >
                  {FACE_RESTORE_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.displayName}{m.nonCommercial ? ' (NC)' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-[#A6A29A]">
                  <span>Blend strength</span>
                  <span className="font-mono text-[#ECEAE4]">{Math.round(clampFaceStrength(settings.faceRestoreStrength) * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={Math.round(clampFaceStrength(settings.faceRestoreStrength) * 100)}
                  onChange={(e) => onSave({ ...settings, faceRestoreStrength: Number(e.target.value) / 100 })}
                  className="w-full accent-[#D97757] cursor-pointer"
                />
              </div>
            </div>

            {settings.faceRestoreModel === 'codeformer' && (
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-[#A6A29A]">
                  <span>CodeFormer fidelity (w) — higher preserves original eyes, lower restores more aggressively</span>
                  <span className="font-mono text-[#ECEAE4]">{clampCodeformerFidelity(settings.codeformerFidelity).toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={Math.round(clampCodeformerFidelity(settings.codeformerFidelity) * 100)}
                  onChange={(e) => onSave({ ...settings, codeformerFidelity: Number(e.target.value) / 100 })}
                  className="w-full accent-[#D97757] cursor-pointer"
                />
              </div>
            )}

            <div className="space-y-1.5 pt-1">
              {ALL_FACE_MODELS.map((spec) => {
                const st = faceModels.find((x) => x.id === spec.id);
                const isDl =
                  faceDownload &&
                  faceDownload.modelId === spec.id &&
                  (faceDownload.stage === 'downloading' || faceDownload.stage === 'verifying');
                return (
                  <div key={spec.id} className="p-2.5 rounded-md border border-[#2A2824] bg-[#141311]">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center flex-wrap gap-1.5">
                          <span className="text-xs font-medium text-[#ECEAE4]">{spec.displayName}</span>
                          <span className="px-1.5 py-0.5 rounded bg-[#22211E] border border-[#312F2B] text-[9px] font-mono text-[#A6A29A]">
                            {spec.architecture}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded border text-[9px] font-mono ${
                              spec.nonCommercial
                                ? 'border-amber-400/40 bg-amber-400/10 text-amber-300'
                                : 'border-[#312F2B] bg-[#22211E] text-[#A6A29A]'
                            }`}
                          >
                            {spec.license}{spec.nonCommercial ? ' · NC' : ''}
                          </span>
                          {st?.downloaded && (
                            <span className="px-1.5 py-0.5 rounded border border-[#6B9E78]/40 bg-[#6B9E78]/10 text-[9px] font-mono text-[#6B9E78]">
                              {st.sha256Verified ? 'SHA-256 OK' : 'Downloaded'} · {formatBytes(st.bytes)}
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] text-[#6E6A63] mt-0.5">
                          {spec.description}
                          {spec.expectedBytes && !st?.downloaded ? ` (~${formatBytes(spec.expectedBytes)})` : ''}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {isDl ? (
                          <button className={btnCls} onClick={onCancelFaceDownload}>
                            Cancel
                          </button>
                        ) : st?.downloaded ? (
                          <button
                            className={btnCls + ' hover:!text-rose-300 hover:!border-rose-400/40'}
                            onClick={() => onDeleteFaceModel(spec.id)}
                          >
                            Delete
                          </button>
                        ) : (
                          <button className={primaryBtnCls} onClick={() => onDownloadFaceModel(spec.id)}>
                            Download
                          </button>
                        )}
                      </div>
                    </div>
                    {faceDownload && faceDownload.modelId === spec.id && (faceDownload.stage !== 'done' || isDl) && (
                      <div className="mt-2 space-y-1">
                        <div className="flex items-center justify-between text-[10px] font-mono text-[#A6A29A]">
                          <span>{faceDownload.message || faceDownload.stage}</span>
                          <span>
                            {faceDownload.totalBytes
                              ? `${formatBytes(faceDownload.receivedBytes)} / ${formatBytes(faceDownload.totalBytes)} (${faceDownload.percent}%)`
                              : `${faceDownload.percent}%`}
                          </span>
                        </div>
                        {isDl && (
                          <div className="h-1.5 rounded-full bg-[#181715] overflow-hidden">
                            <div
                              className="h-full bg-[#D97757] transition-all duration-150"
                              style={{ width: `${Math.max(4, Math.min(100, faceDownload.percent))}%` }}
                            />
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          {/* Output section */}
          <section className={sectionCard}>
            <span className={sectionTitle}>Output & Naming</span>
            <div className="space-y-1">
              <label className="text-[11px] text-[#A6A29A]">Output folder</label>
              <div className="flex gap-2">
                <input
                  type="text"
                  className={fieldCls}
                  value={settings.outputDir}
                  placeholder="Same folder as input image"
                  onChange={(e) => onSave({ ...settings, outputDir: e.target.value })}
                />
                <button className={btnCls} onClick={onPickOutputFolder}>
                  Browse…
                </button>
                <button className={btnCls} onClick={() => onSave({ ...settings, outputDir: '' })}>
                  Reset
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label className="text-[11px] text-[#A6A29A]">Naming template</label>
                <span className="text-[10px] font-mono text-[#6B9E78]">→ {sampleName}</span>
              </div>
              <input
                type="text"
                className={fieldCls}
                value={settings.nameTemplate}
                onChange={(e) => onSave({ ...settings, nameTemplate: e.target.value })}
              />
              <div className="flex flex-wrap gap-1.5">
                {NAME_TEMPLATE_PRESETS.map((preset) => (
                  <button
                    key={preset}
                    onClick={() => onSave({ ...settings, nameTemplate: preset })}
                    className={`px-2 py-1 rounded text-[10px] font-mono border cursor-pointer ${
                      settings.nameTemplate === preset
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                        : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                    }`}
                  >
                    {preset}
                  </button>
                ))}
              </div>
              <p className="text-[10px] text-[#6E6A63]">
                Tokens: <span className="font-mono text-[#A6A29A]">{'{name}'}</span>,{' '}
                <span className="font-mono text-[#A6A29A]">{'{scale}'}</span>,{' '}
                <span className="font-mono text-[#A6A29A]">{'{model}'}</span>,{' '}
                <span className="font-mono text-[#A6A29A]">{'{format}'}</span>
              </p>
            </div>

            <label className="flex items-center gap-2.5 pt-1 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.skipExisting}
                onChange={(e) => onSave({ ...settings, skipExisting: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">Skip files whose output already exists</span>
            </label>
            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.notifyOnComplete}
                onChange={(e) => onSave({ ...settings, notifyOnComplete: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">Show desktop notification when batch finishes</span>
            </label>
            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.autoOpenOutputOnComplete}
                onChange={(e) => onSave({ ...settings, autoOpenOutputOnComplete: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">Auto-open output folder when batch finishes</span>
            </label>
          </section>

          {/* Background Progress */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between gap-2">
              <span className={sectionTitle}>Background Progress</span>
              <span className="text-[10px] font-mono text-[#6E6A63]">While XscalaR is minimized or unfocused</span>
            </div>
            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.floatingProgressHud}
                onChange={(e) => onSave({ ...settings, floatingProgressHud: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">
                Floating mini progress pill (always-on-top, draggable, with Pause/Resume)
              </span>
            </label>
            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.taskbarProgress}
                onChange={(e) => onSave({ ...settings, taskbarProgress: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">
                Windows taskbar progress bar (turns amber when paused)
              </span>
            </label>
            <label className="flex items-center gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={settings.systemTray}
                onChange={(e) => onSave({ ...settings, systemTray: e.target.checked })}
                className="accent-[#D97757] w-3.5 h-3.5 rounded"
              />
              <span className="text-xs text-[#ECEAE4]">
                System tray icon with live tooltip and quick Pause/Cancel menu
              </span>
            </label>
          </section>

          {/* Watch Folder Mode */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between gap-2">
              <span className={sectionTitle}>Watch Folder Mode</span>
              <span
                className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                  watchStatus?.active
                    ? watchStatus.paused
                      ? 'text-amber-300 border-amber-400/40 bg-amber-400/10'
                      : 'text-[#6B9E78] border-[#6B9E78]/40 bg-[#6B9E78]/10'
                    : 'text-[#6E6A63] border-[#2A2824] bg-[#141311]'
                }`}
              >
                {watchStatus?.active
                  ? watchStatus.paused
                    ? `Paused${watchStatus.bufferedCount ? ` (${watchStatus.bufferedCount} buffered)` : ''}`
                    : 'Watching live'
                  : 'Stopped'}
              </span>
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                className={fieldCls}
                value={settings.watchFolderPath}
                placeholder="Select a folder to auto-queue newly dropped images"
                onChange={(e) => onSave({ ...settings, watchFolderPath: e.target.value })}
              />
              {onPickWatchFolder && (
                <button className={btnCls} onClick={onPickWatchFolder}>
                  Browse…
                </button>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {onToggleWatch && (
                <button
                  className={watchStatus?.active ? btnCls : primaryBtnCls}
                  onClick={onToggleWatch}
                >
                  {watchStatus?.active ? 'Stop watching' : 'Start watching'}
                </button>
              )}
              {watchStatus?.active && onToggleWatchPause && (
                <button className={btnCls} onClick={onToggleWatchPause}>
                  {watchStatus.paused ? 'Resume' : 'Pause'}
                </button>
              )}
              <label className="flex items-center gap-2 ml-auto cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={settings.watchFolderAutoRun}
                  onChange={(e) => onSave({ ...settings, watchFolderAutoRun: e.target.checked })}
                  className="accent-[#D97757] w-3.5 h-3.5 rounded"
                />
                <span className="text-xs text-[#ECEAE4]">Auto-upscale dropped images</span>
              </label>
            </div>
            <p className="text-[10px] text-[#6E6A63]">
              Existing files are skipped when starting. Newly added images wait until fully written before queuing; output files are ignored to prevent loops.
            </p>
          </section>

          {/* Storage & Maintenance */}
          <section className={sectionCard}>
            <div className="flex items-center justify-between gap-2">
              <span className={sectionTitle}>Storage & Maintenance</span>
              <span className="text-[10px] font-mono text-[#A6A29A]">
                {diskUsage ? `Total: ${formatBytes(diskUsage.totalBytes)}` : 'Measuring…'}
              </span>
            </div>
            {diskUsage && (
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
                {[
                  { label: 'Engine', stat: diskUsage.engine },
                  { label: 'ONNX Models', stat: diskUsage.onnxModels },
                  { label: 'Face Models', stat: diskUsage.faceModels },
                  { label: 'Pasted', stat: diskUsage.pasted },
                  { label: 'Temp (xscalar-*)', stat: diskUsage.temp },
                ].map((row) => (
                  <div key={row.label} className="p-2 rounded border border-[#2A2824] bg-[#141311]">
                    <div className="text-[9.5px] font-mono text-[#6E6A63] truncate">{row.label}</div>
                    <div className="text-xs font-mono text-[#ECEAE4] mt-0.5">{formatBytes(row.stat.bytes)}</div>
                    <div className="text-[9px] font-mono text-[#6E6A63]">{row.stat.fileCount} file{row.stat.fileCount === 1 ? '' : 's'}</div>
                  </div>
                ))}
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <button className={btnCls} onClick={() => void refreshDiskUsage()}>
                Refresh sizes
              </button>
              <button
                className={btnCls + ' hover:!border-[#D97757]/60'}
                disabled={cleaningTemp || running || !diskUsage || diskUsage.temp.bytes === 0}
                onClick={() => void handleCleanupTemp()}
                title={running ? 'Wait for the current job to finish before cleaning temp files' : 'Remove leftover xscalar-* temp folders and tiles'}
              >
                {cleaningTemp ? 'Cleaning…' : 'Clean temp files'}
              </button>
              <button className={btnCls} onClick={() => void window.xscalar?.openUserData?.()}>
                Open app data folder
              </button>
              {cleanupMsg && (
                <span className="text-[10.5px] font-mono text-[#6B9E78]">{cleanupMsg}</span>
              )}
            </div>
          </section>

          {/* Appearance & Shortcuts */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <section className={sectionCard}>
              <span className={sectionTitle}>Density</span>
              <div className="flex gap-2">
                {(['comfortable', 'compact'] as Density[]).map((d) => (
                  <button
                    key={d}
                    onClick={() => onSave({ ...settings, density: d })}
                    className={`flex-1 py-2 px-3 rounded-md text-xs font-medium capitalize border cursor-pointer transition-colors ${
                      settings.density === d
                        ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                        : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                    }`}
                  >
                    {d}
                  </button>
                ))}
              </div>
              <p className="text-[10px] text-[#6E6A63]">
                Compact mode tightens queue rows and inspector spacing for large batches.
              </p>
            </section>

            <section className={sectionCard}>
              <span className={sectionTitle}>Keyboard Shortcuts</span>
              <div className="grid grid-cols-2 gap-y-1.5 text-[11px] font-mono text-[#A6A29A]">
                <span className="text-[#ECEAE4]">Ctrl+O</span>
                <span>Open images</span>
                <span className="text-[#ECEAE4]">Ctrl+Enter</span>
                <span>Upscale queue</span>
                <span className="text-[#ECEAE4]">Ctrl+V</span>
                <span>Paste image</span>
                <span className="text-[#ECEAE4]">Ctrl+,</span>
                <span>Open settings</span>
                <span className="text-[#ECEAE4]">← / →</span>
                <span>Nudge slider (Shift=10%)</span>
                <span className="text-[#ECEAE4]">Z</span>
                <span>Toggle loupe (2x–8x)</span>
                <span className="text-[#ECEAE4]">F / F11</span>
                <span>Full distraction-free view</span>
                <span className="text-[#ECEAE4]">Double-click</span>
                <span>Zoom at cursor / Fit</span>
                <span className="text-[#ECEAE4]">Esc</span>
                <span>Close loupe / modal / cancel</span>
              </div>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
