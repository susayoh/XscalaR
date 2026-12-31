import { useEffect, useState } from 'react';
import {
  BUILTIN_RECIPES,
  clampEnsembleWeight,
  clampJpgQuality,
  clampOverlap,
  createCustomRecipe,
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
import { clampPct, detectFinishPreset, FINISH_PRESETS } from '../lib/image-ops';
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

type SettingsTab = 'general' | 'engines' | 'processing' | 'faces' | 'automation';

const TABS: readonly { id: SettingsTab; label: string; hint: string }[] = [
  { id: 'general', label: 'General', hint: 'Mode, output & UI' },
  { id: 'engines', label: 'Engines & Models', hint: 'NCNN, ONNX & downloads' },
  { id: 'processing', label: 'Processing', hint: 'Scale, tiling & blend' },
  { id: 'faces', label: 'Face Restore', hint: 'GFPGAN & CodeFormer' },
  { id: 'automation', label: 'Automation', hint: 'HUD, watch & storage' },
];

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
  onOpenModelGuide?: () => void;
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

const sectionCard = 'studio-card rounded-xl p-4 space-y-3';
const sectionTitle = 'text-[10.5px] font-mono uppercase tracking-wider text-[#D97757] font-semibold';
const fieldCls =
  'w-full px-2.5 py-1.5 text-xs font-mono text-[#ECEAE4] bg-[#141311] border border-[#2A2824] rounded-md';
const btnCls =
  'inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const primaryBtnCls =
  'inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#D97757] hover:bg-[#E28769] border border-[#D97757] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const pillBase = 'px-2 py-1 rounded text-[10.5px] font-mono border cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed';
const pillActive = 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]';
const pillIdle = 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]';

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
  onOpenModelGuide,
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
  const [tab, setTab] = useState<SettingsTab>('general');
  const [candidates, setCandidates] = useState<string[] | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [pendingCustom, setPendingCustom] = useState<{ srcPath: string; fileName: string; scale: 2 | 3 | 4; name: string } | null>(null);
  const [diskUsage, setDiskUsage] = useState<DiskUsageReport | null>(null);
  const [cleaningTemp, setCleaningTemp] = useState(false);
  const [cleanupMsg, setCleanupMsg] = useState<string | null>(null);
  const [newRecipeName, setNewRecipeName] = useState('');
  const [polishOpen, setPolishOpen] = useState(false);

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
          ? `Freed ${formatBytes(res.freedBytes)} (${res.removedEntries} item${res.removedEntries === 1 ? '' : 's'})${protectedNote}.`
          : `Already clean${protectedNote}.`,
      );
    } catch (err) {
      setCleanupMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setCleaningTemp(false);
    }
  };

  const selectedSpec = resolveModel(settings.model, settings.customOnnxModels || []);
  const selectedEngine = engineForModel(settings.model, settings.customOnnxModels || []);
  const activeMode = detectUpscaleMode(settings, selectedEngine);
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

  const renderModelOptions = () => (
    <>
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
    </>
  );

  return (
    <div
      className="fixed inset-0 z-50 bg-black/72 backdrop-blur-[4px] flex items-center justify-center p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-enter w-full max-w-4xl h-[82vh] max-h-[760px] flex flex-col bg-[#181714] border border-[#34302A] rounded-2xl shadow-[0_28px_80px_rgba(0,0,0,0.72),inset_0_1px_0_rgba(255,248,235,0.05)] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3 bg-[#141311] border-b border-[#2A2824] shrink-0">
          <div className="flex items-center gap-3">
            <h2 className="text-lg font-serif-editorial font-semibold text-[#ECEAE4]">
              Settings
            </h2>
            <span className="px-2 py-0.5 rounded-full bg-[#6B9E78]/12 border border-[#6B9E78]/35 text-[10px] font-mono text-[#6B9E78]">
              Auto-saved
            </span>
          </div>
          <button className={btnCls} onClick={onClose}>
            Done (Esc)
          </button>
        </div>

        {/* Body: Left tab rail + Right content */}
        <div className="flex-1 flex min-h-0">
          <nav className="w-48 shrink-0 bg-[#131210] border-r border-[#2A2722] p-2.5 space-y-1 overflow-y-auto">
            {TABS.map((t) => {
              const active = tab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`w-full text-left px-3 py-2 rounded-lg transition-all duration-150 cursor-pointer ${
                    active
                      ? 'bg-[#D97757]/14 border border-[#D97757]/40 border-l-2 border-l-[#D97757] text-[#ECEAE4] shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]'
                      : 'border border-transparent text-[#A6A29A] hover:bg-[#1C1A17] hover:text-[#ECEAE4]'
                  }`}
                >
                  <div className={`text-xs font-medium ${active ? 'text-[#D97757]' : ''}`}>
                    {t.label}
                  </div>
                  <div className="text-[10px] font-mono text-[#6E6A63] mt-0.5 truncate">
                    {t.hint}
                  </div>
                </button>
              );
            })}
          </nav>

          <div className="flex-1 overflow-y-auto p-5 space-y-4">
            {/* TAB: GENERAL */}
            {tab === 'general' && (
              <>
                <section className={sectionCard}>
                  <div className="flex items-center justify-between">
                    <span className={sectionTitle}>Mode</span>
                    {activeMode === 'custom' && (
                      <span className="text-[9.5px] font-mono px-1.5 py-px rounded bg-[#141311] border border-[#2A2824] text-[#A6A29A]">
                        Custom
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-3 rounded-md overflow-hidden border border-[#2A2824] bg-[#141311] max-w-md">
                    {(['fast', 'quality', 'auto'] as const).map((m, idx) => {
                      const active = activeMode === m;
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
                          className={`py-2 text-xs font-medium cursor-pointer transition-colors ${
                            idx > 0 ? 'border-l border-[#2A2824]' : ''
                          } ${active ? activeCls : 'text-[#A6A29A] hover:text-[#ECEAE4]'}`}
                        >
                          {UPSCALE_MODE_INFO[m].label}
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[11px] text-[#A6A29A]">
                    {activeMode === 'custom'
                      ? 'Custom settings are active in Processing. Pick Fast, Quality, or Auto to reset.'
                      : UPSCALE_MODE_INFO[activeMode].summary}
                  </p>
                </section>

                <section className={sectionCard}>
                  <span className={sectionTitle}>Recipes</span>
                  <div className="flex flex-wrap gap-1.5">
                    {BUILTIN_RECIPES.map((r) => (
                      <button
                        key={r.id}
                        title={r.description}
                        onClick={() => onSave({ ...settings, ...r.patch })}
                        className={`${pillBase} ${pillIdle}`}
                      >
                        {r.name}
                      </button>
                    ))}
                  </div>
                  {(settings.customRecipes || []).length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {(settings.customRecipes || []).map((r) => (
                        <div key={r.id} className="inline-flex items-center rounded border border-[#D97757]/40 bg-[#141311] overflow-hidden">
                          <button
                            title={r.description}
                            onClick={() => onSave({ ...settings, ...r.patch })}
                            className="px-2 py-1 text-[10.5px] font-mono text-[#ECEAE4] hover:text-[#D97757] cursor-pointer"
                          >
                            {r.name}
                          </button>
                          <button
                            title={`Delete ${r.name}`}
                            onClick={() =>
                              onSave({
                                ...settings,
                                customRecipes: (settings.customRecipes || []).filter((x) => x.id !== r.id),
                              })
                            }
                            className="px-1.5 py-1 text-[10px] text-[#6E6A63] hover:text-rose-300 border-l border-[#2A2824] cursor-pointer"
                          >
                            ×
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="flex gap-2 pt-1">
                    <input
                      type="text"
                      className={fieldCls + ' !max-w-xs'}
                      placeholder="Save current settings as recipe…"
                      value={newRecipeName}
                      onChange={(e) => setNewRecipeName(e.target.value)}
                    />
                    <button
                      disabled={!newRecipeName.trim()}
                      className={btnCls}
                      onClick={() => {
                        const r = createCustomRecipe(newRecipeName, settings);
                        onSave({ ...settings, customRecipes: [...(settings.customRecipes || []), r] });
                        setNewRecipeName('');
                      }}
                    >
                      Save recipe
                    </button>
                  </div>
                </section>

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
                      <button
                        className={btnCls}
                        disabled={!settings.outputDir}
                        onClick={() => onSave({ ...settings, outputDir: '' })}
                      >
                        Reset
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-[11px] text-[#A6A29A]">Naming template</label>
                      <span className="text-[10px] font-mono text-[#6B9E78] truncate">→ {sampleName}</span>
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
                          className={`${pillBase} ${settings.nameTemplate === preset ? pillActive : pillIdle}`}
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

                  <div className="space-y-2 pt-1 border-t border-[#2A2824]/60">
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.skipExisting}
                        onChange={(e) => onSave({ ...settings, skipExisting: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Skip files whose output already exists</span>
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.notifyOnComplete}
                        onChange={(e) => onSave({ ...settings, notifyOnComplete: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Show notification when batch finishes</span>
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.autoOpenOutputOnComplete}
                        onChange={(e) => onSave({ ...settings, autoOpenOutputOnComplete: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Open output folder when batch finishes</span>
                    </label>
                  </div>
                </section>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <section className={sectionCard}>
                    <span className={sectionTitle}>Density</span>
                    <div className="flex gap-2">
                      {(['comfortable', 'compact'] as Density[]).map((d) => (
                        <button
                          key={d}
                          onClick={() => onSave({ ...settings, density: d })}
                          className={`flex-1 py-2 px-3 rounded-md text-xs font-medium capitalize border cursor-pointer transition-colors ${
                            settings.density === d ? pillActive : pillIdle
                          }`}
                        >
                          {d}
                        </button>
                      ))}
                    </div>
                    <p className="text-[10px] text-[#6E6A63]">
                      Compact tightens queue rows and sidebars for large batches.
                    </p>
                  </section>

                  <section className={sectionCard}>
                    <span className={sectionTitle}>Keyboard Shortcuts</span>
                    <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[10.5px] font-mono text-[#A6A29A]">
                      <span className="text-[#ECEAE4]">Ctrl+O</span><span>Open images</span>
                      <span className="text-[#ECEAE4]">Ctrl+Enter</span><span>Upscale queue</span>
                      <span className="text-[#ECEAE4]">Ctrl+V</span><span>Paste image</span>
                      <span className="text-[#ECEAE4]">Ctrl+,</span><span>Open settings</span>
                      <span className="text-[#ECEAE4]">← / →</span><span>Nudge slider (Shift=10%)</span>
                      <span className="text-[#ECEAE4]">Z</span><span>Toggle loupe</span>
                      <span className="text-[#ECEAE4]">Shift / Z + Scroll</span><span>Loupe zoom (2x–8x)</span>
                      <span className="text-[#ECEAE4]">D</span><span>Difference heatmap</span>
                      <span className="text-[#ECEAE4]">Space / B</span><span>Hold to blink original</span>
                      <span className="text-[#ECEAE4]">F / F11</span><span>Full view</span>
                      <span className="text-[#ECEAE4]">Double-click</span><span>Zoom / Fit</span>
                      <span className="text-[#ECEAE4]">Esc</span><span>Close modal / loupe</span>
                    </div>
                  </section>
                </div>
              </>
            )}

            {/* TAB: ENGINES & MODELS */}
            {tab === 'engines' && (
              <>
                <section className={sectionCard}>
                  <div className="flex items-center justify-between gap-2">
                    <span className={sectionTitle}>Default Model</span>
                    {onOpenModelGuide && (
                      <button
                        type="button"
                        onClick={onOpenModelGuide}
                        className="text-[10.5px] font-mono text-[#D97757] hover:text-[#E88D6E] cursor-pointer"
                      >
                        Open Model Guide →
                      </button>
                    )}
                  </div>
                  <select
                    className={fieldCls}
                    value={settings.model}
                    onChange={(e) => onSave({ ...settings, model: e.target.value })}
                  >
                    {renderModelOptions()}
                  </select>
                  {selectedSpec && (
                    <p className="text-[10.5px] text-[#6E6A63]">
                      <span className="font-mono text-[#A6A29A]">{selectedSpec.engine.toUpperCase()}</span> · {selectedSpec.architecture} ·{' '}
                      <span className={selectedSpec.nonCommercial ? 'text-amber-300' : 'text-[#A6A29A]'}>
                        {selectedSpec.license}{selectedSpec.nonCommercial ? ' (NC)' : ''}
                      </span>{' '}
                      — {selectedSpec.description}
                    </p>
                  )}
                  {selectedSpec?.slowWarning && (
                    <p className="text-[10px] font-mono text-amber-300">⚠ {selectedSpec.slowWarning}</p>
                  )}
                  {selectedEngine === 'ncnn' && installedNcnnIds !== null && !installedNcnnIds.includes(settings.model) && (
                    <p className="text-[10px] font-mono text-amber-300">
                      ⚠ Not found in engine models/ folder. Pick an installed model.
                    </p>
                  )}
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between">
                    <span className={sectionTitle}>Real-ESRGAN Engine (NCNN / Vulkan)</span>
                    <span
                      className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                        engineExists
                          ? 'text-[#6B9E78] border-[#6B9E78]/50 bg-[#6B9E78]/10'
                          : 'text-amber-300 border-amber-400/40 bg-amber-400/10'
                      }`}
                    >
                      {engineExists ? 'Ready' : settings.exePath ? 'Not found' : 'Not configured'}
                    </span>
                  </div>

                  <div className="flex gap-2">
                    <input
                      type="text"
                      className={fieldCls}
                      value={settings.exePath}
                      placeholder="realesrgan-ncnn-vulkan.exe"
                      onChange={(e) => onSave({ ...settings, exePath: e.target.value })}
                    />
                    <button className={btnCls} onClick={onPickExe}>
                      Browse…
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button className={btnCls} onClick={runDetect} disabled={detecting}>
                      {detecting ? 'Scanning…' : 'Auto-detect'}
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
                    <div className="space-y-1">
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
                    <div className="space-y-1">
                      {candidates.length === 0 ? (
                        <p className="text-[10.5px] font-mono text-[#A6A29A]">
                          No local installs found. Use Browse or Download engine.
                        </p>
                      ) : (
                        candidates.map((c) => (
                          <button
                            key={c}
                            onClick={() => onSave({ ...settings, exePath: c })}
                            className={`w-full text-left px-2.5 py-1.5 rounded border text-[11px] font-mono truncate cursor-pointer ${
                              settings.exePath === c
                                ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#ECEAE4]'
                                : 'bg-[#141311] border-[#2A2824] text-[#A6A29A] hover:text-[#ECEAE4]'
                            }`}
                          >
                            {c}
                          </button>
                        ))
                      )}
                    </div>
                  )}
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between flex-wrap gap-2">
                    <span className={sectionTitle}>ONNX Runtime (DirectML / CPU)</span>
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
                      Import .onnx…
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <div className="flex items-center gap-2">
                      <label className="text-[11px] text-[#A6A29A]">Provider</label>
                      <select
                        className={fieldCls + ' !w-56'}
                        value={settings.onnxProvider}
                        onChange={(e) => onSave({ ...settings, onnxProvider: e.target.value as OnnxProvider })}
                      >
                        <option value="dml">DirectML (GPU)</option>
                        <option value="cpu">CPU fallback</option>
                      </select>
                    </div>
                    <label className="flex items-center gap-2 cursor-pointer select-none ml-auto">
                      <input
                        type="checkbox"
                        checked={settings.onnxAllowFp16}
                        onChange={(e) => onSave({ ...settings, onnxAllowFp16: e.target.checked })}
                        className="accent-amber-400 w-3.5 h-3.5"
                      />
                      <span className="text-[10.5px] text-amber-300">Allow FP16 (DAT2 may drift)</span>
                    </label>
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
                          className={fieldCls + ' !w-20'}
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
                      const isDl =
                        onnxDownload &&
                        onnxDownload.modelId === spec.id &&
                        (onnxDownload.stage === 'downloading' || onnxDownload.stage === 'verifying');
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
                                  {spec.architecture} · {spec.scale}x
                                </span>
                                {spec.nonCommercial && (
                                  <span className="px-1.5 py-0.5 rounded border border-amber-400/40 bg-amber-400/10 text-[9px] font-mono text-amber-300">
                                    NC
                                  </span>
                                )}
                                {st?.downloaded && (
                                  <span className="px-1.5 py-0.5 rounded border border-[#6B9E78]/40 bg-[#6B9E78]/10 text-[9px] font-mono text-[#6B9E78]">
                                    Ready · {formatBytes(st.bytes)}
                                  </span>
                                )}
                              </div>
                              <div className="text-[10px] text-[#6E6A63] mt-0.5">
                                {spec.description}
                                {spec.expectedBytes && !st?.downloaded ? ` (~${formatBytes(spec.expectedBytes)})` : ''}
                              </div>
                              {spec.slowWarning && (
                                <div className="text-[9.5px] font-mono text-amber-300 mt-0.5">⚠ {spec.slowWarning}</div>
                              )}
                            </div>

                            <div className="flex items-center gap-1.5 shrink-0">
                              <button
                                className={settings.model === spec.id ? btnCls + ' !border-[#D97757]/60 !text-[#D97757]' : btnCls}
                                onClick={() => onSave({ ...settings, model: spec.id })}
                              >
                                {settings.model === spec.id ? 'Active' : 'Use'}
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
                                <span>{onnxDownload.percent}%</span>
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
                </section>
              </>
            )}

            {/* TAB: PROCESSING */}
            {tab === 'processing' && (
              <>
                <section className={sectionCard}>
                  <span className={sectionTitle}>Scale & Format</span>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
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
                            onClick={() => onSave({ ...settings, scale: s, postDownscale: false })}
                            className={`flex-1 py-1.5 rounded-md text-xs font-mono border cursor-pointer transition-colors ${
                              !settings.postDownscale && settings.scale === s ? pillActive : pillIdle
                            }`}
                          >
                            {s}x
                          </button>
                        ))}
                      </div>
                      <label className="flex items-center gap-2 pt-0.5 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={settings.postDownscale}
                          onChange={(e) => onSave({ ...settings, postDownscale: e.target.checked })}
                          className="accent-[#D97757] w-3.5 h-3.5"
                        />
                        <span className="text-xs text-[#ECEAE4]">4x → 2x post-downscale</span>
                      </label>
                    </div>

                    <div className="space-y-2">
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
                      {settings.format === 'jpg' && (
                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px] text-[#A6A29A]">
                            <span>JPG quality</span>
                            <span className="font-mono text-[#ECEAE4]">{clampJpgQuality(settings.jpgQuality)}%</span>
                          </div>
                          <input
                            type="range"
                            min={50}
                            max={100}
                            step={1}
                            value={clampJpgQuality(settings.jpgQuality)}
                            onChange={(e) => onSave({ ...settings, jpgQuality: clampJpgQuality(Number(e.target.value)) })}
                            className="w-full accent-[#D97757] cursor-pointer"
                          />
                        </div>
                      )}
                    </div>
                  </div>
                </section>

                <section className={sectionCard}>
                  <span className={sectionTitle}>NCNN / Vulkan Tiling</span>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <label className="text-[11px] text-[#A6A29A]">Tile size (0 = auto)</label>
                      <div className="flex flex-wrap gap-1.5 items-center">
                        <input
                          type="number"
                          min={0}
                          step={16}
                          className={fieldCls + ' !w-20'}
                          value={settings.tileSize}
                          onChange={(e) => onSave({ ...settings, tileSize: Math.max(0, Number(e.target.value) || 0) })}
                        />
                        {TILE_PRESETS.map((preset) => (
                          <button
                            key={preset}
                            onClick={() => onSave({ ...settings, tileSize: preset })}
                            className={`${pillBase} ${settings.tileSize === preset ? pillActive : pillIdle}`}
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
                          className={fieldCls + ' !w-20'}
                          value={settings.threads}
                          onChange={(e) => onSave({ ...settings, threads: e.target.value })}
                          onBlur={(e) => onSave({ ...settings, threads: normalizeThreads(e.target.value) })}
                        />
                        {THREAD_PRESETS.map((preset) => (
                          <button
                            key={preset}
                            onClick={() => onSave({ ...settings, threads: preset })}
                            className={`${pillBase} ${settings.threads === preset ? pillActive : pillIdle}`}
                          >
                            {preset}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="space-y-2 pt-2 border-t border-[#2A2824]/60">
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.overlappedTiling || settings.qualityMode}
                        disabled={settings.qualityMode}
                        onChange={(e) => onSave({ ...settings, overlappedTiling: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Overlapped tiling (feather-blend seams)</span>
                    </label>
                    {(settings.overlappedTiling || settings.qualityMode) && (
                      <div className="flex items-center gap-1.5 pl-6">
                        <span className="text-[10.5px] font-mono text-[#A6A29A]">Overlap:</span>
                        {OVERLAP_PRESETS.map((ov) => (
                          <button
                            key={ov}
                            disabled={settings.qualityMode}
                            onClick={() => onSave({ ...settings, tileOverlap: clampOverlap(ov) })}
                            className={`${pillBase} !py-0.5 ${(settings.qualityMode ? 64 : settings.tileOverlap) === ov ? pillActive : pillIdle}`}
                          >
                            {ov}px
                          </button>
                        ))}
                      </div>
                    )}
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.shiftedPass}
                        onChange={(e) => onSave({ ...settings, shiftedPass: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Shifted Pass 2 (blend second offset grid 50/50)</span>
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.tta || settings.qualityMode}
                        disabled={settings.qualityMode}
                        onChange={(e) => onSave({ ...settings, tta: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">TTA (-x, slower / higher quality)</span>
                    </label>
                    {settings.qualityMode && (
                      <p className="text-[10px] font-mono text-[#6E6A63] pl-6">
                        Quality mode locks overlap to 64px and TTA on. Switch Mode to Fast in General to customize.
                      </p>
                    )}
                  </div>

                  {Object.keys(settings.lastTileByGpuModel || {}).length > 0 && (
                    <div className="pt-2 border-t border-[#2A2824]/60 space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-mono text-[#A6A29A]">Learned safe tile sizes</span>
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
                </section>

                <section className={sectionCard}>
                  <span className={sectionTitle}>ONNX Tiling</span>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <label className="text-[11px] text-[#A6A29A]">Tile size</label>
                      <div className="flex flex-wrap gap-1.5">
                        {ONNX_TILE_OPTIONS.map((t) => (
                          <button
                            key={t}
                            onClick={() => onSave({ ...settings, onnxTileSize: t })}
                            className={`${pillBase} ${settings.onnxTileSize === t ? pillActive : pillIdle}`}
                          >
                            {t}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="space-y-1.5">
                      <label className="text-[11px] text-[#A6A29A]">Overlap (input px)</label>
                      <div className="flex flex-wrap gap-1.5">
                        {ONNX_OVERLAP_OPTIONS.map((ov) => (
                          <button
                            key={ov}
                            onClick={() => onSave({ ...settings, onnxOverlap: ov })}
                            className={`${pillBase} ${settings.onnxOverlap === ov ? pillActive : pillIdle}`}
                          >
                            {ov}px
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                  {Object.keys(settings.lastOnnxTileByProviderModel || {}).length > 0 && (
                    <div className="pt-2 border-t border-[#2A2824]/60 flex flex-wrap gap-1.5 items-center">
                      <span className="text-[10px] font-mono text-[#6E6A63]">Learned ONNX tiles:</span>
                      {Object.entries(settings.lastOnnxTileByProviderModel).map(([k, v]) => (
                        <span
                          key={k}
                          className="px-2 py-0.5 rounded bg-[#141311] border border-[#2A2824] text-[10px] font-mono text-[#6B9E78]"
                        >
                          {k} → {v}
                        </span>
                      ))}
                    </div>
                  )}
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between">
                    <span className={sectionTitle}>Finish (Cleanup & Polish)</span>
                    {detectFinishPreset(settings) === 'custom' && (
                      <span className="text-[9.5px] font-mono px-1.5 py-px rounded bg-[#141311] border border-[#2A2824] text-[#A6A29A]">
                        Custom
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {FINISH_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => onSave({ ...settings, ...p.patch })}
                        className={`${pillBase} ${detectFinishPreset(settings) === p.id ? pillActive : pillIdle}`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                  <p className="text-[10.5px] text-[#8D887F]">
                    {FINISH_PRESETS.find((p) => p.id === detectFinishPreset(settings))?.summary ||
                      'Custom sliders active. Click a Finish preset above to reset.'}
                  </p>
                  <button
                    type="button"
                    onClick={() => setPolishOpen((v) => !v)}
                    className="text-[10.5px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer pt-0.5"
                  >
                    {polishOpen ? '▾' : '▸'} Fine-tune sliders
                  </button>
                  {polishOpen && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 border-t border-[#2A2824]/60">
                    <div className="space-y-2.5">
                      <label className="flex items-center gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={Boolean(settings.preDeblock)}
                          onChange={(e) => onSave({ ...settings, preDeblock: e.target.checked })}
                          className="accent-[#D97757] w-3.5 h-3.5"
                        />
                        <span className="text-xs text-[#ECEAE4]">JPEG de-block before upscaling</span>
                      </label>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] text-[#A6A29A]">
                          <span>Pre-denoise</span>
                          <span className="font-mono text-[#ECEAE4]">{clampPct(settings.preDenoise)}%</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          value={clampPct(settings.preDenoise)}
                          onChange={(e) => onSave({ ...settings, preDenoise: Number(e.target.value) })}
                          className="w-full accent-[#D97757] cursor-pointer"
                        />
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] text-[#A6A29A]">
                          <span>Pre-deblur</span>
                          <span className="font-mono text-[#ECEAE4]">{clampPct(settings.preDeblur)}%</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          value={clampPct(settings.preDeblur)}
                          onChange={(e) => onSave({ ...settings, preDeblur: Number(e.target.value) })}
                          className="w-full accent-[#D97757] cursor-pointer"
                        />
                      </div>
                    </div>

                    <div className="space-y-2.5">
                      <label className="flex items-center gap-2 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={Boolean(settings.postColorMatch)}
                          onChange={(e) => onSave({ ...settings, postColorMatch: e.target.checked })}
                          className="accent-[#D97757] w-3.5 h-3.5"
                        />
                        <span className="text-xs text-[#ECEAE4]">Color match output to original</span>
                      </label>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] text-[#A6A29A]">
                          <span>Post-sharpen</span>
                          <span className="font-mono text-[#ECEAE4]">{clampPct(settings.postSharpen)}%</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          value={clampPct(settings.postSharpen)}
                          onChange={(e) => onSave({ ...settings, postSharpen: Number(e.target.value) })}
                          className="w-full accent-[#D97757] cursor-pointer"
                        />
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px] text-[#A6A29A]">
                          <span>Film grain recovery</span>
                          <span className="font-mono text-[#ECEAE4]">{clampPct(settings.postGrain)}%</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          value={clampPct(settings.postGrain)}
                          onChange={(e) => onSave({ ...settings, postGrain: Number(e.target.value) })}
                          className="w-full accent-[#D97757] cursor-pointer"
                        />
                      </div>
                    </div>
                  </div>
                  )}
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between">
                    <label className="flex items-center gap-2 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.ensembleEnabled}
                        onChange={(e) => onSave({ ...settings, ensembleEnabled: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className={sectionTitle}>Ensemble Blend</span>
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
                        <label className="text-[10.5px] text-[#A6A29A]">Secondary model</label>
                        <select
                          className={fieldCls}
                          value={settings.ensembleSecondaryModel}
                          onChange={(e) => onSave({ ...settings, ensembleSecondaryModel: e.target.value })}
                        >
                          {renderModelOptions()}
                        </select>
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between text-[10px] font-mono text-[#A6A29A]">
                          <span className="truncate max-w-[48%]">{settings.model}</span>
                          <span className="truncate max-w-[48%]">{settings.ensembleSecondaryModel}</span>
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
                </section>
              </>
            )}

            {/* TAB: FACES */}
            {tab === 'faces' && (
              <section className={sectionCard}>
                <span className={sectionTitle}>Face & Eye Restore</span>

                <label className="flex items-center gap-2.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={settings.faceRestore}
                    onChange={(e) => onSave({ ...settings, faceRestore: e.target.checked })}
                    className="accent-[#D97757] w-3.5 h-3.5"
                  />
                  <span className="text-xs text-[#ECEAE4]">
                    Fix blurry or tiny low-res faces after upscaling (works with NCNN & ONNX)
                  </span>
                </label>
                <p className="text-[10.5px] text-amber-300/90 pl-6 -mt-1.5">
                  Leave this off on sharp portraits — GFPGAN/CodeFormer replace skin texture and can erase freckles or moles.
                </p>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label className="text-[11px] text-[#A6A29A]">Face model</label>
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
                      className="w-full accent-[#D97757] cursor-pointer mt-2"
                    />
                  </div>
                </div>

                {settings.faceRestoreModel === 'codeformer' && (
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-[#A6A29A]">
                      <span>CodeFormer fidelity (w) — higher keeps original features</span>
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

                <div className="space-y-1.5 pt-2 border-t border-[#2A2824]/60">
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
                              {spec.nonCommercial && (
                                <span className="px-1.5 py-0.5 rounded border border-amber-400/40 bg-amber-400/10 text-[9px] font-mono text-amber-300">
                                  NC
                                </span>
                              )}
                              {st?.downloaded && (
                                <span className="px-1.5 py-0.5 rounded border border-[#6B9E78]/40 bg-[#6B9E78]/10 text-[9px] font-mono text-[#6B9E78]">
                                  Ready · {formatBytes(st.bytes)}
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
                              <span>{faceDownload.percent}%</span>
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
            )}

            {/* TAB: AUTOMATION */}
            {tab === 'automation' && (
              <>
                <section className={sectionCard}>
                  <span className={sectionTitle}>Background Progress</span>
                  <div className="space-y-2">
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.floatingProgressHud}
                        onChange={(e) => onSave({ ...settings, floatingProgressHud: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Floating mini progress pill (draggable, always on top)</span>
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.taskbarProgress}
                        onChange={(e) => onSave({ ...settings, taskbarProgress: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Windows taskbar progress bar</span>
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={settings.systemTray}
                        onChange={(e) => onSave({ ...settings, systemTray: e.target.checked })}
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">System tray icon with Pause/Cancel menu</span>
                    </label>
                  </div>
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between gap-2">
                    <span className={sectionTitle}>Watch Folder</span>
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
                          ? `Paused${watchStatus.bufferedCount ? ` (${watchStatus.bufferedCount})` : ''}`
                          : 'Watching'
                        : 'Stopped'}
                    </span>
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      className={fieldCls}
                      value={settings.watchFolderPath}
                      placeholder="Folder to auto-queue newly dropped images"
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
                      <button className={watchStatus?.active ? btnCls : primaryBtnCls} onClick={onToggleWatch}>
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
                        className="accent-[#D97757] w-3.5 h-3.5"
                      />
                      <span className="text-xs text-[#ECEAE4]">Auto-upscale dropped images</span>
                    </label>
                  </div>
                </section>

                <section className={sectionCard}>
                  <div className="flex items-center justify-between gap-2">
                    <span className={sectionTitle}>Storage & Maintenance</span>
                    <span className="text-[10px] font-mono text-[#A6A29A]">
                      {diskUsage ? `Total: ${formatBytes(diskUsage.totalBytes)}` : 'Measuring…'}
                    </span>
                  </div>
                  {diskUsage && (
                    <div className="grid grid-cols-2 sm:grid-cols-6 gap-2">
                      {[
                        { label: 'Engine', stat: diskUsage.engine },
                        { label: 'ONNX', stat: diskUsage.onnxModels },
                        { label: 'Faces', stat: diskUsage.faceModels },
                        { label: 'Pasted', stat: diskUsage.pasted },
                        { label: 'Thumbs', stat: diskUsage.thumbs },
                        { label: 'Temp', stat: diskUsage.temp },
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
                      Refresh
                    </button>
                    <button
                      className={btnCls + ' hover:!border-[#D97757]/60'}
                      disabled={cleaningTemp || running || !diskUsage || diskUsage.temp.bytes === 0}
                      onClick={() => void handleCleanupTemp()}
                      title={running ? 'Wait for the current job to finish' : 'Remove leftover xscalar-* temp files'}
                    >
                      {cleaningTemp ? 'Cleaning…' : 'Clean temp files'}
                    </button>
                    <button
                      className={btnCls}
                      disabled={!diskUsage || diskUsage.thumbs.bytes === 0}
                      onClick={() => {
                        void window.xscalar?.clearThumbCache?.().then((res) => {
                          setDiskUsage(res.usage);
                          setCleanupMsg(`Cleared ${res.removed} thumb${res.removed === 1 ? '' : 's'} (${formatBytes(res.freedBytes)}).`);
                        });
                      }}
                    >
                      Clear thumbs
                    </button>
                    <button className={btnCls} onClick={() => void window.xscalar?.openUserData?.()}>
                      Open data folder
                    </button>
                    {cleanupMsg && (
                      <span className="text-[10.5px] font-mono text-[#6B9E78]">{cleanupMsg}</span>
                    )}
                  </div>
                </section>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
