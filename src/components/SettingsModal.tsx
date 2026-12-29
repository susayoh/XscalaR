import { useState } from 'react';
import {
  clampJpgQuality,
  clampOverlap,
  effectiveScale,
  formatBytes,
  formatOutputName,
  MODELS,
  NAME_TEMPLATE_PRESETS,
  normalizeThreads,
  OVERLAP_PRESETS,
  THREAD_PRESETS,
  TILE_PRESETS,
} from '../lib/engine';
import type { Density, Format, Model, Settings } from '../lib/engine';
import type { EngineDetectionResult, EngineDownloadProgress } from '../vite-env';

interface SettingsModalProps {
  settings: Settings;
  engineExists: boolean;
  downloadProgress: EngineDownloadProgress | null;
  downloading: boolean;
  onSave: (next: Settings) => void;
  onClose: () => void;
  onPickExe: () => void;
  onDetectEngine: () => Promise<EngineDetectionResult | null>;
  onDownloadEngine: () => void;
  onCancelDownload: () => void;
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

const MODEL_META: Record<Model, string> = {
  'realesrgan-x4plus': 'General photos & sharp textures',
  'ultramix-balanced-4x': 'Balanced sharpness & natural detail (non-commercial)',
  'high-fidelity-4x': 'HFA2k — smooth textures, paintings & illustrations',
  'remacri-4x': 'Natural photo detail & sharpness (non-commercial)',
  'realesrnet-x4plus': 'Smoother, less hallucinated detail',
  'realesrgan-x4plus-anime': 'Anime, line art & illustrations',
};

export function SettingsModal({
  settings,
  engineExists,
  downloadProgress,
  downloading,
  onSave,
  onClose,
  onPickExe,
  onDetectEngine,
  onDownloadEngine,
  onCancelDownload,
  onPickOutputFolder,
}: SettingsModalProps) {
  const [candidates, setCandidates] = useState<string[] | null>(null);
  const [detecting, setDetecting] = useState(false);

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
    model: settings.model,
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
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1">
                <label className="text-[11px] text-[#A6A29A]">Model</label>
                <select
                  className={fieldCls}
                  value={settings.model}
                  onChange={(e) => onSave({ ...settings, model: e.target.value as Model })}
                >
                  {MODELS.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
                <p className="text-[10px] text-[#6E6A63]">{MODEL_META[settings.model]}</p>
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
