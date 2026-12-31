import { useEffect, useState } from 'react';
import {
  getModelGuideEntry,
  MODEL_GUIDE,
  resolveModel,
} from '../lib/models';
import type { ModelGuideCategory, ModelGuideSpeed } from '../lib/models';
import type { OnnxModelStatus } from '../vite-env';

interface ModelGuideModalProps {
  activeModelId: string;
  autoMode: boolean;
  installedNcnnIds: string[] | null;
  onnxModels: OnnxModelStatus[];
  onSelectModel: (modelId: string) => void;
  onEnableAutoMode: () => void;
  onClose: () => void;
}

const CATEGORIES: readonly { id: 'all' | ModelGuideCategory; label: string }[] = [
  { id: 'all', label: 'All (13)' },
  { id: 'photo', label: 'Photos & Portraits' },
  { id: 'compressed', label: 'Old / Compressed' },
  { id: 'anime', label: 'Anime & Art' },
  { id: 'heavy', label: 'Max Detail (Slow)' },
];

const QUICK_PICKS: readonly { label: string; hint: string; modelId: string }[] = [
  { label: 'People & portraits', hint: 'Natural skin & hair', modelId: '4xPurePhoto-RealPLSKR' },
  { label: 'Everyday photos', hint: 'Reliable classic', modelId: 'realesrgan-x4plus' },
  { label: 'Crisp textures', hint: 'Buildings & detail', modelId: '4x-UltraSharpV2_Lite' },
  { label: 'Old / blurry JPEGs', hint: 'Fixes compression', modelId: '4xNomos8kSC' },
  { label: 'Anime & line art', hint: 'Clean flat colors', modelId: 'realesrgan-x4plus-anime' },
];

const speedBadge: Record<ModelGuideSpeed, { label: string; cls: string }> = {
  fast: {
    label: 'Fast',
    cls: 'border-[#6B9E78]/40 bg-[#6B9E78]/10 text-[#7AB388]',
  },
  balanced: {
    label: 'Balanced',
    cls: 'border-[#D4A853]/40 bg-[#D4A853]/10 text-[#E0B96B]',
  },
  slow: {
    label: 'Slow · 4 GB warning',
    cls: 'border-amber-400/45 bg-amber-400/12 text-amber-300',
  },
};

export function ModelGuideModal({
  activeModelId,
  autoMode,
  installedNcnnIds,
  onnxModels,
  onSelectModel,
  onEnableAutoMode,
  onClose,
}: ModelGuideModalProps) {
  const [filter, setFilter] = useState<'all' | ModelGuideCategory>('all');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onClose]);

  const isModelAvailable = (modelId: string): { available: boolean; statusText: string } => {
    const spec = resolveModel(modelId);
    if (!spec) return { available: false, statusText: 'Unavailable' };
    if (spec.engine === 'onnx') {
      const st = onnxModels.find((x) => x.id === modelId);
      return {
        available: true,
        statusText: st?.downloaded ? 'Ready' : 'Auto-downloads',
      };
    }
    if (installedNcnnIds === null) {
      return { available: true, statusText: 'NCNN' };
    }
    return installedNcnnIds.includes(modelId)
      ? { available: true, statusText: 'Installed' }
      : { available: false, statusText: 'Not installed' };
  };

  const entries = filter === 'all' ? MODEL_GUIDE : MODEL_GUIDE.filter((e) => e.category === filter);

  return (
    <div
      className="fixed inset-0 z-[60] bg-black/72 backdrop-blur-[4px] flex items-center justify-center p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-enter w-full max-w-4xl max-h-[86vh] flex flex-col bg-[#181714] border border-[#34302A] rounded-2xl shadow-[0_28px_80px_rgba(0,0,0,0.72),inset_0_1px_0_rgba(255,248,235,0.05)] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 bg-[#131210] border-b border-[#2A2722] shrink-0">
          <div>
            <h2 className="text-lg font-serif-editorial font-semibold text-[#F3F1EB]">
              Model Guide
            </h2>
            <p className="text-[11px] text-[#8D887F]">
              Plain-English recommendations — pick one below, or let Auto Mode choose for you.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                onEnableAutoMode();
                onClose();
              }}
              className={`px-2.5 py-1.5 text-xs font-medium rounded-md border cursor-pointer transition-colors ${
                autoMode
                  ? 'bg-[#D4A853]/20 border-[#D4A853]/55 text-[#E0B96B]'
                  : 'bg-[#22211E] border-[#312F2B] text-[#E0B96B] hover:bg-[#D4A853]/15 hover:border-[#D4A853]/45'
              }`}
            >
              {autoMode ? '● Auto Mode active' : 'Not sure? Use Auto Mode'}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md cursor-pointer"
            >
              Done (Esc)
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {/* Quick Start picker */}
          <div className="studio-card rounded-xl p-3.5 space-y-2.5">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold">
              Quick Pick — What are you upscaling?
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
              {QUICK_PICKS.map((q) => {
                const avail = isModelAvailable(q.modelId);
                const selected = !autoMode && activeModelId === q.modelId;
                const entry = getModelGuideEntry(q.modelId);
                const spec = resolveModel(q.modelId);
                return (
                  <button
                    key={q.label}
                    type="button"
                    disabled={!avail.available}
                    title={entry?.summary}
                    onClick={() => {
                      onSelectModel(q.modelId);
                      onClose();
                    }}
                    className={`text-left p-2.5 rounded-lg border transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                      selected
                        ? 'bg-[#D97757]/16 border-[#D97757]/60 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                        : 'bg-[#141311] border-[#2A2722] hover:border-[#D97757]/45 hover:bg-[#1E1C19]'
                    }`}
                  >
                    <div className="text-[11px] font-semibold text-[#ECEAE4] leading-tight">
                      {q.label}
                    </div>
                    <div className="text-[9.5px] text-[#8D887F] mt-0.5">{q.hint}</div>
                    <div className="text-[9px] font-mono text-[#D97757] mt-1.5 truncate">
                      {spec?.displayName || q.modelId}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Filter pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            {CATEGORIES.map((c) => {
              const active = filter === c.id;
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setFilter(c.id)}
                  className={`px-2.5 py-1 rounded-full text-[11px] font-medium border cursor-pointer transition-colors ${
                    active
                      ? 'bg-[#D97757]/18 border-[#D97757]/60 text-[#ECEAE4]'
                      : 'bg-[#141311] border-[#2A2722] text-[#A6A29A] hover:text-[#ECEAE4] hover:border-[#3A362F]'
                  }`}
                >
                  {c.label}
                </button>
              );
            })}
          </div>

          {/* Model cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {entries.map((entry) => {
              const spec = resolveModel(entry.modelId);
              if (!spec) return null;
              const avail = isModelAvailable(entry.modelId);
              const selected = !autoMode && activeModelId === entry.modelId;
              const spd = speedBadge[entry.speed];
              return (
                <div
                  key={entry.modelId}
                  className={`rounded-xl p-3.5 border transition-colors flex flex-col gap-2 ${
                    selected
                      ? 'bg-[#24201C] border-[#D97757]/60 shadow-[inset_0_1px_0_rgba(255,255,255,0.05)]'
                      : 'studio-card'
                  } ${!avail.available ? 'opacity-65' : ''}`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center flex-wrap gap-1.5">
                        <span className="text-[12.5px] font-semibold text-[#F1EFE9]">
                          {spec.displayName}
                        </span>
                        {entry.recommended && (
                          <span className="px-1.5 py-px rounded bg-[#D97757]/18 border border-[#D97757]/45 text-[8.5px] font-mono uppercase tracking-wide text-[#E58A6B]">
                            Top pick
                          </span>
                        )}
                      </div>
                      <div className="text-[10.5px] text-[#D4A853] font-medium mt-0.5">
                        Best for: {entry.bestFor}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={!avail.available}
                      onClick={() => {
                        onSelectModel(entry.modelId);
                        onClose();
                      }}
                      className={`px-2.5 py-1 rounded-md text-[10.5px] font-medium border shrink-0 cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                        selected
                          ? 'bg-[#D97757]/20 border-[#D97757]/60 text-[#E58A6B]'
                          : 'bg-[#22211E] border-[#35322C] text-[#ECEAE4] hover:border-[#D97757]/55 hover:bg-[#2C2824]'
                      }`}
                    >
                      {selected ? 'Active' : avail.available ? 'Use' : 'Missing'}
                    </button>
                  </div>

                  <p className="text-[11px] text-[#A6A29A] leading-relaxed">
                    {entry.summary}
                  </p>

                  {entry.watchOut && (
                    <p className="text-[10px] font-mono text-amber-300/90 leading-snug">
                      Note: {entry.watchOut}
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5 mt-auto">
                    <span className={`px-1.5 py-0.5 rounded border text-[9px] font-mono ${spd.cls}`}>
                      {spd.label}
                    </span>
                    <span className="px-1.5 py-0.5 rounded border border-[#2F2C27] bg-[#141311] text-[9px] font-mono text-[#A6A29A]">
                      {spec.engine.toUpperCase()} · {spec.architecture}
                    </span>
                    <span
                      className={`px-1.5 py-0.5 rounded border text-[9px] font-mono ${
                        avail.available
                          ? 'border-[#2F2C27] bg-[#141311] text-[#8D887F]'
                          : 'border-amber-400/35 bg-amber-400/10 text-amber-300'
                      }`}
                    >
                      {avail.statusText}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
