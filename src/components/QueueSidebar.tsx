import React, { useState } from 'react';
import { formatBytes, formatDuration, hasJobConfigOverride } from '../lib/engine';
import type { HistoryEntry, Job } from '../lib/engine';
import { engineForModel } from '../lib/models';
import type { ModelSpec } from '../lib/models';
import type { WatchFolderStatus } from '../vite-env';

export interface QueueItem extends Job {
  thumb?: string;
  smallThumb?: string;
  outThumb?: string;
}

interface QueueSidebarProps {
  items: QueueItem[];
  selectedId: string | null;
  history: HistoryEntry[];
  running: boolean;
  compact: boolean;
  customOnnxModels?: ModelSpec[];
  watchStatus?: WatchFolderStatus;
  watchFolderPath?: string;
  onSelect: (id: string) => void;
  onReorder: (fromIndex: number, toIndex: number) => void;
  onRemoveItem: (id: string) => void;
  onCancelItem: (id: string) => void;
  onResumeItem?: (id: string) => void;
  onRemoveDone: () => void;
  onClearQueue: () => void;
  onReopenHistory: (entry: HistoryEntry) => void;
  onRemoveHistoryItem: (target: { id?: string; index: number }) => void;
  onClearHistory: () => void;
  onToggleWatch?: () => void;
  onToggleWatchPause?: () => void;
  onPickWatchFolder?: () => void;
}

const statusColor: Record<string, string> = {
  queued: '#A6A29A',
  running: '#E5A93C',
  done: '#6B9E78',
  skipped: '#7BA5B8',
  error: '#f43f5e',
  cancelled: '#6E6A63',
};

const DND_MIME = 'application/x-xscalar-job';

export function QueueSidebar({
  items,
  selectedId,
  history,
  running,
  compact,
  customOnnxModels = [],
  watchStatus,
  watchFolderPath,
  onSelect,
  onReorder,
  onRemoveItem,
  onCancelItem,
  onResumeItem,
  onRemoveDone,
  onClearQueue,
  onReopenHistory,
  onRemoveHistoryItem,
  onClearHistory,
  onToggleWatch,
  onToggleWatchPause,
  onPickWatchFolder,
}: QueueSidebarProps) {
  const [tab, setTab] = useState<'queue' | 'recent'>('queue');
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dropIndex, setDropIndex] = useState<number | null>(null);

  const completedCount = items.filter((i) => i.status === 'done' || i.status === 'skipped').length;

  const handleDragStart = (e: React.DragEvent<HTMLDivElement>, index: number) => {
    setDragIndex(index);
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData(DND_MIME, String(index));
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>, index: number) => {
    if (!e.dataTransfer.types.includes(DND_MIME)) return;
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = 'move';
    setDropIndex(index);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>, targetIndex: number) => {
    if (!e.dataTransfer.types.includes(DND_MIME)) return;
    e.preventDefault();
    e.stopPropagation();
    const raw = e.dataTransfer.getData(DND_MIME);
    const fromIndex = Number(raw);
    if (Number.isInteger(fromIndex) && fromIndex !== targetIndex) {
      onReorder(fromIndex, targetIndex);
    }
    setDragIndex(null);
    setDropIndex(null);
  };

  const handleDragEnd = () => {
    setDragIndex(null);
    setDropIndex(null);
  };

  return (
    <aside className={`${compact ? 'w-60' : 'w-[276px]'} shrink-0 bg-[#131210] border-r border-[#2A2722] flex flex-col min-h-0`}>
      {/* Tab bar */}
      <div className="flex border-b border-[#2A2824]">
        <button
          onClick={() => setTab('queue')}
          className={`flex-1 py-2 text-[10px] font-mono uppercase tracking-wider font-semibold border-b-2 transition-colors cursor-pointer ${
            tab === 'queue'
              ? 'border-[#D97757] text-[#D97757] bg-[#181715]'
              : 'border-transparent text-[#A6A29A] hover:text-[#ECEAE4]'
          }`}
        >
          Queue ({items.length})
        </button>
        <button
          onClick={() => setTab('recent')}
          className={`flex-1 py-2 text-[10px] font-mono uppercase tracking-wider font-semibold border-b-2 transition-colors cursor-pointer ${
            tab === 'recent'
              ? 'border-[#D97757] text-[#D97757] bg-[#181715]'
              : 'border-transparent text-[#A6A29A] hover:text-[#ECEAE4]'
          }`}
        >
          Recent ({history.length})
        </button>
      </div>

      {tab === 'queue' ? (
        <>
          <div className="px-2.5 py-1.5 flex items-center justify-between border-b border-[#2A2824]/60">
            <span className="text-[10px] font-mono text-[#6E6A63]">Drag rows to reorder</span>
            <div className="flex items-center gap-2">
              <button
                disabled={completedCount === 0}
                className="text-[10px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                onClick={onRemoveDone}
              >
                remove done
              </button>
              <button
                disabled={!items.length || running}
                className="text-[10px] font-mono text-[#A6A29A] hover:text-rose-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                onClick={onClearQueue}
              >
                clear
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto px-2 py-2 space-y-1.5">
            {!items.length && (
              <div className="mx-1 mt-3 px-3 py-6 rounded-lg border border-dashed border-[#2F2C27] bg-[#171613]/60 text-center space-y-1.5">
                <div className="text-[11px] font-medium text-[#BDB8AE]">Queue is empty</div>
                <p className="text-[10.5px] text-[#7A756C] leading-relaxed">
                  Drop images here, press <span className="kbd-cap">Ctrl+V</span>, or click <strong className="text-[#ECEAE4] font-medium">Open images</strong>.
                </p>
              </div>
            )}

            {items.map((it, idx) => {
              const isSelected = selectedId === it.id;
              const isRunning = it.status === 'running';
              const showDropBefore = dropIndex === idx && dragIndex !== null && dragIndex > idx;
              const showDropAfter = dropIndex === idx && dragIndex !== null && dragIndex < idx;

              return (
                <div
                  key={it.id}
                  draggable={!isRunning}
                  onDragStart={(e) => handleDragStart(e, idx)}
                  onDragOver={(e) => handleDragOver(e, idx)}
                  onDrop={(e) => handleDrop(e, idx)}
                  onDragEnd={handleDragEnd}
                  onClick={() => onSelect(it.id)}
                  className={`group relative rounded-lg border transition-all duration-150 cursor-pointer ${
                    compact ? 'p-1.5' : 'p-2'
                  } ${
                    isSelected
                      ? 'bg-[#25221E] border-[#D97757]/55 border-l-2 border-l-[#D97757] shadow-[0_2px_10px_rgba(0,0,0,0.28)]'
                      : 'bg-[#1A1815] border-[#2A2722] hover:bg-[#211F1B] hover:border-[#39352E]'
                  } ${dragIndex === idx ? 'opacity-50' : ''} ${
                    showDropBefore ? 'border-t-2 border-t-[#D97757]' : ''
                  } ${showDropAfter ? 'border-b-2 border-b-[#D97757]' : ''}`}
                >
                  <div className="flex gap-2 items-center">
                    {(it.smallThumb || it.thumb) ? (
                      <img
                        src={it.smallThumb || it.thumb}
                        draggable={false}
                        decoding="async"
                        loading="lazy"
                        className={`${compact ? 'w-9 h-9' : 'w-11 h-11'} object-cover rounded shrink-0 border border-[#312F2B]`}
                      />
                    ) : (
                      <div
                        className={`${compact ? 'w-9 h-9' : 'w-11 h-11'} rounded bg-[#141311] border border-[#2A2824] shrink-0 grid place-items-center text-[9px] font-mono text-[#6E6A63]`}
                      >
                        IMG
                      </div>
                    )}

                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1">
                        <span className="text-xs truncate flex-1 text-[#ECEAE4]">
                          {it.input.split(/[\\/]/).pop()}
                        </span>
                        {(isRunning || (running && it.status === 'queued')) ? (
                          <button
                            title="Cancel this item"
                            onClick={(e) => {
                              e.stopPropagation();
                              onCancelItem(it.id);
                            }}
                            className="text-[10px] font-mono px-1 rounded text-amber-300 hover:bg-amber-400/20 cursor-pointer shrink-0"
                          >
                            cancel
                          </button>
                        ) : (
                          <button
                            title="Remove from queue"
                            onClick={(e) => {
                              e.stopPropagation();
                              onRemoveItem(it.id);
                            }}
                            className="opacity-0 group-hover:opacity-100 text-[11px] leading-none px-1 rounded text-[#A6A29A] hover:text-rose-300 hover:bg-rose-500/15 transition-opacity cursor-pointer shrink-0"
                          >
                            ×
                          </button>
                        )}
                      </div>

                      <div className="text-[10px] font-mono text-[#A6A29A] truncate">
                        {it.inStat?.width ? `${it.inStat.width}×${it.inStat.height}` : '—'} · {formatBytes(it.inStat?.bytes)}
                      </div>

                      {hasJobConfigOverride(it) && (
                        <div className="mt-0.5 flex items-center gap-1 min-w-0">
                          <span
                            className="inline-block px-1 py-px rounded bg-[#D97757]/15 border border-[#D97757]/50 text-[8.5px] font-mono text-[#D97757] truncate max-w-full"
                            title="This image uses custom per-image settings"
                          >
                            custom
                            {it.configOverride?.autoMode ? ' · auto' : ''}
                            {!it.configOverride?.autoMode && it.configOverride?.model
                              ? ` · ${engineForModel(it.configOverride.model, customOnnxModels).toUpperCase()} · ${it.configOverride.model}`
                              : ''}
                            {!it.configOverride?.autoMode && it.configOverride?.ensembleEnabled ? ' · +blend' : ''}
                            {it.configOverride?.faceRestore ? ' · +face' : ''}
                          </span>
                        </div>
                      )}

                      <div className="flex items-center justify-between gap-1 mt-0.5">
                        <span
                          className="inline-flex items-center gap-1 text-[10px] font-mono truncate"
                          style={{ color: statusColor[it.status] || '#A6A29A' }}
                          title={it.error}
                        >
                          <span
                            className="w-1.5 h-1.5 rounded-full shrink-0"
                            style={{ background: statusColor[it.status] || '#A6A29A' }}
                          />
                          {it.status === 'running'
                            ? `${Math.round(it.progress ?? 0)}%`
                            : it.status}
                          {it.status === 'error' && it.error ? `: ${it.error.slice(0, 22)}` : ''}
                        </span>
                        <span className="text-[9px] font-mono text-[#6E6A63] shrink-0">
                          {it.status === 'running' && it.etaSeconds != null
                            ? `ETA ${formatDuration(it.etaSeconds)}`
                            : (it.status === 'done' && it.elapsedMs != null)
                              ? `${it.provider ? `${it.provider} · ` : ''}${formatDuration(it.elapsedMs / 1000)}`
                              : ''}
                        </span>
                      </div>
                    </div>
                  </div>

                  {it.status === 'running' && (
                    <div className="mt-1.5 h-1.5 rounded-full bg-[#12110F] border border-[#2A2722]/70 overflow-hidden">
                      <div
                        className="h-full progress-fill-warm rounded-full transition-all duration-200"
                        style={{ width: `${Math.max(2, Math.min(100, it.progress ?? 0))}%` }}
                      />
                    </div>
                  )}

                  {it.status === 'error' && it.resumeDir && onResumeItem && (
                    <button
                      disabled={running}
                      onClick={(e) => {
                        e.stopPropagation();
                        onResumeItem(it.id);
                      }}
                      className="mt-1.5 w-full py-1 px-2 rounded bg-[#D97757]/15 hover:bg-[#D97757]/25 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757] cursor-pointer disabled:opacity-40"
                    >
                      Resume failed tiles{it.failedTileIndex != null ? ` (from #${it.failedTileIndex + 1})` : ''}
                    </button>
                  )}

                  {it.status === 'done' && it.qualityScore && (
                    <div
                      className="mt-1 flex items-center justify-between gap-1 text-[9px] font-mono"
                      title={`${it.autoSummary || 'Auto Mode'}\nSharpness: ${it.qualityScore.sharpness}/10 · Faithfulness: ${it.qualityScore.faithfulness}/10 · Artifacts: ${it.qualityScore.artifactSafety}/10\n${it.qualityScore.notes.join(' | ')}`}
                    >
                      <span className="text-[#D4A853] truncate">
                        {it.qualityScore.category ? `Auto · ${it.qualityScore.category}` : 'Auto'}
                        {it.qualityScore.verdict === 'rebalanced' ? ' (tuned)' : ''}
                      </span>
                      <span
                        className={`px-1 py-px rounded border shrink-0 ${
                          it.qualityScore.overall >= 8
                            ? 'border-[#6B9E78]/50 bg-[#6B9E78]/10 text-[#6B9E78]'
                            : it.qualityScore.overall >= 6.5
                              ? 'border-[#D4A853]/50 bg-[#D4A853]/10 text-[#D4A853]'
                              : 'border-rose-400/50 bg-rose-400/10 text-rose-300'
                        }`}
                      >
                        {it.qualityScore.overall.toFixed(1)}/10
                      </span>
                    </div>
                  )}

                  {it.status === 'done' && it.flaggedTiles && it.flaggedTiles.length > 0 && (
                    <div
                      className="mt-1 text-[9px] font-mono text-amber-300/90 truncate"
                      title={`Flagged tiles: ${it.flaggedTiles.map((x) => x + 1).join(', ')}; Rerun: ${(it.rerunTiles || []).map((x) => x + 1).join(', ')}`}
                    >
                      Audit: {it.flaggedTiles.length} flagged, {it.rerunTiles?.length ?? 0} rerun
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      ) : (
        <>
          <div className="px-2.5 py-1.5 flex items-center justify-between border-b border-[#2A2824]/60">
            <span className="text-[10px] font-mono text-[#6E6A63]">Click a run to re-open</span>
            <button
              disabled={!history.length}
              onClick={onClearHistory}
              className="text-[10px] font-mono text-[#A6A29A] hover:text-rose-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
            >
              clear
            </button>
          </div>

          <div className="flex-1 overflow-y-auto px-2 py-2 space-y-1.5">
            {!history.length && (
              <p className="text-xs text-[#A6A29A] px-1.5 py-6 text-center">
                No completed runs yet.
              </p>
            )}

            {history.map((h, i) => {
              const hasItems = Boolean(h.items && h.items.length > 0);
              return (
                <div
                  key={h.id || `${h.at}-${i}`}
                  role={hasItems ? 'button' : undefined}
                  tabIndex={hasItems ? 0 : -1}
                  onClick={() => hasItems && onReopenHistory(h)}
                  onKeyDown={(e) => {
                    if (hasItems && (e.key === 'Enter' || e.key === ' ')) {
                      e.preventDefault();
                      onReopenHistory(h);
                    }
                  }}
                  className={`group w-full text-left rounded-md border border-[#312F2B] bg-[#22211E] hover:bg-[#2C2A26] transition-colors ${
                    compact ? 'p-1.5' : 'p-2'
                  } ${hasItems ? 'cursor-pointer' : 'opacity-60 cursor-default'}`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-[11px] font-mono text-[#ECEAE4] truncate">
                      {h.count} image{h.count === 1 ? '' : 's'} · x{h.scale}
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      {hasItems && (
                        <span className="text-[10px] font-mono text-[#D97757]">Re-open</span>
                      )}
                      <button
                        type="button"
                        title="Delete this run from history"
                        aria-label="Delete run from history"
                        onClick={(e) => {
                          e.stopPropagation();
                          onRemoveHistoryItem({ id: h.id, index: i });
                        }}
                        className="opacity-0 group-hover:opacity-100 focus:opacity-100 text-[11px] leading-none px-1 py-0.5 rounded text-[#A6A29A] hover:text-rose-300 hover:bg-rose-500/15 transition-opacity cursor-pointer"
                      >
                        ×
                      </button>
                    </div>
                  </div>
                  <div className="text-[10px] font-mono text-[#A6A29A] truncate mt-0.5">
                    {h.model}{h.format ? ` · ${h.format}` : ''}
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-[#6E6A63] mt-0.5">
                    <span>{new Date(h.at).toLocaleString()}</span>
                    {(h.completed != null || h.failed != null) && (
                      <span>
                        <span className="text-[#6B9E78]">{h.completed ?? 0}✓</span>
                        {(h.skipped ?? 0) > 0 && <span className="text-[#7BA5B8] ml-1">{h.skipped}⤳</span>}
                        {(h.failed ?? 0) > 0 && <span className="text-rose-400 ml-1">{h.failed}✕</span>}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* Watch Folder footer bar */}
      <div className="shrink-0 border-t border-[#2A2824] bg-[#181715] px-2.5 py-2 space-y-1.5">
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                watchStatus?.active
                  ? watchStatus.paused
                    ? 'bg-amber-400'
                    : 'bg-[#6B9E78] animate-pulse'
                  : 'bg-[#6E6A63]/60'
              }`}
            />
            <span className="text-[9.5px] font-mono uppercase tracking-wider text-[#A6A29A] truncate">
              {watchStatus?.active
                ? watchStatus.paused
                  ? `Paused${watchStatus.bufferedCount ? ` (${watchStatus.bufferedCount})` : ''}`
                  : 'Watching'
                : 'Watch Folder'}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {watchStatus?.active && onToggleWatchPause && (
              <button
                onClick={onToggleWatchPause}
                className="px-1.5 py-0.5 rounded text-[9.5px] font-mono border border-[#312F2B] bg-[#22211E] hover:bg-[#2C2A26] text-[#ECEAE4] cursor-pointer"
              >
                {watchStatus.paused ? 'Resume' : 'Pause'}
              </button>
            )}
            {onToggleWatch && (
              <button
                onClick={onToggleWatch}
                className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono border cursor-pointer ${
                  watchStatus?.active
                    ? 'border-rose-500/40 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20'
                    : 'border-[#D97757]/50 bg-[#D97757]/15 text-[#D97757] hover:bg-[#D97757]/25'
                }`}
              >
                {watchStatus?.active ? 'Stop' : 'Start'}
              </button>
            )}
          </div>
        </div>
        <div className="flex items-center gap-1 min-w-0">
          <span
            className="text-[9px] font-mono text-[#6E6A63] truncate flex-1"
            title={watchStatus?.folder || watchFolderPath || 'Pick a folder to auto-queue new images'}
          >
            {(watchStatus?.folder || watchFolderPath || 'Not configured').split(/[\\/]/).filter(Boolean).pop() || 'Not configured'}
          </span>
          {onPickWatchFolder && (
            <button
              onClick={onPickWatchFolder}
              className="text-[9px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer shrink-0"
            >
              folder…
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
