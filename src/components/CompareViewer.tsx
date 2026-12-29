import React, { useCallback, useEffect, useRef, useState } from 'react';
import { formatBytes } from '../lib/engine';
import type { ImageStat } from '../lib/engine';

interface CompareViewerProps {
  beforeSrc?: string;
  afterSrc?: string;
  beforeStat?: ImageStat;
  afterStat?: ImageStat;
  scale: number;
  status?: string;
  compact?: boolean;
  onCopyOutput?: () => void;
  onOpenOutput?: () => void;
}

const btnCls =
  'inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';

const activeBtnCls =
  'inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-[#D97757] bg-[#D97757]/15 border border-[#D97757]/60 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer';

export function CompareViewer({
  beforeSrc,
  afterSrc,
  beforeStat,
  afterStat,
  scale,
  status,
  compact,
  onCopyOutput,
  onOpenOutput,
}: CompareViewerProps) {
  const [split, setSplit] = useState(50);
  const [sideBySide, setSideBySide] = useState(false);
  const [zoomMode, setZoomMode] = useState<'fit' | 'actual' | 'custom'>('fit');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const [viewport, setViewport] = useState<{ w: number; h: number }>({ w: 800, h: 600 });

  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const panStart = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setViewport({ w: entry.contentRect.width, h: entry.contentRect.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Reset pan when switching images or returning to fit
  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setZoomMode('fit');
    setZoom(1);
    setNaturalSize(null);
  }, [beforeSrc, afterSrc]);

  const imgW = naturalSize?.w || afterStat?.width || beforeStat?.width || 800;
  const imgH = naturalSize?.h || afterStat?.height || beforeStat?.height || 600;

  const fitScale = Math.min(
    1,
    Math.max(0.05, (viewport.w - 40) / Math.max(1, imgW)),
    Math.max(0.05, (viewport.h - 40) / Math.max(1, imgH)),
  );

  const effectiveZoom = zoomMode === 'fit' ? fitScale : zoomMode === 'actual' ? 1 : zoom;

  const setFit = useCallback(() => {
    setZoomMode('fit');
    setPan({ x: 0, y: 0 });
  }, []);

  const setActual = useCallback(() => {
    setZoomMode('actual');
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const zoomBy = useCallback(
    (factor: number) => {
      setZoom((prev) => {
        const base = zoomMode === 'fit' ? fitScale : zoomMode === 'actual' ? 1 : prev;
        return Math.min(8, Math.max(0.1, Number((base * factor).toFixed(3))));
      });
      setZoomMode('custom');
    },
    [fitScale, zoomMode],
  );

  // Keyboard arrows for slider nudge (ignores when typing in inputs)
  useEffect(() => {
    if (!afterSrc || sideBySide) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setSplit((s) => Math.max(0, s - (e.shiftKey ? 10 : 2)));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setSplit((s) => Math.min(100, s + (e.shiftKey ? 10 : 2)));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [afterSrc, sideBySide]);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(Math.max(0, Math.min(100, pct)));
  }, []);

  useEffect(() => {
    if (!isDraggingSplit && !isPanning) return;
    const onMove = (e: PointerEvent) => {
      if (isDraggingSplit) {
        updateSplitFromClientX(e.clientX);
      } else if (isPanning && panStart.current) {
        setPan({
          x: panStart.current.px + (e.clientX - panStart.current.x),
          y: panStart.current.py + (e.clientY - panStart.current.y),
        });
      }
    };
    const onUp = () => {
      setIsDraggingSplit(false);
      setIsPanning(false);
      panStart.current = null;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [isDraggingSplit, isPanning, updateSplitFromClientX]);

  const canPan = zoomMode !== 'fit' || effectiveZoom > fitScale + 0.01;

  const onStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!afterSrc || sideBySide) return;
    // Middle mouse or Shift+drag always pans; otherwise when zoomed in, drag pans (handle drags split).
    if (e.button === 1 || (canPan && e.button === 0)) {
      e.preventDefault();
      setIsPanning(true);
      panStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
      return;
    }
    if (e.button === 0) {
      e.preventDefault();
      setIsDraggingSplit(true);
      updateSplitFromClientX(e.clientX);
    }
  };

  const onContainerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!canPan || e.target !== containerRef.current) return;
    e.preventDefault();
    setIsPanning(true);
    panStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  const onWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!beforeSrc) return;
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18);
    }
  };

  const onHandlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    e.preventDefault();
    setIsDraggingSplit(true);
  };

  const handleLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const img = e.currentTarget;
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
    }
  };

  const isCompleted = status === 'done' || status === 'skipped';
  const zoomLabel = zoomMode === 'fit' ? `Fit (${Math.round(effectiveZoom * 100)}%)` : `${Math.round(effectiveZoom * 100)}%`;

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0">
      <div
        className={`flex items-center gap-1.5 ${compact ? 'px-2.5 py-1' : 'px-3 py-1.5'} border-b border-[#2A2824] bg-[#181715] overflow-x-auto flex-nowrap`}
      >
        <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold mr-0.5 shrink-0">
          Preview
        </span>
        <button
          className={!sideBySide && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => setSideBySide(false)}
          title="Before/after slider (use ← → arrow keys)"
        >
          Slider
        </button>
        <button
          className={sideBySide && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => setSideBySide(true)}
          title="Show before and after side by side"
        >
          Side by side
        </button>

        <div className="w-px h-4 bg-[#2A2824] mx-0.5 shrink-0" />

        <button className={zoomMode === 'fit' ? activeBtnCls : btnCls} disabled={!beforeSrc} onClick={setFit}>
          Fit
        </button>
        <button className={zoomMode === 'actual' ? activeBtnCls : btnCls} disabled={!beforeSrc} onClick={setActual}>
          100%
        </button>
        <button className={btnCls} disabled={!beforeSrc} onClick={() => zoomBy(1 / 1.25)} title="Zoom out">
          −
        </button>
        <span className="text-[10px] font-mono text-[#A6A29A] min-w-[56px] text-center whitespace-nowrap shrink-0">{zoomLabel}</span>
        <button className={btnCls} disabled={!beforeSrc} onClick={() => zoomBy(1.25)} title="Zoom in">
          +
        </button>

        {beforeStat?.width && (
          <span className="text-[10px] font-mono text-[#A6A29A] ml-1 whitespace-nowrap hidden 2xl:inline shrink-0">
            {beforeStat.width}×{beforeStat.height}
          </span>
        )}
        {afterStat?.width && (
          <span className="text-[10px] font-mono text-[#6B9E78] ml-1 whitespace-nowrap shrink-0">
            {beforeStat?.width ? `${beforeStat.width}×${beforeStat.height} → ` : '→ '}
            {afterStat.width}×{afterStat.height} · {formatBytes(afterStat.bytes)}
          </span>
        )}

        <div className="flex-1 min-w-[8px]" />

        {isCompleted && onCopyOutput && (
          <button className={btnCls} onClick={onCopyOutput} title="Copy output path">
            Copy
          </button>
        )}
        {isCompleted && onOpenOutput && (
          <button className={btnCls} onClick={onOpenOutput} title="Show output in Explorer">
            Explorer
          </button>
        )}
      </div>

      <div
        ref={containerRef}
        onWheel={onWheel}
        onPointerDown={onContainerPointerDown}
        onDoubleClick={() => {
          if (!beforeSrc) return;
          if (zoomMode === 'fit') setActual();
          else setFit();
        }}
        className={`relative flex-1 overflow-hidden checker-bg flex items-center justify-center min-h-0 select-none ${
          isPanning ? 'cursor-grabbing' : canPan ? 'cursor-grab' : ''
        }`}
      >
        {!beforeSrc && (
          <div className="text-center px-6 space-y-2">
            <div className="text-sm font-medium text-[#ECEAE4]">Drop images or a folder to begin</div>
            <p className="text-xs text-[#6E6A63]">
              Supports PNG, JPG, WebP, BMP · Ctrl+O to browse · Ctrl+V to paste from clipboard
            </p>
          </div>
        )}

        {beforeSrc && (sideBySide || !afterSrc) && (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoomMode === 'fit' ? 1 : effectiveZoom})`,
              transformOrigin: 'center center',
            }}
            className="flex gap-3 items-start justify-center p-4"
            onPointerDown={(e) => {
              if (!canPan) return;
              e.preventDefault();
              setIsPanning(true);
              panStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
            }}
          >
            <figure className="relative">
              <img
                src={beforeSrc}
                onLoad={!afterSrc ? handleLoad : undefined}
                draggable={false}
                className={`${zoomMode === 'fit' ? 'max-h-[66vh] max-w-[42vw]' : ''} rounded border border-[#312F2B] block`}
                style={!afterSrc && zoomMode === 'fit' ? { maxWidth: '78vw', maxHeight: '68vh' } : undefined}
              />
              <figcaption className="text-[10px] font-mono text-[#A6A29A] mt-1">
                before {beforeStat?.width ? `· ${beforeStat.width}×${beforeStat.height}` : ''}
              </figcaption>
            </figure>
            {afterSrc && (
              <figure className="relative">
                <img
                  src={afterSrc}
                  onLoad={handleLoad}
                  draggable={false}
                  className={`${zoomMode === 'fit' ? 'max-h-[66vh] max-w-[42vw]' : ''} rounded border border-[#D97757]/50 block`}
                />
                <figcaption className="text-[10px] font-mono text-[#D97757] mt-1">
                  after x{scale} {afterStat?.width ? `· ${afterStat.width}×${afterStat.height}` : ''}
                </figcaption>
              </figure>
            )}
          </div>
        )}

        {beforeSrc && afterSrc && !sideBySide && (
          <div
            ref={stageRef}
            onPointerDown={onStagePointerDown}
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: imgW,
              height: imgH,
              transform: `translate(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px)) scale(${effectiveZoom})`,
              transformOrigin: 'center center',
            }}
            className={`rounded border border-[#312F2B] shadow-2xl shrink-0 ${
              isPanning ? 'cursor-grabbing' : canPan ? 'cursor-grab' : 'cursor-ew-resize'
            }`}
          >
            <img
              src={afterSrc}
              onLoad={handleLoad}
              draggable={false}
              className="w-full h-full block rounded pointer-events-none"
            />
            <img
              src={beforeSrc}
              draggable={false}
              className="absolute inset-0 w-full h-full block rounded pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            />

            {/* Vertical split line + draggable handle scaled inversely so it stays crisp */}
            <div
              className="absolute top-0 bottom-0 pointer-events-none"
              style={{
                left: `${split}%`,
                width: `${Math.max(1.5, 2 / effectiveZoom)}px`,
                background: '#D97757',
                transform: 'translateX(-50%)',
                boxShadow: '0 0 8px rgba(0,0,0,0.65)',
              }}
            />
            <button
              type="button"
              aria-label="Before and after split slider"
              onPointerDown={onHandlePointerDown}
              style={{
                left: `${split}%`,
                transform: `translate(-50%, -50%) scale(${1 / effectiveZoom})`,
              }}
              className="absolute top-1/2 w-8 h-8 rounded-full bg-[#141311]/95 border-2 border-[#D97757] text-[#ECEAE4] shadow-lg flex items-center justify-center cursor-ew-resize hover:bg-[#2C2A26] transition-colors"
            >
              <span className="text-[10px] font-mono leading-none tracking-tighter select-none">◀▶</span>
            </button>
          </div>
        )}

        {/* Corner hint overlays */}
        {beforeSrc && afterSrc && !sideBySide && (
          <>
            <span className="pointer-events-none absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4]">
              Before
            </span>
            <span className="pointer-events-none absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757]">
              After · {scale}x
            </span>
            <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/80 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
              ← → nudge split · Shift+← → fast · Double-click Fit/100%{canPan ? ' · Drag to pan' : ''}
            </span>
          </>
        )}
      </div>
    </div>
  );
}
