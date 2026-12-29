import React, { useCallback, useEffect, useRef, useState } from 'react';
import { formatBytes } from '../lib/engine';
import type { ImageStat } from '../lib/engine';

interface CompareViewerProps {
  beforeSrc?: string;
  afterSrc?: string;
  beforeStat?: ImageStat;
  afterStat?: ImageStat;
  scaleLabel: string;
  status?: string;
  compact?: boolean;
  onCopyOutput?: () => void;
  onOpenOutput?: () => void;
}

const btnCls =
  'inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';

const activeBtnCls =
  'inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-[#D97757] bg-[#D97757]/15 border border-[#D97757]/60 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer';

function detectImageTransparency(src: string): Promise<boolean> {
  if (!src || /^data:image\/jpe?g/i.test(src)) return Promise.resolve(false);
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      try {
        const maxSide = 256;
        const scale = Math.min(1, maxSide / Math.max(1, img.naturalWidth, img.naturalHeight));
        const w = Math.max(1, Math.round(img.naturalWidth * scale));
        const h = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          resolve(false);
          return;
        }
        ctx.drawImage(img, 0, 0, w, h);
        const data = ctx.getImageData(0, 0, w, h).data;
        for (let i = 3; i < data.length; i += 4) {
          if (data[i] < 255) {
            resolve(true);
            return;
          }
        }
        resolve(false);
      } catch {
        resolve(false);
      }
    };
    img.onerror = () => resolve(false);
    img.src = src;
  });
}

const LOUPE_SIZE = 216;
const LOUPE_RADIUS = LOUPE_SIZE / 2;
const LOUPE_ZOOMS = [2, 3, 4, 5, 6, 8] as const;

export function CompareViewer({
  beforeSrc,
  afterSrc,
  beforeStat,
  afterStat,
  scaleLabel,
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
  const [beforeNatural, setBeforeNatural] = useState<{ w: number; h: number } | null>(null);
  const [afterNatural, setAfterNatural] = useState<{ w: number; h: number } | null>(null);
  const [hasTransparency, setHasTransparency] = useState(false);
  const [viewport, setViewport] = useState<{ w: number; h: number }>({ w: 800, h: 600 });
  const [loupeEnabled, setLoupeEnabled] = useState(false);
  const [loupeZoom, setLoupeZoom] = useState<number>(5);
  const [loupePos, setLoupePos] = useState<{
    clientX: number;
    clientY: number;
    u: number;
    v: number;
    source: 'slider' | 'before' | 'after';
  } | null>(null);

  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const sbsBeforeRef = useRef<HTMLImageElement>(null);
  const sbsAfterRef = useRef<HTMLImageElement>(null);
  const panStart = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const lastPointerRef = useRef<{ clientX: number; clientY: number } | null>(null);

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

  // Reset zoom/pan cleanly when changing images
  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setZoomMode('fit');
    setZoom(1);
    setBeforeNatural(null);
    setAfterNatural(null);
  }, [beforeSrc, afterSrc]);

  // Only show checkerboard if either image actually contains transparent pixels
  useEffect(() => {
    let cancelled = false;
    const sources = [beforeSrc, afterSrc].filter((s): s is string => Boolean(s));
    if (!sources.length) {
      setHasTransparency(false);
      return;
    }
    void Promise.all(sources.map(detectImageTransparency)).then((results) => {
      if (!cancelled) setHasTransparency(results.some(Boolean));
    });
    return () => {
      cancelled = true;
    };
  }, [beforeSrc, afterSrc]);

  const refBeforeW = beforeNatural?.w || beforeStat?.width || 800;
  const refBeforeH = beforeNatural?.h || beforeStat?.height || 600;
  const refAfterW = afterNatural?.w || afterStat?.width || refBeforeW;
  const refAfterH = afterNatural?.h || afterStat?.height || refBeforeH;

  // Base reference height: after image when present, otherwise before image
  const baseH = afterSrc ? refAfterH : refBeforeH;
  const beforeAspect = refBeforeW / Math.max(1, refBeforeH);
  const afterAspect = refAfterW / Math.max(1, refAfterH);

  // In side-by-side mode, both images share the exact same base height so displayed heights match identically
  const baseBeforeW = afterSrc ? baseH * beforeAspect : refBeforeW;
  const baseAfterW = baseH * afterAspect;
  const sideGap = 16;
  const sideLabelReserve = 28;

  const fitScale =
    sideBySide && afterSrc
      ? Math.min(
          1,
          Math.max(0.05, (viewport.w - 48 - sideGap) / Math.max(1, baseBeforeW + baseAfterW)),
          Math.max(0.05, (viewport.h - 48 - sideLabelReserve) / Math.max(1, baseH)),
        )
      : Math.min(
          1,
          Math.max(0.05, (viewport.w - 48) / Math.max(1, afterSrc ? baseAfterW : baseBeforeW)),
          Math.max(0.05, (viewport.h - 48) / Math.max(1, baseH)),
        );

  const effectiveZoom = zoomMode === 'fit' ? fitScale : zoomMode === 'actual' ? 1 : zoom;

  const renderH = Math.max(1, Math.round(baseH * effectiveZoom));
  const renderBeforeW = Math.max(1, Math.round(baseBeforeW * effectiveZoom));
  const renderAfterW = Math.max(1, Math.round(baseAfterW * effectiveZoom));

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

  // Keyboard shortcuts: arrows nudge slider, L toggles loupe, Esc closes loupe
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
      if (e.key.toLowerCase() === 'l' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!beforeSrc) return;
        e.preventDefault();
        setLoupeEnabled((v) => !v);
        return;
      }
      if (e.key === 'Escape' && loupeEnabled) {
        e.preventDefault();
        e.stopPropagation();
        setLoupeEnabled(false);
        setLoupePos(null);
        return;
      }
      if (!afterSrc || sideBySide) return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setSplit((s) => Math.max(0, s - (e.shiftKey ? 10 : 2)));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setSplit((s) => Math.min(100, s + (e.shiftKey ? 10 : 2)));
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [afterSrc, beforeSrc, loupeEnabled, sideBySide]);

  const updateLoupe = useCallback(
    (clientX: number, clientY: number) => {
      lastPointerRef.current = { clientX, clientY };
      if (!loupeEnabled || !beforeSrc) {
        setLoupePos(null);
        return;
      }
      const containerRect = containerRef.current?.getBoundingClientRect();
      if (!containerRect) return;
      const relX = clientX - containerRect.left;
      const relY = clientY - containerRect.top;

      if (!sideBySide && afterSrc && stageRef.current) {
        const r = stageRef.current.getBoundingClientRect();
        if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
          setLoupePos({
            clientX: relX,
            clientY: relY,
            u: (clientX - r.left) / Math.max(1, r.width),
            v: (clientY - r.top) / Math.max(1, r.height),
            source: 'slider',
          });
          return;
        }
      }

      if (sideBySide && afterSrc) {
        const targets: Array<[HTMLImageElement | null, 'before' | 'after']> = [
          [sbsBeforeRef.current, 'before'],
          [sbsAfterRef.current, 'after'],
        ];
        for (const [el, source] of targets) {
          if (!el) continue;
          const r = el.getBoundingClientRect();
          if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
            setLoupePos({
              clientX: relX,
              clientY: relY,
              u: (clientX - r.left) / Math.max(1, r.width),
              v: (clientY - r.top) / Math.max(1, r.height),
              source,
            });
            return;
          }
        }
      }

      setLoupePos(null);
    },
    [afterSrc, beforeSrc, loupeEnabled, sideBySide],
  );

  // Immediately show loupe under stationary cursor when toggled via L
  useEffect(() => {
    if (loupeEnabled && lastPointerRef.current) {
      updateLoupe(lastPointerRef.current.clientX, lastPointerRef.current.clientY);
    } else if (!loupeEnabled) {
      setLoupePos(null);
    }
  }, [loupeEnabled, updateLoupe]);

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

  const beginPan = (e: React.PointerEvent) => {
    e.preventDefault();
    setIsPanning(true);
    panStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  const onStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!afterSrc || sideBySide) return;
    if (e.button === 1 || (canPan && e.button === 0)) {
      beginPan(e);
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
    beginPan(e);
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

  const isCompleted = status === 'done' || status === 'skipped';
  const zoomLabel = zoomMode === 'fit' ? `Fit (${Math.round(effectiveZoom * 100)}%)` : `${Math.round(effectiveZoom * 100)}%`;
  const beforeDim = beforeStat?.width ? `${beforeStat.width}×${beforeStat.height}` : beforeNatural ? `${beforeNatural.w}×${beforeNatural.h}` : '';
  const afterDim = afterStat?.width ? `${afterStat.width}×${afterStat.height}` : afterNatural ? `${afterNatural.w}×${afterNatural.h}` : '';

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0">
      <div
        className={`flex items-center gap-1 ${compact ? 'px-2 py-1' : 'px-2.5 py-1.5'} border-b border-[#2A2824] bg-[#181715] overflow-x-auto flex-nowrap`}
      >
        <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold mr-0.5 shrink-0 hidden 2xl:inline">
          Preview
        </span>
        <button
          className={!sideBySide && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setSideBySide(false);
            setPan({ x: 0, y: 0 });
            setZoomMode('fit');
          }}
          title="Before/after slider (use ← → arrow keys)"
        >
          Slider
        </button>
        <button
          className={sideBySide && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setSideBySide(true);
            setPan({ x: 0, y: 0 });
            setZoomMode('fit');
          }}
          title="Show before and after side by side at identical height"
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
        <span className="text-[10px] font-mono text-[#A6A29A] min-w-[52px] text-center whitespace-nowrap shrink-0">
          {zoomLabel}
        </span>
        <button className={btnCls} disabled={!beforeSrc} onClick={() => zoomBy(1.25)} title="Zoom in">
          +
        </button>

        <div className="w-px h-4 bg-[#2A2824] mx-0.5 shrink-0" />

        <button
          className={loupeEnabled ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setLoupeEnabled((v) => !v);
            setLoupePos(null);
          }}
          title="Toggle circular loupe magnifier (L to toggle, Esc to close)"
        >
          Loupe
        </button>
        {loupeEnabled && (
          <select
            aria-label="Loupe magnification"
            value={loupeZoom}
            onChange={(e) => setLoupeZoom(Number(e.target.value))}
            className="px-1 py-1 text-[10px] font-mono text-[#ECEAE4] bg-[#141311] border border-[#312F2B] rounded-md cursor-pointer shrink-0"
          >
            {LOUPE_ZOOMS.map((z) => (
              <option key={z} value={z}>
                {z}x
              </option>
            ))}
          </select>
        )}

        {afterDim && (
          <span className="text-[10px] font-mono text-[#6B9E78] ml-1 whitespace-nowrap shrink-0 hidden xl:inline">
            {beforeDim ? `${beforeDim}→` : ''}
            {afterDim} · {formatBytes(afterStat?.bytes)}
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
        onPointerMove={(e) => updateLoupe(e.clientX, e.clientY)}
        onPointerLeave={() => setLoupePos(null)}
        onDoubleClick={() => {
          if (!beforeSrc) return;
          if (zoomMode === 'fit') setActual();
          else setFit();
        }}
        className={`relative flex-1 overflow-hidden flex items-center justify-center min-h-0 select-none ${
          hasTransparency ? 'checker-bg' : 'bg-[#141311]'
        } ${isPanning ? 'cursor-grabbing' : loupeEnabled && loupePos ? 'cursor-crosshair' : canPan ? 'cursor-grab' : ''}`}
      >
        {!beforeSrc && (
          <div className="text-center px-6 space-y-2">
            <div className="text-sm font-medium text-[#ECEAE4]">Drop images or a folder to begin</div>
            <p className="text-xs text-[#6E6A63]">
              Supports PNG, JPG, WebP, BMP · Ctrl+O to browse · Ctrl+V to paste from clipboard
            </p>
          </div>
        )}

        {/* Single before image (not yet upscaled) */}
        {beforeSrc && !afterSrc && (
          <div
            onPointerDown={(e) => {
              if (canPan || e.button === 1) beginPan(e);
            }}
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: 'max-content',
              transform: `translate(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px))`,
            }}
            className="flex flex-col items-center gap-1.5 shrink-0"
          >
            <img
              src={beforeSrc}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0) setBeforeNatural({ w: img.naturalWidth, h: img.naturalHeight });
              }}
              draggable={false}
              style={{ width: renderBeforeW, height: renderH }}
              className="block rounded border border-[#312F2B] shadow-2xl pointer-events-none"
            />
            {beforeDim && (
              <span className="text-[10px] font-mono text-[#A6A29A]">Input · {beforeDim}</span>
            )}
          </div>
        )}

        {/* Side-by-side mode: identical displayed height, centered, synced zoom/pan */}
        {beforeSrc && afterSrc && sideBySide && (
          <div
            onPointerDown={(e) => {
              if (canPan || e.button === 1) beginPan(e);
            }}
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: 'max-content',
              gap: sideGap,
              transform: `translate(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px))`,
            }}
            className={`flex items-start flex-nowrap shrink-0 ${
              isPanning ? 'cursor-grabbing' : canPan ? 'cursor-grab' : ''
            }`}
          >
            <figure className="flex flex-col items-center shrink-0 gap-1.5 m-0">
              <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4]">
                <span>Before</span>
                {beforeDim && <span className="text-[#A6A29A]">{beforeDim}</span>}
              </div>
              <img
                ref={sbsBeforeRef}
                src={beforeSrc}
                onLoad={(e) => {
                  const img = e.currentTarget;
                  if (img.naturalWidth > 0) setBeforeNatural({ w: img.naturalWidth, h: img.naturalHeight });
                }}
                draggable={false}
                style={{ width: renderBeforeW, height: renderH }}
                className="block rounded border border-[#312F2B] shadow-2xl pointer-events-none"
              />
            </figure>

            <figure className="flex flex-col items-center shrink-0 gap-1.5 m-0">
              <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757]">
                <span>After · {scaleLabel}</span>
                {afterDim && <span className="text-[#A6A29A]">{afterDim}</span>}
              </div>
              <img
                ref={sbsAfterRef}
                src={afterSrc}
                onLoad={(e) => {
                  const img = e.currentTarget;
                  if (img.naturalWidth > 0) setAfterNatural({ w: img.naturalWidth, h: img.naturalHeight });
                }}
                draggable={false}
                style={{ width: renderAfterW, height: renderH }}
                className="block rounded border border-[#D97757]/50 shadow-2xl pointer-events-none"
              />
            </figure>
          </div>
        )}

        {/* Slider mode: direct pixel sizing, centered, crisp handle */}
        {beforeSrc && afterSrc && !sideBySide && (
          <div
            ref={stageRef}
            onPointerDown={onStagePointerDown}
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: renderAfterW,
              height: renderH,
              transform: `translate(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px))`,
            }}
            className={`rounded border border-[#312F2B] shadow-2xl shrink-0 ${
              isPanning ? 'cursor-grabbing' : canPan ? 'cursor-grab' : 'cursor-ew-resize'
            }`}
          >
            <img
              src={afterSrc}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0) setAfterNatural({ w: img.naturalWidth, h: img.naturalHeight });
              }}
              draggable={false}
              className="w-full h-full block rounded pointer-events-none"
            />
            <img
              src={beforeSrc}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0) setBeforeNatural({ w: img.naturalWidth, h: img.naturalHeight });
              }}
              draggable={false}
              className="absolute inset-0 w-full h-full block rounded pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            />

            <div
              className="absolute top-0 bottom-0 w-0.5 bg-[#D97757] pointer-events-none"
              style={{
                left: `${split}%`,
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
                transform: 'translate(-50%, -50%)',
              }}
              className="absolute top-1/2 w-8 h-8 rounded-full bg-[#141311]/95 border-2 border-[#D97757] text-[#ECEAE4] shadow-lg flex items-center justify-center cursor-ew-resize hover:bg-[#2C2A26] transition-colors"
            >
              <span className="text-[10px] font-mono leading-none tracking-tighter select-none">◀▶</span>
            </button>
          </div>
        )}

        {/* Circular Loupe Magnifier (2x-8x, matching before/after split in Slider & Side-by-side) */}
        {loupeEnabled && loupePos && beforeSrc && afterSrc && (() => {
          const lensImgW = renderAfterW * loupeZoom;
          const lensImgH = renderH * loupeZoom;
          const imgLeft = LOUPE_RADIUS - loupePos.u * lensImgW;
          const imgTop = LOUPE_RADIUS - loupePos.v * lensImgH;
          // In Slider mode align split to the exact main slider position; in Side-by-side center split inside the loupe matching slider ratio
          const splitX =
            loupePos.source === 'slider'
              ? LOUPE_RADIUS + (split / 100 - loupePos.u) * lensImgW
              : (split / 100) * LOUPE_SIZE;
          const localSplitPct = Math.max(0, Math.min(100, (splitX / LOUPE_SIZE) * 100));
          const showSplitLine = localSplitPct > 0 && localSplitPct < 100;

          return (
            <div
              data-testid="loupe-lens"
              className="pointer-events-none absolute z-30 rounded-full overflow-hidden border-2 border-[#D97757] bg-[#141311]"
              style={{
                width: LOUPE_SIZE,
                height: LOUPE_SIZE,
                left: loupePos.clientX - LOUPE_RADIUS,
                top: loupePos.clientY - LOUPE_RADIUS,
                boxShadow: '0 14px 36px rgba(0,0,0,0.75), 0 0 0 1px rgba(20,19,17,0.9)',
              }}
            >
              {/* After layer (base) */}
              <img
                src={afterSrc}
                draggable={false}
                style={{
                  position: 'absolute',
                  width: lensImgW,
                  height: lensImgH,
                  maxWidth: 'none',
                  left: imgLeft,
                  top: imgTop,
                }}
              />
              {/* Before layer (clipped to slider split position) */}
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  clipPath: `inset(0 ${100 - localSplitPct}% 0 0)`,
                }}
              >
                <img
                  src={beforeSrc}
                  draggable={false}
                  style={{
                    position: 'absolute',
                    width: lensImgW,
                    height: lensImgH,
                    maxWidth: 'none',
                    left: imgLeft,
                    top: imgTop,
                  }}
                />
              </div>
              {showSplitLine && (
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-[#D97757]"
                  style={{
                    left: `${localSplitPct}%`,
                    transform: 'translateX(-50%)',
                    boxShadow: '0 0 6px rgba(0,0,0,0.8)',
                  }}
                />
              )}
              <div className="absolute left-1/2 top-1/2 w-1.5 h-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/80 bg-[#D97757]/60" />
              <div className="absolute bottom-2 left-1/2 -translate-x-1/2 px-1.5 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[9px] font-mono text-[#ECEAE4] whitespace-nowrap">
                {loupeZoom}x · {Math.round(split)}%
              </div>
            </div>
          );
        })()}

        {/* Corner hint overlays */}
        {beforeSrc && afterSrc && !sideBySide && (
          <>
            <span className="pointer-events-none absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4]">
              Before
            </span>
            <span className="pointer-events-none absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757]">
              After · {scaleLabel}
            </span>
            <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
              L loupe · ← → split · Shift+← → fast · Double-click Fit/100%{canPan ? ' · Drag to pan' : ''}
            </span>
          </>
        )}
        {beforeSrc && afterSrc && sideBySide && (
          <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
            L loupe · Synced zoom & pan · Ctrl+Scroll zoom · Double-click Fit/100%{canPan ? ' · Drag to pan' : ''}
          </span>
        )}
      </div>
    </div>
  );
}
