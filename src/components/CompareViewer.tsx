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

const LOUPE_SIZE = 216;
const LOUPE_RADIUS = LOUPE_SIZE / 2;
const LOUPE_ZOOMS = [2, 3, 4, 5, 6, 8] as const;

type DecodedSource = ImageBitmap | HTMLImageElement;

async function preloadAndDetectAlpha(src: string): Promise<{ source: DecodedSource; width: number; height: number; hasAlpha: boolean } | null> {
  if (!src) return null;
  try {
    const img = new Image();
    img.decoding = 'sync';
    if (/^https?:/i.test(src)) {
      img.crossOrigin = 'anonymous';
    }
    img.src = src;
    if (typeof img.decode === 'function') {
      try {
        await img.decode();
      } catch {
        if (!img.complete) {
          await new Promise<void>((resolve, reject) => {
            img.onload = () => resolve();
            img.onerror = () => reject(new Error('load failed'));
          });
        }
      }
    } else if (!img.complete) {
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('load failed'));
      });
    }
    const width = img.naturalWidth;
    const height = img.naturalHeight;
    if (width <= 0 || height <= 0) return null;
    let source: DecodedSource = img;
    if (typeof createImageBitmap === 'function') {
      try {
        source = await createImageBitmap(img);
      } catch {
        source = img;
      }
    }

    let hasAlpha = false;
    if (!/^data:image\/jpe?g/i.test(src) && !/\.jpe?g(?:[&?]|$)/i.test(decodeURIComponent(src))) {
      try {
        const maxSide = 256;
        const s = Math.min(1, maxSide / Math.max(1, width, height));
        const cw = Math.max(1, Math.round(width * s));
        const ch = Math.max(1, Math.round(height * s));
        const c = document.createElement('canvas');
        c.width = cw;
        c.height = ch;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        if (ctx) {
          ctx.drawImage(source, 0, 0, cw, ch);
          const data = ctx.getImageData(0, 0, cw, ch).data;
          for (let i = 3; i < data.length; i += 4) {
            if (data[i] < 255) {
              hasAlpha = true;
              break;
            }
          }
        }
      } catch {
        hasAlpha = false;
      }
    }

    return { source, width, height, hasAlpha };
  } catch {
    return null;
  }
}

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

  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const singleBeforeRef = useRef<HTMLImageElement>(null);
  const sbsBeforeRef = useRef<HTMLImageElement>(null);
  const sbsAfterRef = useRef<HTMLImageElement>(null);
  const sliderBeforeRef = useRef<HTMLImageElement>(null);
  const sliderAfterRef = useRef<HTMLImageElement>(null);
  const loupeElRef = useRef<HTMLDivElement>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement>(null);
  const loupeBadgeRef = useRef<HTMLDivElement>(null);
  const loupeBeforeLblRef = useRef<HTMLSpanElement>(null);
  const loupeAfterLblRef = useRef<HTMLSpanElement>(null);

  const beforeDecodedRef = useRef<{ source: DecodedSource; width: number; height: number } | null>(null);
  const afterDecodedRef = useRef<{ source: DecodedSource; width: number; height: number } | null>(null);
  const beforeAlphaRef = useRef(false);
  const afterAlphaRef = useRef(false);
  const panStartRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const lastPointerRef = useRef<{ clientX: number; clientY: number } | null>(null);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const zoomModeRef = useRef(zoomMode);
  zoomModeRef.current = zoomMode;
  const panRef = useRef(pan);
  panRef.current = pan;

  // Measure preview viewport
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

  // Eagerly preload & decode before/after into GPU-backed ImageBitmaps so loupe opens in <5ms
  useEffect(() => {
    let cancelled = false;
    const prev = beforeDecodedRef.current?.source;
    beforeDecodedRef.current = null;
    beforeAlphaRef.current = false;
    if (!beforeSrc) {
      if (prev && typeof ImageBitmap !== 'undefined' && prev instanceof ImageBitmap) prev.close();
      setHasTransparency(afterAlphaRef.current);
      return;
    }
    void preloadAndDetectAlpha(beforeSrc).then((res) => {
      if (cancelled) {
        if (res?.source && typeof ImageBitmap !== 'undefined' && res.source instanceof ImageBitmap) res.source.close();
        return;
      }
      if (prev && typeof ImageBitmap !== 'undefined' && prev instanceof ImageBitmap) prev.close();
      if (res) {
        beforeDecodedRef.current = { source: res.source, width: res.width, height: res.height };
        beforeAlphaRef.current = res.hasAlpha;
        setBeforeNatural({ w: res.width, h: res.height });
        setHasTransparency(beforeAlphaRef.current || afterAlphaRef.current);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [beforeSrc]);

  useEffect(() => {
    let cancelled = false;
    const prev = afterDecodedRef.current?.source;
    afterDecodedRef.current = null;
    afterAlphaRef.current = false;
    if (!afterSrc) {
      if (prev && typeof ImageBitmap !== 'undefined' && prev instanceof ImageBitmap) prev.close();
      setHasTransparency(beforeAlphaRef.current);
      return;
    }
    void preloadAndDetectAlpha(afterSrc).then((res) => {
      if (cancelled) {
        if (res?.source && typeof ImageBitmap !== 'undefined' && res.source instanceof ImageBitmap) res.source.close();
        return;
      }
      if (prev && typeof ImageBitmap !== 'undefined' && prev instanceof ImageBitmap) prev.close();
      if (res) {
        afterDecodedRef.current = { source: res.source, width: res.width, height: res.height };
        afterAlphaRef.current = res.hasAlpha;
        setAfterNatural({ w: res.width, h: res.height });
        setHasTransparency(beforeAlphaRef.current || afterAlphaRef.current);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [afterSrc]);

  const refBeforeW = beforeNatural?.w || beforeStat?.width || 800;
  const refBeforeH = beforeNatural?.h || beforeStat?.height || 600;
  const refAfterW = afterNatural?.w || afterStat?.width || refBeforeW;
  const refAfterH = afterNatural?.h || afterStat?.height || refBeforeH;

  const baseH = afterSrc ? refAfterH : refBeforeH;
  const beforeAspect = refBeforeW / Math.max(1, refBeforeH);
  const afterAspect = refAfterW / Math.max(1, refAfterH);
  const baseBeforeW = afterSrc ? baseH * beforeAspect : refBeforeW;
  const baseAfterW = baseH * afterAspect;

  const fitScale =
    sideBySide && afterSrc
      ? Math.min(
          1,
          Math.max(0.05, (viewport.w - 64) / Math.max(1, baseBeforeW + baseAfterW)),
          Math.max(0.05, (viewport.h - 76) / Math.max(1, baseH)),
        )
      : Math.min(
          1,
          Math.max(0.05, (viewport.w - 48) / Math.max(1, afterSrc ? baseAfterW : baseBeforeW)),
          Math.max(0.05, (viewport.h - 48) / Math.max(1, baseH)),
        );

  const effectiveZoom = zoomMode === 'fit' ? fitScale : zoomMode === 'actual' ? 1 : zoom;
  const screenGap = 16 / Math.max(0.08, effectiveZoom);
  const fitScaleRef = useRef(fitScale);
  fitScaleRef.current = fitScale;

  // Instant canvas-based loupe rendering (imperative, zero React re-render per pointermove!)
  const hideLoupe = useCallback(() => {
    const el = loupeElRef.current;
    if (el) {
      el.style.opacity = '0';
      el.style.visibility = 'hidden';
      el.setAttribute('data-loupe-visible', 'false');
    }
  }, []);

  const drawLoupeAt = useCallback(
    (clientX: number, clientY: number) => {
      lastPointerRef.current = { clientX, clientY };
      const el = loupeElRef.current;
      const canvas = loupeCanvasRef.current;
      if (!el || !canvas || !loupeEnabled || !beforeSrc) {
        hideLoupe();
        return;
      }

      const containerRect = containerRef.current?.getBoundingClientRect();
      if (!containerRect) {
        hideLoupe();
        return;
      }

      let hit: { u: number; v: number; source: 'slider' | 'before' | 'after' | 'before-only' } | null = null;
      if (!afterSrc && singleBeforeRef.current) {
        const r = singleBeforeRef.current.getBoundingClientRect();
        if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
          hit = {
            u: (clientX - r.left) / Math.max(1, r.width),
            v: (clientY - r.top) / Math.max(1, r.height),
            source: 'before-only',
          };
        }
      } else if (!sideBySide && stageRef.current) {
        const r = stageRef.current.getBoundingClientRect();
        if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
          hit = {
            u: (clientX - r.left) / Math.max(1, r.width),
            v: (clientY - r.top) / Math.max(1, r.height),
            source: 'slider',
          };
        }
      } else if (sideBySide) {
        const targets: Array<[HTMLImageElement | null, 'before' | 'after']> = [
          [sbsBeforeRef.current, 'before'],
          [sbsAfterRef.current, 'after'],
        ];
        for (const [imgEl, source] of targets) {
          if (!imgEl) continue;
          const r = imgEl.getBoundingClientRect();
          if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
            hit = {
              u: (clientX - r.left) / Math.max(1, r.width),
              v: (clientY - r.top) / Math.max(1, r.height),
              source,
            };
            break;
          }
        }
      }

      if (!hit) {
        hideLoupe();
        return;
      }

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const pxSize = Math.round(LOUPE_SIZE * dpr);
      if (canvas.width !== pxSize || canvas.height !== pxSize) {
        canvas.width = pxSize;
        canvas.height = pxSize;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const fallbackFromImg = (el: HTMLImageElement | null) =>
        el && el.complete && el.naturalWidth > 0
          ? { source: el as DecodedSource, width: el.naturalWidth, height: el.naturalHeight }
          : null;
      const beforeDec =
        beforeDecodedRef.current ||
        fallbackFromImg(singleBeforeRef.current) ||
        fallbackFromImg(sliderBeforeRef.current) ||
        fallbackFromImg(sbsBeforeRef.current);
      const afterDec = afterSrc
        ? afterDecodedRef.current || fallbackFromImg(sliderAfterRef.current) || fallbackFromImg(sbsAfterRef.current)
        : null;
      if (!beforeDec && !afterDec) {
        hideLoupe();
        return;
      }

      // Compute visible patch in normalized image space based on current zoom * loupeZoom
      const activeBaseW = afterSrc ? baseAfterW : baseBeforeW;
      const screenActiveW = activeBaseW * effectiveZoom;
      const screenActiveH = baseH * effectiveZoom;
      const normHalfW = LOUPE_RADIUS / Math.max(1, screenActiveW * loupeZoom);
      const normHalfH = LOUPE_RADIUS / Math.max(1, screenActiveH * loupeZoom);

      const drawLayer = (dec: { source: DecodedSource; width: number; height: number } | null) => {
        if (!dec) return;
        const sx = (hit!.u - normHalfW) * dec.width;
        const sy = (hit!.v - normHalfH) * dec.height;
        const sw = normHalfW * 2 * dec.width;
        const sh = normHalfH * 2 * dec.height;
        // Disable smoothing when magnifying >= 2x native pixels so individual pixels stay crisp
        const magRatio = pxSize / Math.max(1, sw);
        ctx.imageSmoothingEnabled = magRatio < 2;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(dec.source, sx, sy, sw, sh, 0, 0, pxSize, pxSize);
      };

      ctx.clearRect(0, 0, pxSize, pxSize);
      ctx.fillStyle = '#141311';
      ctx.fillRect(0, 0, pxSize, pxSize);

      const beforeOnly = hit.source === 'before-only' || !afterDec;
      let clampedSplitPx = pxSize;
      if (beforeOnly) {
        drawLayer(beforeDec);
      } else {
        // Draw After across entire circle
        drawLayer(afterDec);

        // Clip Before side matching exact slider position
        const splitPx =
          hit.source === 'slider'
            ? (LOUPE_RADIUS + (split / 100 - hit.u) * screenActiveW * loupeZoom) * dpr
            : (split / 100) * pxSize;
        clampedSplitPx = Math.max(0, Math.min(pxSize, splitPx));

        if (clampedSplitPx > 0 && beforeDec) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, clampedSplitPx, pxSize);
          ctx.clip();
          drawLayer(beforeDec);
          ctx.restore();
        }

        // Draw crisp vertical terracotta split line only (NO crosshair!)
        if (clampedSplitPx > 0 && clampedSplitPx < pxSize) {
          ctx.fillStyle = '#D97757';
          const lineW = Math.max(2, Math.round(2 * dpr));
          ctx.fillRect(Math.round(clampedSplitPx - lineW / 2), 0, lineW, pxSize);
        }
      }

      const relX = clientX - containerRect.left - LOUPE_RADIUS;
      const relY = clientY - containerRect.top - LOUPE_RADIUS;
      el.style.transform = `translate3d(${Math.round(relX)}px, ${Math.round(relY)}px, 0)`;
      el.style.opacity = '1';
      el.style.visibility = 'visible';
      el.setAttribute('data-loupe-visible', 'true');
      const badge = loupeBadgeRef.current;
      if (badge) {
        badge.textContent = beforeOnly ? `${loupeZoom}x · Input` : `${loupeZoom}x · ${Math.round(split)}%`;
      }
      const splitRatio = clampedSplitPx / pxSize;
      if (loupeBeforeLblRef.current) {
        loupeBeforeLblRef.current.style.opacity = beforeOnly || splitRatio > 0.12 ? '1' : '0';
      }
      if (loupeAfterLblRef.current) {
        loupeAfterLblRef.current.style.opacity = !beforeOnly && splitRatio < 0.88 ? '1' : '0';
      }
    },
    [afterSrc, baseAfterW, baseBeforeW, baseH, beforeSrc, effectiveZoom, hideLoupe, loupeEnabled, loupeZoom, sideBySide, split],
  );

  // Redraw loupe immediately when toggled via Z, zoom/split changes, or images finish decoding
  useEffect(() => {
    if (!loupeEnabled) {
      hideLoupe();
      return;
    }
    const pt = lastPointerRef.current;
    if (pt) {
      drawLoupeAt(pt.clientX, pt.clientY);
    } else if (containerRef.current) {
      const r = containerRef.current.getBoundingClientRect();
      drawLoupeAt(r.left + r.width / 2, r.top + r.height / 2);
    }
  }, [drawLoupeAt, hideLoupe, loupeEnabled, loupeZoom, split, effectiveZoom, sideBySide, beforeNatural, afterNatural]);

  const setFit = useCallback(() => {
    setZoomMode('fit');
    setPan({ x: 0, y: 0 });
  }, []);

  const setActual = useCallback(() => {
    setZoomMode('actual');
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const zoomBy = useCallback((factor: number, clientX?: number, clientY?: number) => {
    const z0 = zoomModeRef.current === 'fit' ? fitScaleRef.current : zoomModeRef.current === 'actual' ? 1 : zoomRef.current;
    const z1 = Math.min(8, Math.max(0.1, Number((z0 * factor).toFixed(3))));
    if (z1 === z0) return;

    if (clientX != null && clientY != null && containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      const cx = clientX - (rect.left + rect.width / 2);
      const cy = clientY - (rect.top + rect.height / 2);
      const curPan = panRef.current;
      const nextPan = {
        x: cx - ((cx - curPan.x) * z1) / z0,
        y: cy - ((cy - curPan.y) * z1) / z0,
      };
      panRef.current = nextPan;
      setPan(nextPan);
    }

    zoomRef.current = z1;
    zoomModeRef.current = 'custom';
    setZoom(z1);
    setZoomMode('custom');
  }, []);

  // Double-click zooms in centered on exact cursor position; double-click again returns to Fit
  const handleDoubleClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!beforeSrc || !containerRef.current) return;
      if (zoomMode !== 'fit') {
        setFit();
        return;
      }
      const rect = containerRef.current.getBoundingClientRect();
      const cx = e.clientX - (rect.left + rect.width / 2);
      const cy = e.clientY - (rect.top + rect.height / 2);
      const z0 = effectiveZoom;
      const z1 = fitScale < 0.95 ? 1 : Math.min(4, Math.max(2, Number((fitScale * 2).toFixed(2))));
      const nextPanX = cx - ((cx - pan.x) * z1) / z0;
      const nextPanY = cy - ((cy - pan.y) * z1) / z0;
      setPan({ x: nextPanX, y: nextPanY });
      setZoom(z1);
      setZoomMode(z1 === 1 ? 'actual' : 'custom');
    },
    [beforeSrc, effectiveZoom, fitScale, pan.x, pan.y, setFit, zoomMode],
  );

  // Keyboard shortcuts: Z toggles loupe, Esc closes loupe, Arrows nudge split
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
      if (e.key.toLowerCase() === 'z' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!beforeSrc) return;
        e.preventDefault();
        setLoupeEnabled((v) => !v);
        return;
      }
      if (e.key === 'Escape' && loupeEnabled) {
        e.preventDefault();
        e.stopPropagation();
        setLoupeEnabled(false);
        hideLoupe();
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
  }, [afterSrc, beforeSrc, hideLoupe, loupeEnabled, sideBySide]);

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
      } else if (isPanning && panStartRef.current) {
        setPan({
          x: panStartRef.current.px + (e.clientX - panStartRef.current.x),
          y: panStartRef.current.py + (e.clientY - panStartRef.current.y),
        });
      }
      if (loupeEnabled) drawLoupeAt(e.clientX, e.clientY);
    };
    const onUp = () => {
      setIsDraggingSplit(false);
      setIsPanning(false);
      panStartRef.current = null;
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [drawLoupeAt, isDraggingSplit, isPanning, loupeEnabled, updateSplitFromClientX]);

  const beginPan = (e: React.PointerEvent) => {
    if (!beforeSrc) return;
    if (e.button !== 0 && e.button !== 1) return;
    e.preventDefault();
    setIsPanning(true);
    panStartRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  // Slider moves ONLY by dragging the center handle — dragging anywhere else pans the image!
  const onHandlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    e.preventDefault();
    setIsDraggingSplit(true);
  };

  // Non-passive wheel listener so Ctrl/Cmd+scroll reliably prevents page zoom and zooms at cursor
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const handleWheel = (e: WheelEvent) => {
      if (!beforeSrc) return;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18, e.clientX, e.clientY);
      }
    };
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [beforeSrc, zoomBy]);

  const isCompleted = status === 'done' || status === 'skipped';
  const zoomLabel = zoomMode === 'fit' ? `Fit (${Math.round(effectiveZoom * 100)}%)` : `${Math.round(effectiveZoom * 100)}%`;
  const beforeDim = beforeStat?.width ? `${beforeStat.width}×${beforeStat.height}` : beforeNatural ? `${beforeNatural.w}×${beforeNatural.h}` : '';
  const afterDim = afterStat?.width ? `${afterStat.width}×${afterStat.height}` : afterNatural ? `${afterNatural.w}×${afterNatural.h}` : '';
  const invScale = 1 / Math.max(0.05, effectiveZoom);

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
          title="Before/after slider (drag center handle)"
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
          disabled={!beforeSrc}
          onClick={() => setLoupeEnabled((v) => !v)}
          title="Toggle circular loupe magnifier (Z to toggle, Esc to close)"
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
        onPointerDown={beginPan}
        onPointerMove={(e) => drawLoupeAt(e.clientX, e.clientY)}
        onPointerLeave={hideLoupe}
        onDoubleClick={handleDoubleClick}
        className={`relative flex-1 overflow-hidden flex items-center justify-center min-h-0 select-none ${
          hasTransparency ? 'checker-bg' : 'bg-[#141311]'
        } ${isPanning ? 'cursor-grabbing' : loupeEnabled ? 'cursor-none' : beforeSrc ? 'cursor-grab' : ''}`}
      >
        {!beforeSrc && (
          <div className="text-center px-6 space-y-2 pointer-events-none">
            <div className="text-sm font-medium text-[#ECEAE4]">Drop images or a folder to begin</div>
            <p className="text-xs text-[#6E6A63]">
              Supports PNG, JPG, WebP, BMP · Ctrl+O to browse · Ctrl+V to paste from clipboard
            </p>
          </div>
        )}

        {/* Single before image (GPU-composited transform for instant zoom/pan) */}
        {beforeSrc && !afterSrc && (
          <div
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: 'max-content',
              transform: `translate3d(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px), 0) scale(${effectiveZoom})`,
              transformOrigin: 'center center',
              willChange: 'transform',
            }}
            className="flex flex-col items-center shrink-0 pointer-events-none"
          >
            <img
              ref={singleBeforeRef}
              src={beforeSrc}
              draggable={false}
              style={{ width: baseBeforeW, height: baseH }}
              className="block rounded border border-[#312F2B] shadow-2xl"
            />
            {beforeDim && (
              <span
                style={{ transform: `scale(${invScale})`, transformOrigin: 'top center' }}
                className="mt-2 text-[10px] font-mono text-[#A6A29A] whitespace-nowrap"
              >
                Input · {beforeDim}
              </span>
            )}
          </div>
        )}

        {/* Side-by-side mode: identical displayed height, centered, synced GPU zoom/pan */}
        {beforeSrc && afterSrc && sideBySide && (
          <div
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: 'max-content',
              gap: screenGap,
              transform: `translate3d(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px), 0) scale(${effectiveZoom})`,
              transformOrigin: 'center center',
              willChange: 'transform',
            }}
            className="flex items-start flex-nowrap shrink-0 pointer-events-none"
          >
            <figure className="relative flex flex-col items-center shrink-0 m-0">
              <div
                style={{
                  transform: `translateY(-${Math.round(8 * invScale)}px) scale(${invScale})`,
                  transformOrigin: 'bottom center',
                }}
                className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4] whitespace-nowrap"
              >
                <span>Before</span>
                {beforeDim && <span className="text-[#A6A29A]">{beforeDim}</span>}
              </div>
              <img
                ref={sbsBeforeRef}
                src={beforeSrc}
                draggable={false}
                style={{ width: baseBeforeW, height: baseH }}
                className="block rounded border border-[#312F2B] shadow-2xl"
              />
            </figure>

            <figure className="relative flex flex-col items-center shrink-0 m-0">
              <div
                style={{
                  transform: `translateY(-${Math.round(8 * invScale)}px) scale(${invScale})`,
                  transformOrigin: 'bottom center',
                }}
                className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757] whitespace-nowrap"
              >
                <span>After · {scaleLabel}</span>
                {afterDim && <span className="text-[#A6A29A]">{afterDim}</span>}
              </div>
              <img
                ref={sbsAfterRef}
                src={afterSrc}
                draggable={false}
                style={{ width: baseAfterW, height: baseH }}
                className="block rounded border border-[#D97757]/50 shadow-2xl"
              />
            </figure>
          </div>
        )}

        {/* Slider mode: GPU transform, NO arrows on knob, moves ONLY via center handle */}
        {beforeSrc && afterSrc && !sideBySide && (
          <div
            ref={stageRef}
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              width: baseAfterW,
              height: baseH,
              transform: `translate3d(calc(-50% + ${pan.x}px), calc(-50% + ${pan.y}px), 0) scale(${effectiveZoom})`,
              transformOrigin: 'center center',
              willChange: 'transform',
            }}
            className="rounded border border-[#312F2B] shadow-2xl shrink-0"
          >
            <img
              ref={sliderAfterRef}
              src={afterSrc}
              draggable={false}
              className="w-full h-full block rounded pointer-events-none"
            />
            <img
              ref={sliderBeforeRef}
              src={beforeSrc}
              draggable={false}
              className="absolute inset-0 w-full h-full block rounded pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            />

            <div
              className="absolute top-0 bottom-0 bg-[#D97757] pointer-events-none"
              style={{
                left: `${split}%`,
                width: `${Math.max(1, 2 * invScale)}px`,
                transform: 'translateX(-50%)',
                boxShadow: '0 0 8px rgba(0,0,0,0.65)',
              }}
            />
            <button
              type="button"
              aria-label="Before and after split slider"
              onPointerDown={onHandlePointerDown}
              onDoubleClick={(e) => e.stopPropagation()}
              style={{
                left: `${split}%`,
                transform: `translate(-50%, -50%) scale(${invScale})`,
              }}
              className="absolute top-1/2 w-5 h-5 rounded-full bg-[#D97757] border-2 border-[#141311] ring-1 ring-[#ECEAE4]/70 shadow-lg cursor-ew-resize hover:bg-[#E28769] transition-colors"
            />
          </div>
        )}

        {/* Permanently mounted circular canvas loupe (instant <10ms show, zero crosshair!) */}
        <div
          ref={loupeElRef}
          data-testid="loupe-lens"
          data-loupe-visible="false"
          className="pointer-events-none absolute top-0 left-0 z-30 rounded-full overflow-hidden border-2 border-[#D97757] bg-[#141311]"
          style={{
            width: LOUPE_SIZE,
            height: LOUPE_SIZE,
            opacity: 0,
            visibility: 'hidden',
            willChange: 'transform',
            boxShadow: '0 14px 36px rgba(0,0,0,0.75), 0 0 0 1px rgba(20,19,17,0.9)',
          }}
        >
          <canvas
            ref={loupeCanvasRef}
            width={LOUPE_SIZE}
            height={LOUPE_SIZE}
            className="w-full h-full block"
          />
          <span
            ref={loupeBeforeLblRef}
            className="absolute top-2.5 left-1/2 -translate-x-[calc(100%+6px)] px-1.5 py-0.5 rounded bg-[#141311]/85 text-[8px] font-mono uppercase tracking-wider text-[#ECEAE4] transition-opacity"
          >
            B
          </span>
          <span
            ref={loupeAfterLblRef}
            className="absolute top-2.5 left-1/2 translate-x-[6px] px-1.5 py-0.5 rounded bg-[#141311]/85 text-[8px] font-mono uppercase tracking-wider text-[#D97757] transition-opacity"
          >
            A
          </span>
          <div
            ref={loupeBadgeRef}
            className="absolute bottom-2 left-1/2 -translate-x-1/2 px-1.5 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[9px] font-mono text-[#ECEAE4] whitespace-nowrap"
          >
            {loupeZoom}x · {Math.round(split)}%
          </div>
        </div>

        {/* Corner hint overlays */}
        {beforeSrc && !afterSrc && (
          <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
            Z loupe · Drag image to pan · Ctrl+scroll / double-click zoom at cursor
          </span>
        )}
        {beforeSrc && afterSrc && !sideBySide && (
          <>
            <span className="pointer-events-none absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4]">
              Before
            </span>
            <span className="pointer-events-none absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757]">
              After · {scaleLabel}
            </span>
            <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
              Z loupe · Drag image to pan · Ctrl+scroll / double-click zoom at cursor
            </span>
          </>
        )}
        {beforeSrc && afterSrc && sideBySide && (
          <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
            Z loupe · Synced zoom & pan · Double-click zoom at cursor
          </span>
        )}
      </div>
    </div>
  );
}
