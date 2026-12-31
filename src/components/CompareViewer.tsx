import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { computeDiffHeatmapRgba, DIFF_GAIN_OPTIONS } from '../lib/diff-map';
import type { DiffHeatmapStats } from '../lib/diff-map';
import { computeComparisonExportLayout, formatBytes, sanitizeFilename } from '../lib/engine';
import type { ImageStat } from '../lib/engine';
import { InteractiveDotField } from './InteractiveDotField';

interface CompareViewerProps {
  beforeSrc?: string;
  afterSrc?: string;
  beforeStat?: ImageStat;
  afterStat?: ImageStat;
  scaleLabel: string;
  modelLabel?: string;
  baseName?: string;
  status?: string;
  compact?: boolean;
  zenMode?: boolean;
  onToggleZen?: () => void;
  onOpenCropPreview?: () => void;
  onExportNotice?: (msg: string) => void;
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
const SBS_GAP_PX = 16;

type DecodedSource = ImageBitmap | HTMLImageElement;

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface ViewerLayout {
  mode: 'empty' | 'before-only' | 'slider' | 'sbs' | 'diff';
  beforeRect?: Rect;
  afterRect?: Rect;
  stageRect?: Rect;
}

interface DecodedEntry {
  source: DecodedSource;
  width: number;
  height: number;
  preview: DecodedSource;
  previewW: number;
  previewH: number;
}

const PREVIEW_MAX_EDGE = 2048;

function closeDecoded(entry?: DecodedEntry | null) {
  if (!entry || typeof ImageBitmap === 'undefined') return;
  if (entry.preview && entry.preview !== entry.source && entry.preview instanceof ImageBitmap) {
    entry.preview.close();
  }
  if (entry.source instanceof ImageBitmap) {
    entry.source.close();
  }
}

function drawCroppedBitmap(
  ctx: CanvasRenderingContext2D,
  dec: DecodedEntry,
  dest: Rect,
  viewW: number,
  viewH: number,
  dpr: number,
  interactive: boolean,
  clipRightCssX?: number,
) {
  const clipMaxX = clipRightCssX != null ? Math.min(viewW, clipRightCssX) : viewW;
  const visLeft = Math.max(0, dest.x);
  const visTop = Math.max(0, dest.y);
  const visRight = Math.min(clipMaxX, dest.x + dest.w);
  const visBottom = Math.min(viewH, dest.y + dest.h);
  const visW = visRight - visLeft;
  const visH = visBottom - visTop;
  if (visW <= 0 || visH <= 0 || dest.w <= 0 || dest.h <= 0) return;

  // During active drag/pan, draw from the GPU-friendly <=2048px mipmap when zoomed out
  // so 65MP images pan at native 60-144 FPS; on pointerup we swap back to full-res!
  const usePreview =
    interactive && dec.preview !== dec.source && dest.w * dpr <= dec.previewW * 1.25;
  const bmp = usePreview ? dec.preview : dec.source;
  const srcW = usePreview ? dec.previewW : dec.width;
  const srcH = usePreview ? dec.previewH : dec.height;

  const sx = ((visLeft - dest.x) / dest.w) * srcW;
  const sy = ((visTop - dest.y) / dest.h) * srcH;
  const sw = (visW / dest.w) * srcW;
  const sh = (visH / dest.h) * srcH;

  const dx = visLeft * dpr;
  const dy = visTop * dpr;
  const dw = visW * dpr;
  const dh = visH * dpr;

  const magRatio = dw / Math.max(1e-6, sw);
  ctx.imageSmoothingEnabled = magRatio < 1.5;
  ctx.imageSmoothingQuality = interactive ? 'low' : 'high';
  ctx.drawImage(bmp, sx, sy, sw, sh, dx, dy, dw, dh);
}

async function preloadAndDetectAlpha(
  src: string,
): Promise<(DecodedEntry & { hasAlpha: boolean }) | null> {
  if (!src) return null;
  try {
    const img = new Image();
    img.decoding = 'async';
    if (/^https?:/i.test(src)) {
      img.crossOrigin = 'anonymous';
    }
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('load failed'));
      img.src = src;
      if (img.complete && img.naturalWidth > 0) {
        resolve();
      }
    });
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

    // Build a fast <=2048px display mipmap so dragging/panning huge upscaled images stays 60-144 FPS
    let preview: DecodedSource = source;
    let previewW = width;
    let previewH = height;
    const maxEdge = Math.max(width, height);
    if (maxEdge > PREVIEW_MAX_EDGE && typeof createImageBitmap === 'function') {
      const pScale = PREVIEW_MAX_EDGE / maxEdge;
      const pw = Math.max(1, Math.round(width * pScale));
      const ph = Math.max(1, Math.round(height * pScale));
      try {
        preview = await createImageBitmap(source, {
          resizeWidth: pw,
          resizeHeight: ph,
          resizeQuality: 'high',
        });
        previewW = pw;
        previewH = ph;
      } catch {
        preview = source;
      }
    }

    let hasAlpha = false;
    if (!/^data:image\/jpe?g/i.test(src) && !/\.jpe?g(?:[&?]|$)/i.test(decodeURIComponent(src))) {
      try {
        const maxSide = 256;
        const s = Math.min(1, maxSide / Math.max(1, previewW, previewH));
        const cw = Math.max(1, Math.round(previewW * s));
        const ch = Math.max(1, Math.round(previewH * s));
        const c = document.createElement('canvas');
        c.width = cw;
        c.height = ch;
        const ctx = c.getContext('2d', { willReadFrequently: true });
        if (ctx) {
          ctx.drawImage(preview, 0, 0, cw, ch);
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

    return { source, width, height, preview, previewW, previewH, hasAlpha };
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
  modelLabel,
  baseName,
  status,
  compact,
  zenMode = false,
  onToggleZen,
  onOpenCropPreview,
  onExportNotice,
  onCopyOutput,
  onOpenOutput,
}: CompareViewerProps) {
  const [split, setSplit] = useState(50);
  const [sideBySide, setSideBySide] = useState(false);
  const [diffMode, setDiffMode] = useState(false);
  const [diffGain, setDiffGain] = useState<number>(6);
  const [diffStats, setDiffStats] = useState<DiffHeatmapStats | null>(null);
  const [diffVersion, setDiffVersion] = useState(0);
  const [blinkBefore, setBlinkBefore] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [zenBarVisible, setZenBarVisible] = useState(false);
  const zenHideTimerRef = useRef<number | null>(null);

  // Flash the minimal toolbar briefly on entering Zen Mode so Exit is obvious, then auto-hide.
  // Also re-fit smoothly if currently in fit mode.
  useEffect(() => {
    if (!zenMode) {
      setZenBarVisible(false);
      if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
      return;
    }
    setZenBarVisible(true);
    if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
    zenHideTimerRef.current = window.setTimeout(() => setZenBarVisible(false), 1800);
    return () => {
      if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
    };
  }, [zenMode]);
  const [exportPopoverPos, setExportPopoverPos] = useState<{ top: number; right: number }>({ top: 96, right: 260 });
  const [exportFormat, setExportFormat] = useState<'png' | 'jpg'>('png');
  const [exportLabels, setExportLabels] = useState(true);
  const [exporting, setExporting] = useState(false);
  const exportBtnRef = useRef<HTMLButtonElement>(null);
  const exportPopoverRef = useRef<HTMLDivElement>(null);

  // Close Export popover on outside click, Escape, or image change
  useEffect(() => {
    if (!afterSrc) setExportOpen(false);
  }, [afterSrc]);

  useEffect(() => {
    if (!exportOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !exportPopoverRef.current?.contains(target) &&
        !exportBtnRef.current?.contains(target)
      ) {
        setExportOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        setExportOpen(false);
      }
    };
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKey, true);
    };
  }, [exportOpen]);
  const [zoomMode, setZoomMode] = useState<'fit' | 'actual' | 'custom'>('fit');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [beforeNatural, setBeforeNatural] = useState<{ w: number; h: number } | null>(null);
  const [afterNatural, setAfterNatural] = useState<{ w: number; h: number } | null>(null);
  const [loadingBefore, setLoadingBefore] = useState(false);
  const [loadingAfter, setLoadingAfter] = useState(false);
  const [hasTransparency, setHasTransparency] = useState(false);
  const [viewport, setViewport] = useState<{ w: number; h: number }>({ w: 800, h: 600 });
  const [loupeEnabled, setLoupeEnabled] = useState(false);
  const [loupeZoom, setLoupeZoom] = useState<number>(5);

  const containerRef = useRef<HTMLDivElement>(null);
  const mainCanvasRef = useRef<HTMLCanvasElement>(null);
  const loupeElRef = useRef<HTMLDivElement>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement>(null);
  const loupeBadgeRef = useRef<HTMLDivElement>(null);
  const loupeBeforeLblRef = useRef<HTMLSpanElement>(null);
  const loupeAfterLblRef = useRef<HTMLSpanElement>(null);
  const singleLabelRef = useRef<HTMLSpanElement>(null);
  const sbsBeforeLabelRef = useRef<HTMLDivElement>(null);
  const sbsAfterLabelRef = useRef<HTMLDivElement>(null);
  const splitHandleRef = useRef<HTMLButtonElement>(null);

  const beforeDecodedRef = useRef<DecodedEntry | null>(null);
  const afterDecodedRef = useRef<DecodedEntry | null>(null);
  const diffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const zHeldRef = useRef(false);
  const zScrolledRef = useRef(false);
  const beforeAlphaRef = useRef(false);
  const afterAlphaRef = useRef(false);
  const panStartRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const dragRafRef = useRef<number | null>(null);
  const isInteractingRef = useRef(false);
  const lastPointerRef = useRef<{ clientX: number; clientY: number } | null>(null);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const zoomModeRef = useRef(zoomMode);
  zoomModeRef.current = zoomMode;
  const panRef = useRef(pan);
  panRef.current = pan;
  const splitRef = useRef(split);
  splitRef.current = split;

  // Measure preview viewport
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setViewport({ w: Math.max(1, entry.contentRect.width), h: Math.max(1, entry.contentRect.height) });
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

  // Decode before/after into full-resolution ImageBitmaps + fast <=2048px preview mipmaps
  useEffect(() => {
    let cancelled = false;
    const prev = beforeDecodedRef.current;
    beforeDecodedRef.current = null;
    beforeAlphaRef.current = false;
    if (!beforeSrc) {
      closeDecoded(prev);
      setLoadingBefore(false);
      setHasTransparency(afterAlphaRef.current);
      return;
    }
    setLoadingBefore(true);
    void preloadAndDetectAlpha(beforeSrc).then((res) => {
      if (cancelled) {
        closeDecoded(res);
        return;
      }
      closeDecoded(prev);
      setLoadingBefore(false);
      if (res) {
        beforeDecodedRef.current = {
          source: res.source,
          width: res.width,
          height: res.height,
          preview: res.preview,
          previewW: res.previewW,
          previewH: res.previewH,
        };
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
    const prev = afterDecodedRef.current;
    afterDecodedRef.current = null;
    afterAlphaRef.current = false;
    if (!afterSrc) {
      closeDecoded(prev);
      setLoadingAfter(false);
      setHasTransparency(beforeAlphaRef.current);
      return;
    }
    setLoadingAfter(true);
    void preloadAndDetectAlpha(afterSrc).then((res) => {
      if (cancelled) {
        closeDecoded(res);
        return;
      }
      closeDecoded(prev);
      setLoadingAfter(false);
      if (res) {
        afterDecodedRef.current = {
          source: res.source,
          width: res.width,
          height: res.height,
          preview: res.preview,
          previewW: res.previewW,
          previewH: res.previewH,
        };
        afterAlphaRef.current = res.hasAlpha;
        setAfterNatural({ w: res.width, h: res.height });
        setHasTransparency(beforeAlphaRef.current || afterAlphaRef.current);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [afterSrc]);

  // Cleanup ImageBitmaps on unmount
  useEffect(() => {
    return () => {
      if (dragRafRef.current != null) cancelAnimationFrame(dragRafRef.current);
      closeDecoded(beforeDecodedRef.current);
      closeDecoded(afterDecodedRef.current);
      beforeDecodedRef.current = null;
      afterDecodedRef.current = null;
    };
  }, []);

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
          Math.max(0.05, (viewport.w - 64 - SBS_GAP_PX) / Math.max(1, baseBeforeW + baseAfterW)),
          Math.max(0.05, (viewport.h - 76) / Math.max(1, baseH)),
        )
      : Math.min(
          1,
          Math.max(0.05, (viewport.w - 48) / Math.max(1, afterSrc ? baseAfterW : baseBeforeW)),
          Math.max(0.05, (viewport.h - 48) / Math.max(1, baseH)),
        );

  const effectiveZoom = zoomMode === 'fit' ? fitScale : zoomMode === 'actual' ? 1 : zoom;
  const fitScaleRef = useRef(fitScale);
  fitScaleRef.current = fitScale;

  // Build cached offscreen difference heatmap ONLY when Diff mode is active and image/gain changes
  useEffect(() => {
    if (!diffMode || !beforeSrc || !afterSrc) {
      diffCanvasRef.current = null;
      setDiffStats(null);
      return;
    }
    const bDec = beforeDecodedRef.current;
    const aDec = afterDecodedRef.current;
    if (!bDec || !aDec) return;

    const maxSide = 1280;
    const scale = Math.min(1, maxSide / Math.max(1, aDec.width, aDec.height));
    const dw = Math.max(1, Math.round(aDec.width * scale));
    const dh = Math.max(1, Math.round(aDec.height * scale));

    const cb = document.createElement('canvas');
    cb.width = dw;
    cb.height = dh;
    const ctxB = cb.getContext('2d', { willReadFrequently: true });
    const ca = document.createElement('canvas');
    ca.width = dw;
    ca.height = dh;
    const ctxA = ca.getContext('2d', { willReadFrequently: true });
    if (!ctxB || !ctxA) return;

    ctxB.imageSmoothingEnabled = true;
    ctxB.imageSmoothingQuality = 'high';
    ctxA.imageSmoothingEnabled = true;
    ctxA.imageSmoothingQuality = 'high';
    ctxB.drawImage(bDec.source, 0, 0, dw, dh);
    ctxA.drawImage(aDec.source, 0, 0, dw, dh);

    const imgB = ctxB.getImageData(0, 0, dw, dh);
    const imgA = ctxA.getImageData(0, 0, dw, dh);
    const { rgba, stats } = computeDiffHeatmapRgba(imgB.data, imgA.data, diffGain);
    const outCanvas = document.createElement('canvas');
    outCanvas.width = dw;
    outCanvas.height = dh;
    const outCtx = outCanvas.getContext('2d');
    if (!outCtx) return;
    outCtx.putImageData(new ImageData(new Uint8ClampedArray(rgba), dw, dh), 0, 0);
    diffCanvasRef.current = outCanvas;
    setDiffStats(stats);
    setDiffVersion((v) => v + 1);
  }, [diffMode, diffGain, beforeSrc, afterSrc, beforeNatural, afterNatural]);

  // Turn off diff/blink if afterSrc disappears
  useEffect(() => {
    if (!afterSrc) {
      setDiffMode(false);
      setBlinkBefore(false);
    }
  }, [afterSrc]);

  // Exact screen-space rectangles inside containerRef (CSS px)
  const computeLayoutFor = useCallback(
    (curPan: { x: number; y: number }): ViewerLayout => {
      if (!beforeSrc) return { mode: 'empty' };
      const cx = viewport.w / 2 + curPan.x;
      const cy = viewport.h / 2 + curPan.y;

      if (!afterSrc) {
        const w = baseBeforeW * effectiveZoom;
        const h = baseH * effectiveZoom;
        return { mode: 'before-only', beforeRect: { x: cx - w / 2, y: cy - h / 2, w, h } };
      }

      if (diffMode) {
        const w = baseAfterW * effectiveZoom;
        const h = baseH * effectiveZoom;
        return { mode: 'diff', stageRect: { x: cx - w / 2, y: cy - h / 2, w, h } };
      }

      if (sideBySide) {
        const bw = baseBeforeW * effectiveZoom;
        const aw = baseAfterW * effectiveZoom;
        const h = baseH * effectiveZoom;
        const totalW = bw + SBS_GAP_PX + aw;
        const startX = cx - totalW / 2;
        return {
          mode: 'sbs',
          beforeRect: { x: startX, y: cy - h / 2, w: bw, h },
          afterRect: { x: startX + bw + SBS_GAP_PX, y: cy - h / 2, w: aw, h },
        };
      }

      const w = baseAfterW * effectiveZoom;
      const h = baseH * effectiveZoom;
      return { mode: 'slider', stageRect: { x: cx - w / 2, y: cy - h / 2, w, h } };
    },
    [afterSrc, baseAfterW, baseBeforeW, baseH, beforeSrc, diffMode, effectiveZoom, sideBySide, viewport.h, viewport.w],
  );

  const layout = computeLayoutFor(pan);
  const layoutRef = useRef(layout);
  layoutRef.current = layout;

  const paintCanvasAndOverlays = useCallback(
    (curLayout: ViewerLayout, curSplit: number, interactive: boolean) => {
      const canvas = mainCanvasRef.current;
      if (!canvas) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const pw = Math.max(1, Math.round(viewport.w * dpr));
      const ph = Math.max(1, Math.round(viewport.h * dpr));
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.clearRect(0, 0, pw, ph);

      const beforeDec = beforeDecodedRef.current;
      const afterDec = afterDecodedRef.current;

      const strokeRectCss = (r: Rect, color: string, lineWidth = 1) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth * dpr;
        ctx.strokeRect(
          Math.round(r.x * dpr) + 0.5,
          Math.round(r.y * dpr) + 0.5,
          Math.round(r.w * dpr),
          Math.round(r.h * dpr),
        );
        ctx.restore();
      };

      if (curLayout.mode === 'before-only' && curLayout.beforeRect) {
        if (beforeDec) {
          drawCroppedBitmap(ctx, beforeDec, curLayout.beforeRect, viewport.w, viewport.h, dpr, interactive);
        }
        strokeRectCss(curLayout.beforeRect, '#312F2B', 1);
        if (singleLabelRef.current) {
          const r = curLayout.beforeRect;
          singleLabelRef.current.style.left = `${Math.max(40, Math.min(viewport.w - 40, r.x + r.w / 2))}px`;
          singleLabelRef.current.style.top = `${Math.min(viewport.h - 28, r.y + r.h + 8)}px`;
        }
      } else if (curLayout.mode === 'sbs' && curLayout.beforeRect && curLayout.afterRect) {
        if (beforeDec) {
          drawCroppedBitmap(ctx, beforeDec, curLayout.beforeRect, viewport.w, viewport.h, dpr, interactive);
        }
        strokeRectCss(curLayout.beforeRect, '#312F2B', 1);
        if (afterDec) {
          drawCroppedBitmap(
            ctx,
            blinkBefore && beforeDec ? beforeDec : afterDec,
            curLayout.afterRect,
            viewport.w,
            viewport.h,
            dpr,
            interactive,
          );
        }
        strokeRectCss(curLayout.afterRect, 'rgba(217, 119, 87, 0.55)', 1);
        if (sbsBeforeLabelRef.current) {
          sbsBeforeLabelRef.current.style.left = `${curLayout.beforeRect.x + curLayout.beforeRect.w / 2}px`;
          sbsBeforeLabelRef.current.style.top = `${Math.max(8, curLayout.beforeRect.y - 26)}px`;
        }
        if (sbsAfterLabelRef.current) {
          sbsAfterLabelRef.current.style.left = `${curLayout.afterRect.x + curLayout.afterRect.w / 2}px`;
          sbsAfterLabelRef.current.style.top = `${Math.max(8, curLayout.afterRect.y - 26)}px`;
        }
      } else if (curLayout.mode === 'diff' && curLayout.stageRect) {
        const r = curLayout.stageRect;
        if (blinkBefore && beforeDec) {
          drawCroppedBitmap(ctx, beforeDec, r, viewport.w, viewport.h, dpr, interactive);
        } else if (diffCanvasRef.current) {
          ctx.save();
          ctx.imageSmoothingEnabled = !interactive;
          ctx.drawImage(
            diffCanvasRef.current,
            0,
            0,
            diffCanvasRef.current.width,
            diffCanvasRef.current.height,
            r.x * dpr,
            r.y * dpr,
            r.w * dpr,
            r.h * dpr,
          );
          ctx.restore();
        }
        strokeRectCss(r, blinkBefore ? 'rgba(236,234,228,0.5)' : 'rgba(212,168,83,0.6)', 1);
        if (splitHandleRef.current) {
          splitHandleRef.current.style.opacity = '0';
          splitHandleRef.current.style.pointerEvents = 'none';
        }
      } else if (curLayout.mode === 'slider' && curLayout.stageRect) {
        const r = curLayout.stageRect;
        const splitX = r.x + (curSplit / 100) * r.w;
        if (blinkBefore && beforeDec) {
          drawCroppedBitmap(ctx, beforeDec, r, viewport.w, viewport.h, dpr, interactive);
        } else {
          if (afterDec) {
            drawCroppedBitmap(ctx, afterDec, r, viewport.w, viewport.h, dpr, interactive);
          }
          if (beforeDec && curSplit > 0) {
            drawCroppedBitmap(ctx, beforeDec, r, viewport.w, viewport.h, dpr, interactive, splitX);
          }
        }
        strokeRectCss(r, '#312F2B', 1);

        if (!blinkBefore && splitX >= -2 && splitX <= viewport.w + 2) {
          const lineW = Math.max(2, Math.round(2 * dpr));
          const top = Math.max(0, r.y) * dpr;
          const bottom = Math.min(viewport.h, r.y + r.h) * dpr;
          if (bottom > top) {
            ctx.fillStyle = 'rgba(0,0,0,0.45)';
            ctx.fillRect(Math.round(splitX * dpr - lineW / 2 - dpr), top, lineW + dpr * 2, bottom - top);
            ctx.fillStyle = '#D97757';
            ctx.fillRect(Math.round(splitX * dpr - lineW / 2), top, lineW, bottom - top);
          }
        }
        if (splitHandleRef.current) {
          const visible = !blinkBefore && splitX >= -14 && splitX <= viewport.w + 14;
          splitHandleRef.current.style.opacity = visible ? '1' : '0';
          splitHandleRef.current.style.pointerEvents = visible ? 'auto' : 'none';
          splitHandleRef.current.style.left = `${splitX}px`;
          splitHandleRef.current.style.top = `${Math.max(18, Math.min(viewport.h - 18, r.y + r.h / 2))}px`;
        }
      }
    },
    [blinkBefore, viewport.h, viewport.w],
  );

  // Main viewport canvas draw — useLayoutEffect keeps canvas buffer, image, and labels
  // locked in the exact same frame when resizing or toggling Full View (zero stretch/offset!).
  useLayoutEffect(() => {
    if (isInteractingRef.current) return;
    paintCanvasAndOverlays(layout, split, false);
  }, [beforeNatural, afterNatural, layout, split, diffVersion, blinkBefore, paintCanvasAndOverlays]);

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

      const lx = clientX - containerRect.left;
      const ly = clientY - containerRect.top;
      const cur = layoutRef.current;
      const inRect = (r?: Rect) => r && lx >= r.x && lx <= r.x + r.w && ly >= r.y && ly <= r.y + r.h;

      let hit: { u: number; v: number; source: 'slider' | 'before' | 'after' | 'before-only'; rect: Rect } | null = null;
      if (cur.mode === 'before-only' && inRect(cur.beforeRect)) {
        const r = cur.beforeRect!;
        hit = { u: (lx - r.x) / Math.max(1, r.w), v: (ly - r.y) / Math.max(1, r.h), source: 'before-only', rect: r };
      } else if (cur.mode === 'slider' && inRect(cur.stageRect)) {
        const r = cur.stageRect!;
        hit = { u: (lx - r.x) / Math.max(1, r.w), v: (ly - r.y) / Math.max(1, r.h), source: 'slider', rect: r };
      } else if (cur.mode === 'sbs') {
        if (inRect(cur.beforeRect)) {
          const r = cur.beforeRect!;
          hit = { u: (lx - r.x) / Math.max(1, r.w), v: (ly - r.y) / Math.max(1, r.h), source: 'before', rect: r };
        } else if (inRect(cur.afterRect)) {
          const r = cur.afterRect!;
          hit = { u: (lx - r.x) / Math.max(1, r.w), v: (ly - r.y) / Math.max(1, r.h), source: 'after', rect: r };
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

      const beforeDec = beforeDecodedRef.current;
      const afterDec = afterSrc ? afterDecodedRef.current : null;
      if (!beforeDec && !afterDec) {
        hideLoupe();
        return;
      }

      const normHalfW = LOUPE_RADIUS / Math.max(1, hit.rect.w * loupeZoom);
      const normHalfH = LOUPE_RADIUS / Math.max(1, hit.rect.h * loupeZoom);

      const drawLayer = (dec: { source: DecodedSource; width: number; height: number } | null) => {
        if (!dec) return;
        const sx = (hit!.u - normHalfW) * dec.width;
        const sy = (hit!.v - normHalfH) * dec.height;
        const sw = normHalfW * 2 * dec.width;
        const sh = normHalfH * 2 * dec.height;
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
        drawLayer(afterDec);
        const curSplit = splitRef.current;
        const splitPx =
          hit.source === 'slider'
            ? (LOUPE_RADIUS + (curSplit / 100 - hit.u) * hit.rect.w * loupeZoom) * dpr
            : (curSplit / 100) * pxSize;
        clampedSplitPx = Math.max(0, Math.min(pxSize, splitPx));

        if (clampedSplitPx > 0 && beforeDec) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, clampedSplitPx, pxSize);
          ctx.clip();
          drawLayer(beforeDec);
          ctx.restore();
        }

        if (clampedSplitPx > 0 && clampedSplitPx < pxSize) {
          ctx.fillStyle = '#D97757';
          const lineW = Math.max(2, Math.round(2 * dpr));
          ctx.fillRect(Math.round(clampedSplitPx - lineW / 2), 0, lineW, pxSize);
        }
      }

      el.style.transform = `translate3d(${Math.round(lx - LOUPE_RADIUS)}px, ${Math.round(ly - LOUPE_RADIUS)}px, 0)`;
      el.style.opacity = '1';
      el.style.visibility = 'visible';
      el.setAttribute('data-loupe-visible', 'true');
      const badge = loupeBadgeRef.current;
      if (badge) {
        badge.textContent = beforeOnly ? `${loupeZoom}x · Input` : `${loupeZoom}x · ${Math.round(splitRef.current)}%`;
      }
      const splitRatio = clampedSplitPx / pxSize;
      if (loupeBeforeLblRef.current) {
        loupeBeforeLblRef.current.style.opacity = beforeOnly || splitRatio > 0.12 ? '1' : '0';
      }
      if (loupeAfterLblRef.current) {
        loupeAfterLblRef.current.style.opacity = !beforeOnly && splitRatio < 0.88 ? '1' : '0';
      }
    },
    [afterSrc, beforeSrc, hideLoupe, loupeEnabled, loupeZoom],
  );

  // Redraw loupe immediately when toggled via Z, zoom/pan/split changes, or images finish decoding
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
  }, [drawLoupeAt, hideLoupe, loupeEnabled, loupeZoom, split, effectiveZoom, pan.x, pan.y, sideBySide, beforeNatural, afterNatural]);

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
        if (!e.repeat) {
          zHeldRef.current = true;
          zScrolledRef.current = false;
        }
        return;
      }
      if (e.key.toLowerCase() === 'd' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!afterSrc) return;
        e.preventDefault();
        setSideBySide(false);
        setDiffMode((v) => !v);
        return;
      }
      if ((e.code === 'Space' || e.key.toLowerCase() === 'b') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (!afterSrc) return;
        if (target && target.tagName === 'BUTTON' && e.code === 'Space') return;
        e.preventDefault();
        if (!e.repeat) setBlinkBefore(true);
        return;
      }
      if (e.key === 'Escape' && loupeEnabled) {
        e.preventDefault();
        e.stopPropagation();
        setLoupeEnabled(false);
        hideLoupe();
        return;
      }
      if (!afterSrc || sideBySide || diffMode) return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setSplit((s) => Math.max(0, s - (e.shiftKey ? 10 : 2)));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setSplit((s) => Math.min(100, s + (e.shiftKey ? 10 : 2)));
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space' || e.key.toLowerCase() === 'b') {
        setBlinkBefore(false);
      } else if (e.key.toLowerCase() === 'z') {
        const didScroll = zScrolledRef.current;
        zHeldRef.current = false;
        zScrolledRef.current = false;
        // Plain Z tap toggles the loupe; holding Z + scroll only adjusts magnification
        if (!didScroll && beforeSrc && !e.ctrlKey && !e.metaKey && !e.altKey) {
          setLoupeEnabled((v) => !v);
        }
      }
    };
    const onBlur = () => {
      setBlinkBefore(false);
      zHeldRef.current = false;
      zScrolledRef.current = false;
    };
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('keyup', onKeyUp, true);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKey, true);
      window.removeEventListener('keyup', onKeyUp, true);
      window.removeEventListener('blur', onBlur);
    };
  }, [afterSrc, beforeSrc, diffMode, hideLoupe, loupeEnabled, sideBySide]);

  const updateSplitFromClientX = useCallback((clientX: number): number | null => {
    const containerRect = containerRef.current?.getBoundingClientRect();
    const stageRect = layoutRef.current.stageRect;
    if (!containerRect || !stageRect || stageRect.w <= 0) return null;
    const lx = clientX - containerRect.left;
    const pct = Math.max(0, Math.min(100, ((lx - stageRect.x) / stageRect.w) * 100));
    splitRef.current = pct;
    return pct;
  }, []);

  useEffect(() => {
    if (!isDraggingSplit && !isPanning) return;
    isInteractingRef.current = true;
    let latestClientX = 0;
    let latestClientY = 0;

    const scheduleFrame = () => {
      if (dragRafRef.current != null) return;
      dragRafRef.current = requestAnimationFrame(() => {
        dragRafRef.current = null;
        const curLayout = computeLayoutFor(panRef.current);
        layoutRef.current = curLayout;
        paintCanvasAndOverlays(curLayout, splitRef.current, true);
        if (loupeEnabled) drawLoupeAt(latestClientX, latestClientY);
      });
    };

    const onMove = (e: PointerEvent) => {
      latestClientX = e.clientX;
      latestClientY = e.clientY;
      if (isDraggingSplit) {
        updateSplitFromClientX(e.clientX);
      } else if (isPanning && panStartRef.current) {
        panRef.current = {
          x: panStartRef.current.px + (e.clientX - panStartRef.current.x),
          y: panStartRef.current.py + (e.clientY - panStartRef.current.y),
        };
      }
      scheduleFrame();
    };

    const onUp = () => {
      if (dragRafRef.current != null) {
        cancelAnimationFrame(dragRafRef.current);
        dragRafRef.current = null;
      }
      isInteractingRef.current = false;
      const finalLayout = computeLayoutFor(panRef.current);
      layoutRef.current = finalLayout;
      // Immediately re-render crisp full-resolution bitmap on release
      paintCanvasAndOverlays(finalLayout, splitRef.current, false);
      if (isPanning) setPan(panRef.current);
      if (isDraggingSplit) setSplit(splitRef.current);
      setIsDraggingSplit(false);
      setIsPanning(false);
      panStartRef.current = null;
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      if (dragRafRef.current != null) {
        cancelAnimationFrame(dragRafRef.current);
        dragRafRef.current = null;
      }
      isInteractingRef.current = false;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [computeLayoutFor, drawLoupeAt, isDraggingSplit, isPanning, loupeEnabled, paintCanvasAndOverlays, updateSplitFromClientX]);

  const beginPan = (e: React.PointerEvent) => {
    if (!beforeSrc) return;
    if (e.button !== 0 && e.button !== 1) return;
    e.preventDefault();
    panStartRef.current = { x: e.clientX, y: e.clientY, px: panRef.current.x, py: panRef.current.y };
    setIsPanning(true);
  };

  // Slider moves ONLY by dragging the center handle — dragging anywhere else pans the image!
  const onHandlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    e.preventDefault();
    setIsDraggingSplit(true);
  };

  // Non-passive wheel listener:
  // - Ctrl/Cmd+scroll zooms the main image at cursor
  // - Shift+scroll (when loupe open) or Z+scroll steps loupe magnification (2x..8x)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const handleWheel = (e: WheelEvent) => {
      if (!beforeSrc) return;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18, e.clientX, e.clientY);
        return;
      }
      const wantsLoupeZoom = zHeldRef.current || (e.shiftKey && loupeEnabled);
      if (wantsLoupeZoom && e.deltaY !== 0) {
        e.preventDefault();
        if (zHeldRef.current) {
          zScrolledRef.current = true;
          if (!loupeEnabled) setLoupeEnabled(true);
        }
        const dir = e.deltaY < 0 ? 1 : -1;
        setLoupeZoom((cur) => {
          const idx = LOUPE_ZOOMS.indexOf(cur as (typeof LOUPE_ZOOMS)[number]);
          const base = idx === -1 ? 2 : idx;
          const next = Math.max(0, Math.min(LOUPE_ZOOMS.length - 1, base + dir));
          return LOUPE_ZOOMS[next];
        });
      }
    };
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [beforeSrc, loupeEnabled, zoomBy]);

  const isCompleted = status === 'done' || status === 'skipped';
  const zoomLabel = zoomMode === 'fit' ? `Fit (${Math.round(effectiveZoom * 100)}%)` : `${Math.round(effectiveZoom * 100)}%`;
  const beforeDim = beforeStat?.width ? `${beforeStat.width}×${beforeStat.height}` : beforeNatural ? `${beforeNatural.w}×${beforeNatural.h}` : '';
  const afterDim = afterStat?.width ? `${afterStat.width}×${afterStat.height}` : afterNatural ? `${afterNatural.w}×${afterNatural.h}` : '';

  const handleExportComparison = useCallback(async () => {
    const beforeDec = beforeDecodedRef.current;
    const afterDec = afterDecodedRef.current;
    const b = window.xscalar;
    if (!beforeDec || !afterDec || !b?.saveComparisonImage) {
      onExportNotice?.('Wait for both Before and After images to finish loading.');
      return;
    }

    setExporting(true);
    try {
      const mode = sideBySide ? 'sbs' : 'slider';
      const layoutOut = computeComparisonExportLayout({
        mode,
        beforeW: beforeDec.width,
        beforeH: beforeDec.height,
        afterW: afterDec.width,
        afterH: afterDec.height,
        splitPct: split,
        includeLabels: exportLabels,
        maxDimension: 4096,
      });

      const canvas = document.createElement('canvas');
      canvas.width = layoutOut.width;
      canvas.height = layoutOut.height;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Could not create canvas context for export.');

      ctx.fillStyle = '#141311';
      ctx.fillRect(0, 0, layoutOut.width, layoutOut.height);

      const drawPill = (
        text: string,
        x: number,
        y: number,
        align: 'left' | 'right' | 'center',
        accent = false,
        centerVerticallyIn?: number,
      ) => {
        const fontSize = Math.max(14, Math.min(28, Math.round(layoutOut.height * 0.022)));
        ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        const padX = Math.round(fontSize * 0.65);
        const padY = Math.round(fontSize * 0.35);
        const tw = ctx.measureText(text).width;
        const bw = tw + padX * 2;
        const bh = fontSize + padY * 2;
        const bx = align === 'center' ? x - bw / 2 : align === 'right' ? x - bw : x;
        const by = centerVerticallyIn != null ? Math.round((centerVerticallyIn - bh) / 2) : y;
        ctx.fillStyle = 'rgba(20, 19, 17, 0.88)';
        ctx.strokeStyle = accent ? 'rgba(217, 119, 87, 0.78)' : 'rgba(60, 56, 50, 0.9)';
        ctx.lineWidth = Math.max(1.5, fontSize / 12);
        const r = Math.min(8, bh / 3);
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, r);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = accent ? '#D97757' : '#ECEAE4';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillText(text, bx + padX, by + bh / 2 + 1);
      };

      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';

      const beforeText = beforeDim ? `Before · ${beforeDim}` : 'Before';
      const afterCore = modelLabel ? `After · ${scaleLabel} · ${modelLabel}` : `After · ${scaleLabel}`;
      const afterText = afterDim ? `${afterCore} (${afterDim})` : afterCore;

      if (mode === 'slider') {
        ctx.drawImage(afterDec.source, 0, 0, layoutOut.width, layoutOut.height);
        if (layoutOut.splitX > 0) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, layoutOut.splitX, layoutOut.height);
          ctx.clip();
          ctx.drawImage(beforeDec.source, 0, 0, layoutOut.width, layoutOut.height);
          ctx.restore();
        }
        const lw = Math.max(3, Math.round(layoutOut.width * 0.0022));
        ctx.fillStyle = 'rgba(0,0,0,0.45)';
        ctx.fillRect(layoutOut.splitX - lw, 0, lw * 2, layoutOut.height);
        ctx.fillStyle = '#D97757';
        ctx.fillRect(layoutOut.splitX - Math.round(lw / 2), 0, lw, layoutOut.height);

        if (exportLabels) {
          const margin = Math.max(14, Math.round(layoutOut.height * 0.02));
          drawPill(beforeText, margin, margin, 'left', false);
          drawPill(afterText, layoutOut.width - margin, margin, 'right', true);
        }
      } else {
        ctx.drawImage(
          beforeDec.source,
          layoutOut.beforeRect.x,
          layoutOut.beforeRect.y,
          layoutOut.beforeRect.w,
          layoutOut.beforeRect.h,
        );
        ctx.drawImage(
          afterDec.source,
          layoutOut.afterRect.x,
          layoutOut.afterRect.y,
          layoutOut.afterRect.w,
          layoutOut.afterRect.h,
        );
        if (exportLabels && layoutOut.headerHeight > 0) {
          drawPill(
            beforeText,
            layoutOut.beforeRect.x + layoutOut.beforeRect.w / 2,
            0,
            'center',
            false,
            layoutOut.headerHeight,
          );
          drawPill(
            afterText,
            layoutOut.afterRect.x + layoutOut.afterRect.w / 2,
            0,
            'center',
            true,
            layoutOut.headerHeight,
          );
        }
      }

      const mime = exportFormat === 'jpg' ? 'image/jpeg' : 'image/png';
      const dataUrl = canvas.toDataURL(mime, 0.92);
      const cleanBase = sanitizeFilename((baseName || 'comparison').replace(/\.[^.]+$/, ''));
      const defaultName = `${cleanBase}_compare_${mode}.${exportFormat}`;
      const res = await b.saveComparisonImage({ defaultName, format: exportFormat, dataUrl });
      if (res.savedPath) {
        setExportOpen(false);
        onExportNotice?.(`Exported comparison to ${res.savedPath.split(/[\\/]/).pop()}`);
      }
    } catch (err) {
      onExportNotice?.(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExporting(false);
    }
  }, [afterDim, baseName, beforeDim, exportFormat, exportLabels, modelLabel, onExportNotice, scaleLabel, sideBySide, split]);

  const splitHandlePos =
    layout.mode === 'slider' && layout.stageRect
      ? {
          x: layout.stageRect.x + (split / 100) * layout.stageRect.w,
          y: layout.stageRect.y + layout.stageRect.h / 2,
        }
      : null;

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 relative">
      {/* In Zen Mode, show a clean floating toolbar ONLY when hovering near the top edge (or briefly on enter) */}
      {zenMode && (
        <div
          onPointerEnter={() => {
            if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
            setZenBarVisible(true);
          }}
          className="absolute top-0 left-0 right-0 h-10 z-30"
        />
      )}
      <div
        onPointerEnter={() => {
          if (zenMode) {
            if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
            setZenBarVisible(true);
          }
        }}
        onPointerLeave={() => {
          if (zenMode) {
            if (zenHideTimerRef.current) window.clearTimeout(zenHideTimerRef.current);
            zenHideTimerRef.current = window.setTimeout(() => setZenBarVisible(false), 600);
          }
        }}
        className={`flex items-center gap-1 ${compact ? 'px-2 py-1' : 'px-2.5 py-1.5'} border-b border-[#2A2824] bg-[#181715] overflow-x-auto flex-nowrap ${
          zenMode
            ? `absolute top-0 left-0 right-0 z-40 bg-[#181715]/92 transition-all duration-200 ${
                zenBarVisible || exportOpen ? 'translate-y-0 opacity-100' : '-translate-y-full opacity-0 pointer-events-none'
              }`
            : ''
        }`}
      >
        <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold mr-0.5 shrink-0 hidden 2xl:inline">
          Preview
        </span>
        <button
          className={!sideBySide && !diffMode && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setSideBySide(false);
            setDiffMode(false);
            setPan({ x: 0, y: 0 });
            setZoomMode('fit');
          }}
          title="Before/after slider (drag center handle)"
        >
          Slider
        </button>
        <button
          className={sideBySide && !diffMode && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setDiffMode(false);
            setSideBySide(true);
            setPan({ x: 0, y: 0 });
            setZoomMode('fit');
          }}
          title="Show before and after side by side at identical height"
        >
          Side by side
        </button>
        <button
          className={diffMode && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onClick={() => {
            setSideBySide(false);
            setDiffMode((v) => !v);
          }}
          title="Amplified difference heatmap showing exactly what changed (D)"
        >
          Diff
        </button>
        <button
          className={blinkBefore && afterSrc ? activeBtnCls : btnCls}
          disabled={!afterSrc}
          onPointerDown={() => setBlinkBefore(true)}
          onPointerUp={() => setBlinkBefore(false)}
          onPointerLeave={() => setBlinkBefore(false)}
          onPointerCancel={() => setBlinkBefore(false)}
          title="Hold to flash Original in place (or hold Space / B)"
        >
          Blink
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
          title="Toggle circular loupe magnifier (Z to toggle · Shift+scroll or Z+scroll to switch 2x–8x · Esc to close)"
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

        {onOpenCropPreview && (
          <button
            className={btnCls}
            disabled={!beforeSrc}
            onClick={onOpenCropPreview}
            title="Compare 2–4 models or face-restore settings on a fast 256×256 crop"
          >
            A/B Crop
          </button>
        )}
        {beforeSrc && afterSrc && (
          <div className="relative shrink-0">
            <button
              ref={exportBtnRef}
              className={exportOpen ? activeBtnCls : btnCls}
              disabled={loadingBefore || loadingAfter || exporting}
              onClick={() => {
                if (!exportOpen && exportBtnRef.current) {
                  const r = exportBtnRef.current.getBoundingClientRect();
                  setExportPopoverPos({
                    top: Math.round(r.bottom + 6),
                    right: Math.max(12, Math.round(window.innerWidth - r.right)),
                  });
                }
                setExportOpen((o) => !o);
              }}
              title="Export current Slider or Side-by-side comparison as PNG or JPG"
            >
              Export
            </button>
            {exportOpen && (
              <div
                ref={exportPopoverRef}
                style={{ top: exportPopoverPos.top, right: exportPopoverPos.right }}
                className="fixed z-40 w-56 rounded-lg bg-[#181715] border border-[#312F2B] shadow-2xl p-2.5 space-y-2"
              >
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold">
                    Export {sideBySide ? 'Side-by-side' : 'Slider'}
                  </span>
                  <button
                    onClick={() => setExportOpen(false)}
                    className="text-[11px] text-[#6E6A63] hover:text-[#ECEAE4] cursor-pointer"
                  >
                    ×
                  </button>
                </div>
                <div className="flex gap-1">
                  {(['png', 'jpg'] as const).map((fmt) => (
                    <button
                      key={fmt}
                      onClick={() => setExportFormat(fmt)}
                      className={`flex-1 py-1 rounded text-[10px] font-mono uppercase border cursor-pointer ${
                        exportFormat === fmt
                          ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                          : 'bg-[#141311] border-[#2A2824] text-[#A6A29A]'
                      }`}
                    >
                      {fmt}
                    </button>
                  ))}
                </div>
                <label className="flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={exportLabels}
                    onChange={(e) => setExportLabels(e.target.checked)}
                    className="accent-[#D97757] w-3 h-3"
                  />
                  <span className="text-[10.5px] text-[#A6A29A]">Include labels & dimensions</span>
                </label>
                <button
                  disabled={exporting}
                  onClick={() => void handleExportComparison()}
                  className="w-full py-1.5 rounded-md bg-[#D97757] hover:bg-[#E28769] text-white text-[11px] font-semibold cursor-pointer disabled:opacity-40"
                >
                  {exporting ? 'Rendering…' : `Save ${exportFormat.toUpperCase()}…`}
                </button>
              </div>
            )}
          </div>
        )}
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
        {onToggleZen && (
          <button
            className={zenMode ? activeBtnCls : btnCls}
            disabled={!beforeSrc}
            onClick={onToggleZen}
            title={zenMode ? 'Exit distraction-free view (F or Esc)' : 'View image without sidebars or logs (F)'}
          >
            {zenMode ? 'Exit Full' : 'Full View'}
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
          hasTransparency ? 'checker-bg' : 'studio-canvas'
        } ${isPanning ? 'cursor-grabbing' : loupeEnabled ? 'cursor-none' : beforeSrc ? 'cursor-grab' : ''}`}
      >
        {/* Viewport-sized canvas: never creates 65MP DOM/GPU layers, zero black boxes, razor-sharp at every zoom */}
        {!hasTransparency && <InteractiveDotField />}
        <canvas ref={mainCanvasRef} className="absolute inset-0 w-full h-full block pointer-events-none" />

        {!beforeSrc && (
          <div className="relative z-10 pointer-events-none max-w-md w-full mx-6">
            <div className="rounded-2xl border border-dashed border-[#3B362E] bg-[#161512]/75 backdrop-blur-sm px-8 py-10 text-center space-y-4 shadow-[0_24px_60px_rgba(0,0,0,0.45)]">
              <div className="mx-auto w-12 h-12 rounded-xl bg-gradient-to-br from-[#D97757]/25 to-[#D4A853]/12 border border-[#D97757]/40 grid place-items-center shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#E08463" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="18" height="18" rx="3" />
                  <circle cx="8.5" cy="8.5" r="1.5" />
                  <path d="m21 15-5-5L5 21" />
                </svg>
              </div>
              <div className="space-y-1.5">
                <div className="text-xl font-serif-editorial font-semibold text-[#F1EFE9]">
                  Drop images to upscale
                </div>
                <p className="text-xs text-[#8D887F] leading-relaxed">
                  Drag files or a folder anywhere in the window, or use shortcuts below.
                </p>
              </div>
              <div className="flex items-center justify-center gap-3 pt-1 text-[10.5px] font-mono text-[#A6A29A]">
                <span className="inline-flex items-center gap-1.5"><span className="kbd-cap">Ctrl+O</span> Browse</span>
                <span className="text-[#3C3831]">·</span>
                <span className="inline-flex items-center gap-1.5"><span className="kbd-cap">Ctrl+V</span> Paste</span>
                <span className="text-[#3C3831]">·</span>
                <span className="inline-flex items-center gap-1.5"><span className="kbd-cap">Ctrl+Enter</span> Run</span>
              </div>
              <div className="flex items-center justify-center gap-1.5 pt-1">
                {['PNG', 'JPG', 'WebP', 'BMP'].map((fmt) => (
                  <span key={fmt} className="px-2 py-0.5 rounded-full bg-[#1F1D19] border border-[#2F2C27] text-[9.5px] font-mono text-[#7C776E]">
                    {fmt}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}

        {(loadingBefore || loadingAfter) && beforeSrc && (
          <div className="pointer-events-none absolute top-2.5 left-1/2 -translate-x-1/2 z-20 px-2.5 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[10px] font-mono text-[#A6A29A]">
            Decoding full resolution…
          </div>
        )}

        {/* Single-image label */}
        {layout.mode === 'before-only' && layout.beforeRect && beforeDim && (
          <span
            ref={singleLabelRef}
            style={{
              left: Math.max(40, Math.min(viewport.w - 40, layout.beforeRect.x + layout.beforeRect.w / 2)),
              top: Math.min(viewport.h - 28, layout.beforeRect.y + layout.beforeRect.h + 8),
              transform: 'translateX(-50%)',
            }}
            className="pointer-events-none absolute px-2 py-0.5 rounded bg-[#141311]/85 text-[10px] font-mono text-[#A6A29A] whitespace-nowrap"
          >
            Input · {beforeDim}
          </span>
        )}

        {/* Side-by-side labels positioned cleanly above each image */}
        {layout.mode === 'sbs' && layout.beforeRect && layout.afterRect && (
          <>
            <div
              ref={sbsBeforeLabelRef}
              style={{
                left: layout.beforeRect.x + layout.beforeRect.w / 2,
                top: Math.max(8, layout.beforeRect.y - 26),
                transform: 'translateX(-50%)',
              }}
              className="pointer-events-none absolute flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4] whitespace-nowrap"
            >
              <span>Before</span>
              {beforeDim && <span className="text-[#A6A29A]">{beforeDim}</span>}
            </div>
            <div
              ref={sbsAfterLabelRef}
              style={{
                left: layout.afterRect.x + layout.afterRect.w / 2,
                top: Math.max(8, layout.afterRect.y - 26),
                transform: 'translateX(-50%)',
              }}
              className="pointer-events-none absolute flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#181715]/95 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757] whitespace-nowrap"
            >
              <span>After · {scaleLabel}</span>
              {afterDim && <span className="text-[#A6A29A]">{afterDim}</span>}
            </div>
          </>
        )}

        {/* Slider center handle — native screen resolution, moves ONLY when dragged directly */}
        {layout.mode === 'slider' && splitHandlePos && (
          <button
            ref={splitHandleRef}
            type="button"
            aria-label="Before and after split slider"
            onPointerDown={onHandlePointerDown}
            onDoubleClick={(e) => e.stopPropagation()}
            style={{
              left: splitHandlePos.x,
              top: Math.max(18, Math.min(viewport.h - 18, splitHandlePos.y)),
              transform: 'translate(-50%, -50%)',
              opacity: splitHandlePos.x >= -14 && splitHandlePos.x <= viewport.w + 14 ? 1 : 0,
              pointerEvents: splitHandlePos.x >= -14 && splitHandlePos.x <= viewport.w + 14 ? 'auto' : 'none',
            }}
            className="absolute z-20 w-7 h-7 rounded-full bg-[#D97757] border-2 border-[#141311] ring-1 ring-[#ECEAE4]/80 shadow-[0_4px_14px_rgba(0,0,0,0.65)] cursor-ew-resize hover:bg-[#E88D6E] grid place-items-center transition-transform hover:scale-105"
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="#141311" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M6 4 2 8l4 4" />
              <path d="m10 4 4 4-4 4" />
            </svg>
          </button>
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

        {/* Corner hint overlays (hidden in distraction-free Full View mode) */}
        {!zenMode && beforeSrc && !afterSrc && (
          <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
            F full view · Z loupe · Drag image to pan · Ctrl+scroll / double-click zoom at cursor
          </span>
        )}
        {blinkBefore && beforeSrc && afterSrc && (
          <div className="pointer-events-none absolute top-2.5 left-1/2 -translate-x-1/2 z-30 px-2.5 py-1 rounded-full bg-[#141311]/92 border border-[#ECEAE4]/45 text-[10px] font-mono text-[#ECEAE4] shadow-lg flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-[#ECEAE4]" />
            Original (release Space / B to return to After)
          </div>
        )}

        {diffMode && beforeSrc && afterSrc && !zenMode && (
          <div className="absolute bottom-2.5 left-2.5 z-20 flex flex-wrap items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#141311]/92 border border-[#34302A] shadow-xl backdrop-blur-sm">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#D4A853] font-semibold">
              Diff
            </span>
            <div className="flex items-center gap-1">
              {DIFF_GAIN_OPTIONS.map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => setDiffGain(g)}
                  className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono border cursor-pointer transition-colors ${
                    diffGain === g
                      ? 'bg-[#D97757]/20 border-[#D97757]/60 text-[#E58A6B]'
                      : 'bg-[#1D1B18] border-[#2F2C27] text-[#A6A29A] hover:text-[#ECEAE4]'
                  }`}
                >
                  {g}x
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1.5 pl-1 border-l border-[#2A2722]">
              <span className="text-[9px] font-mono text-[#7C776E]">Same</span>
              <span
                className="w-16 h-2 rounded-full border border-[#2F2C27]"
                style={{
                  background: 'linear-gradient(90deg, #101218 0%, #2B4C7E 25%, #D4A853 55%, #E0714A 80%, #FFF3D6 100%)',
                }}
              />
              <span className="text-[9px] font-mono text-[#E0B96B]">High</span>
            </div>
            {diffStats && (
              <span className="text-[9.5px] font-mono text-[#ECEAE4] pl-1 border-l border-[#2A2722]">
                avg Δ {diffStats.avgDelta.toFixed(1)} · <span className="text-[#D97757]">{diffStats.changedPct}% changed</span>
              </span>
            )}
          </div>
        )}

        {beforeSrc && afterSrc && !sideBySide && !diffMode && !zenMode && (
          <>
            <span className="pointer-events-none absolute top-2.5 left-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#312F2B] text-[10px] font-mono text-[#ECEAE4]">
              Before
            </span>
            <span className="pointer-events-none absolute top-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/90 border border-[#D97757]/50 text-[10px] font-mono text-[#D97757]">
              After · {scaleLabel}
            </span>
            <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
              Hold Space/B blink · D diff · F full · Z loupe · Drag to pan
            </span>
          </>
        )}
        {beforeSrc && afterSrc && sideBySide && !diffMode && !zenMode && (
          <span className="pointer-events-none absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-[#141311]/85 border border-[#2A2824] text-[10px] font-mono text-[#6E6A63]">
            Hold Space/B blink · D diff · F full · Z loupe · Synced zoom & pan
          </span>
        )}
      </div>
    </div>
  );
}
