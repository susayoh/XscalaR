import React, { useEffect, useMemo, useRef, useState } from 'react';
import { clampCropRect, formatDuration } from '../lib/engine';
import type { CropPreviewVariant, ImageStat, Settings } from '../lib/engine';
import {
  clampCodeformerFidelity,
  clampFaceStrength,
  FACE_RESTORE_MODELS,
} from '../lib/face-restore';
import type { FaceRestoreModelId } from '../lib/face-restore';
import { NCNN_MODELS, ONNX_MODELS } from '../lib/models';
import type { CropPreviewProgressEvent } from '../vite-env';

interface VariantResult {
  status: 'idle' | 'running' | 'done' | 'error' | 'cancelled';
  dataUrl?: string;
  elapsedMs?: number;
  provider?: string;
  width?: number;
  height?: number;
  error?: string;
}

interface CropPreviewModalProps {
  inputPath: string;
  imageSrc: string;
  imageStat?: ImageStat;
  settings: Settings;
  installedNcnnIds: string[] | null;
  queueRunning: boolean;
  onApplyVariant: (variant: CropPreviewVariant, scope: 'item' | 'global') => void;
  onClose: () => void;
}

const CROP_SIZE = 256;

const btnCls =
  'inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const primaryBtnCls =
  'inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#D97757] hover:bg-[#E28769] border border-[#D97757] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const fieldCls =
  'w-full px-2 py-1 text-[11px] font-mono text-[#ECEAE4] bg-[#141311] border border-[#2A2824] rounded-md';

function makeId(): string {
  return `v-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
}

function basename(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

export function CropPreviewModal({
  inputPath,
  imageSrc,
  imageStat,
  settings,
  installedNcnnIds,
  queueRunning,
  onApplyVariant,
  onClose,
}: CropPreviewModalProps) {
  const imgW = imageStat?.width || 1024;
  const imgH = imageStat?.height || 1024;

  const visibleNcnnModels = useMemo(() => {
    if (installedNcnnIds === null) return NCNN_MODELS;
    return NCNN_MODELS.filter((m) => installedNcnnIds.includes(m.id));
  }, [installedNcnnIds]);

  const defaultAltModel = useMemo(() => {
    const candidates = [
      '4xPurePhoto-RealPLSKR',
      '4x-UltraSharpV2_Lite',
      ...visibleNcnnModels.map((m) => m.id),
    ];
    return candidates.find((id) => id !== settings.model) || settings.model;
  }, [settings.model, visibleNcnnModels]);

  const [cropOrigin, setCropOrigin] = useState(() => {
    const r = clampCropRect(imgW / 2 - CROP_SIZE / 2, imgH / 2 - CROP_SIZE / 2, CROP_SIZE, imgW, imgH);
    return { x: r.left, y: r.top };
  });
  const [variants, setVariants] = useState<CropPreviewVariant[]>(() => [
    {
      id: makeId(),
      label: 'A',
      model: settings.model,
      faceRestore: false,
      faceRestoreModel: settings.faceRestoreModel,
      faceRestoreStrength: settings.faceRestoreStrength,
      codeformerFidelity: settings.codeformerFidelity,
    },
    {
      id: makeId(),
      label: 'B',
      model: defaultAltModel,
      faceRestore: settings.faceRestore,
      faceRestoreModel: settings.faceRestoreModel,
      faceRestoreStrength: settings.faceRestoreStrength,
      codeformerFidelity: settings.codeformerFidelity,
    },
  ]);

  const [results, setResults] = useState<Record<string, VariantResult>>({});
  const [cropDataUrl, setCropDataUrl] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [zoom, setZoom] = useState<'fit' | 1 | 2 | 4>('fit');
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showInput, setShowInput] = useState(false);
  const [imgNatural, setImgNatural] = useState<{ w: number; h: number }>({ w: imgW, h: imgH });

  const panDragRef = useRef<{ startX: number; startY: number; px: number; py: number } | null>(null);
  const pickerRef = useRef<HTMLDivElement>(null);
  const hasMovedCropRef = useRef(false);

  const clampedRect = clampCropRect(cropOrigin.x, cropOrigin.y, CROP_SIZE, imgNatural.w, imgNatural.h);

  useEffect(() => {
    const b = window.xscalar;
    if (!b?.onCropPreviewProgress) return;
    const off = b.onCropPreviewProgress((ev: CropPreviewProgressEvent) => {
      if (ev.stage === 'crop-ready') {
        if (ev.cropDataUrl) setCropDataUrl(ev.cropDataUrl);
      } else if (ev.stage === 'variant' && ev.variantId) {
        setResults((prev) => ({
          ...prev,
          [ev.variantId!]: {
            status: ev.status || 'idle',
            dataUrl: ev.dataUrl,
            elapsedMs: ev.elapsedMs,
            provider: ev.provider,
            width: ev.width,
            height: ev.height,
            error: ev.error,
          },
        }));
      } else if (ev.stage === 'done') {
        setRunning(false);
      }
    });
    return off;
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        if (running) {
          void window.xscalar?.cancelCropPreview?.();
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onClose, running]);

  const updateCropFromPointer = (clientX: number, clientY: number) => {
    const el = pickerRef.current;
    if (!el) return;
    hasMovedCropRef.current = true;
    const rect = el.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const v = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const next = clampCropRect(
      u * imgNatural.w - CROP_SIZE / 2,
      v * imgNatural.h - CROP_SIZE / 2,
      CROP_SIZE,
      imgNatural.w,
      imgNatural.h,
    );
    setCropOrigin({ x: next.left, y: next.top });
  };

  const runPreview = async () => {
    const b = window.xscalar;
    if (!b?.runCropPreview) {
      setErrorMsg('Crop preview IPC unavailable.');
      return;
    }
    setErrorMsg(null);
    setRunning(true);
    setResults(
      Object.fromEntries(variants.map((v) => [v.id, { status: 'idle' as const }])),
    );
    try {
      await b.runCropPreview({
        inputPath,
        cropX: clampedRect.left,
        cropY: clampedRect.top,
        cropSize: CROP_SIZE,
        variants,
        settings,
      });
    } catch (err) {
      setRunning(false);
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const updateVariant = (id: string, patch: Partial<CropPreviewVariant>) => {
    setVariants((prev) => prev.map((v) => (v.id === id ? { ...v, ...patch } : v)));
  };

  const addVariant = () => {
    if (variants.length >= 4) return;
    const labels = ['A', 'B', 'C', 'D'];
    setVariants((prev) => [
      ...prev,
      {
        id: makeId(),
        label: labels[prev.length] || `${prev.length + 1}`,
        model: settings.model,
        faceRestore: !prev[prev.length - 1]?.faceRestore,
        faceRestoreModel: settings.faceRestoreModel,
        faceRestoreStrength: settings.faceRestoreStrength,
        codeformerFidelity: settings.codeformerFidelity,
      },
    ]);
  };

  const removeVariant = (id: string) => {
    if (variants.length <= 2) return;
    setVariants((prev) => prev.filter((v) => v.id !== id));
    setResults((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const beginPan = (e: React.PointerEvent) => {
    if (zoom === 'fit' || e.button !== 0) return;
    e.preventDefault();
    panDragRef.current = { startX: e.clientX, startY: e.clientY, px: pan.x, py: pan.y };
    const onMove = (ev: PointerEvent) => {
      if (!panDragRef.current) return;
      setPan({
        x: panDragRef.current.px + (ev.clientX - panDragRef.current.startX),
        y: panDragRef.current.py + (ev.clientY - panDragRef.current.startY),
      });
    };
    const onUp = () => {
      panDragRef.current = null;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const totalPanes = variants.length + (showInput && cropDataUrl ? 1 : 0);
  const gridCols = totalPanes <= 2 ? 'grid-cols-2' : totalPanes === 3 ? 'grid-cols-3' : 'grid-cols-2 xl:grid-cols-4';

  const boxStyle: React.CSSProperties = {
    left: `${(clampedRect.left / Math.max(1, imgNatural.w)) * 100}%`,
    top: `${(clampedRect.top / Math.max(1, imgNatural.h)) * 100}%`,
    width: `${(clampedRect.width / Math.max(1, imgNatural.w)) * 100}%`,
    height: `${(clampedRect.height / Math.max(1, imgNatural.h)) * 100}%`,
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-[2px] flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget && !running) onClose();
      }}
    >
      <div className="w-full max-w-[1320px] h-[90vh] flex flex-col bg-[#1A1917] border border-[#312F2B] rounded-xl shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center gap-3 px-4 py-3 bg-[#141311] border-b border-[#2A2824] shrink-0">
          <div>
            <h2 className="text-base font-serif-editorial font-semibold text-[#ECEAE4]">
              Fast Crop A/B Preview
            </h2>
            <p className="text-[10px] font-mono text-[#A6A29A] truncate max-w-[420px]" title={inputPath}>
              {basename(inputPath)} · {clampedRect.width}×{clampedRect.height} crop at ({clampedRect.left}, {clampedRect.top})
            </p>
          </div>

          <div className="flex-1" />

          <div className="flex items-center gap-1 mr-2">
            {(['fit', 1, 2, 4] as const).map((z) => (
              <button
                key={String(z)}
                onClick={() => {
                  setZoom(z);
                  if (z === 'fit') setPan({ x: 0, y: 0 });
                }}
                className={`px-2 py-1 rounded text-[10px] font-mono border cursor-pointer ${
                  zoom === z
                    ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]'
                    : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
                }`}
              >
                {z === 'fit' ? 'Fit' : `${z * 100}%`}
              </button>
            ))}
            <button
              onClick={() => setShowInput((v) => !v)}
              disabled={!cropDataUrl}
              className={`ml-1 px-2 py-1 rounded text-[10px] font-mono border cursor-pointer disabled:opacity-40 ${
                showInput
                  ? 'bg-[#D4A853]/15 border-[#D4A853]/60 text-[#D4A853]'
                  : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A] hover:text-[#ECEAE4]'
              }`}
            >
              Show Input
            </button>
          </div>

          {running ? (
            <button className={btnCls} onClick={() => void window.xscalar?.cancelCropPreview?.()}>
              Cancel
            </button>
          ) : (
            <button
              className={primaryBtnCls}
              disabled={queueRunning}
              title={queueRunning ? 'Wait for active queue run to finish' : 'Run all variants sequentially on this 256×256 crop'}
              onClick={() => void runPreview()}
            >
              Run A/B Preview ({variants.length})
            </button>
          )}
          <button className={btnCls} disabled={running} onClick={onClose}>
            Close
          </button>
        </div>

        {errorMsg && (
          <div className="px-4 py-1.5 bg-rose-500/15 border-b border-rose-500/40 text-[11px] font-mono text-rose-300 shrink-0">
            {errorMsg}
          </div>
        )}

        {/* Body */}
        <div className="flex-1 flex min-h-0">
          {/* Left crop picker + variant controls */}
          <div className="w-[300px] shrink-0 bg-[#141311] border-r border-[#2A2824] flex flex-col min-h-0 overflow-y-auto p-3 space-y-3">
            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold">
                  1. Pick 256×256 Region
                </span>
                <div className="flex gap-1">
                  <button
                    className="text-[9px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer"
                    onClick={() => {
                      hasMovedCropRef.current = true;
                      const r = clampCropRect(imgNatural.w / 2 - CROP_SIZE / 2, imgNatural.h * 0.25 - CROP_SIZE / 2, CROP_SIZE, imgNatural.w, imgNatural.h);
                      setCropOrigin({ x: r.left, y: r.top });
                    }}
                  >
                    top
                  </button>
                  <button
                    className="text-[9px] font-mono text-[#A6A29A] hover:text-[#ECEAE4] cursor-pointer"
                    onClick={() => {
                      hasMovedCropRef.current = true;
                      const r = clampCropRect(imgNatural.w / 2 - CROP_SIZE / 2, imgNatural.h / 2 - CROP_SIZE / 2, CROP_SIZE, imgNatural.w, imgNatural.h);
                      setCropOrigin({ x: r.left, y: r.top });
                    }}
                  >
                    center
                  </button>
                </div>
              </div>
              <div
                ref={pickerRef}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  updateCropFromPointer(e.clientX, e.clientY);
                  const onMove = (ev: PointerEvent) => updateCropFromPointer(ev.clientX, ev.clientY);
                  const onUp = () => {
                    window.removeEventListener('pointermove', onMove);
                    window.removeEventListener('pointerup', onUp);
                  };
                  window.addEventListener('pointermove', onMove);
                  window.addEventListener('pointerup', onUp);
                }}
                className="relative rounded border border-[#2A2824] bg-[#0F0E0D] overflow-hidden cursor-crosshair select-none"
              >
                <img
                  src={imageSrc}
                  draggable={false}
                  onLoad={(e) => {
                    const im = e.currentTarget;
                    if (im.naturalWidth > 0 && im.naturalHeight > 0) {
                      setImgNatural({ w: im.naturalWidth, h: im.naturalHeight });
                      if (!hasMovedCropRef.current) {
                        const r = clampCropRect(
                          im.naturalWidth / 2 - CROP_SIZE / 2,
                          im.naturalHeight / 2 - CROP_SIZE / 2,
                          CROP_SIZE,
                          im.naturalWidth,
                          im.naturalHeight,
                        );
                        setCropOrigin({ x: r.left, y: r.top });
                      }
                    }
                  }}
                  className="w-full max-h-[200px] object-contain block pointer-events-none"
                />
                <div
                  style={boxStyle}
                  className="absolute border-2 border-[#D97757] bg-[#D97757]/15 shadow-[0_0_0_1px_rgba(0,0,0,0.65)] pointer-events-none"
                />
              </div>
              <p className="text-[9.5px] font-mono text-[#6E6A63] mt-1">
                Click or drag on the image to move the crop box.
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold">
                  2. Variants ({variants.length}/4)
                </span>
                <button
                  className="text-[10px] font-mono text-[#D97757] hover:underline disabled:opacity-30 cursor-pointer"
                  disabled={variants.length >= 4 || running}
                  onClick={addVariant}
                >
                  + Add variant
                </button>
              </div>

              {variants.map((v, idx) => (
                <div key={v.id} className="p-2 rounded-md border border-[#2A2824] bg-[#181715] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-mono font-semibold text-[#ECEAE4]">
                      Variant {String.fromCharCode(65 + idx)}
                    </span>
                    {variants.length > 2 && (
                      <button
                        disabled={running}
                        onClick={() => removeVariant(v.id)}
                        className="text-[10px] text-[#6E6A63] hover:text-rose-300 cursor-pointer disabled:opacity-40"
                      >
                        remove
                      </button>
                    )}
                  </div>
                  <select
                    disabled={running}
                    className={fieldCls}
                    value={v.model}
                    onChange={(e) => updateVariant(v.id, { model: e.target.value })}
                  >
                    <optgroup label="ONNX (DirectML / CPU)">
                      {ONNX_MODELS.map((m) => (
                        <option key={m.id} value={m.id}>
                          [ONNX] {m.displayName}
                        </option>
                      ))}
                      {(settings.customOnnxModels || []).map((m) => (
                        <option key={m.id} value={m.id}>
                          [ONNX Custom] {m.displayName}
                        </option>
                      ))}
                    </optgroup>
                    <optgroup label="NCNN / Vulkan">
                      {NCNN_MODELS.filter((m) => installedNcnnIds === null || installedNcnnIds.includes(m.id) || m.id === v.model).map((m) => {
                        const missing = installedNcnnIds !== null && !installedNcnnIds.includes(m.id);
                        return (
                          <option key={m.id} value={m.id} disabled={missing}>
                            [NCNN] {m.displayName}{missing ? ' (not installed)' : ''}
                          </option>
                        );
                      })}
                    </optgroup>
                  </select>

                  <label className="flex items-center gap-1.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      disabled={running}
                      checked={v.faceRestore}
                      onChange={(e) => updateVariant(v.id, { faceRestore: e.target.checked })}
                      className="accent-[#D97757] w-3 h-3"
                    />
                    <span className="text-[10px] text-[#A6A29A]">Face & Eye Restore</span>
                  </label>
                  {v.faceRestore && (
                    <div className="space-y-1 pl-4">
                      <select
                        disabled={running}
                        className={fieldCls}
                        value={v.faceRestoreModel}
                        onChange={(e) => updateVariant(v.id, { faceRestoreModel: e.target.value as FaceRestoreModelId })}
                      >
                        {FACE_RESTORE_MODELS.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.displayName}
                          </option>
                        ))}
                      </select>
                      <div className="flex items-center gap-2 text-[9.5px] font-mono text-[#A6A29A]">
                        <span>str</span>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          disabled={running}
                          value={Math.round(clampFaceStrength(v.faceRestoreStrength) * 100)}
                          onChange={(e) => updateVariant(v.id, { faceRestoreStrength: Number(e.target.value) / 100 })}
                          className="flex-1 accent-[#D97757]"
                        />
                        <span className="w-7 text-right">{Math.round(clampFaceStrength(v.faceRestoreStrength) * 100)}%</span>
                      </div>
                      {v.faceRestoreModel === 'codeformer' && (
                        <div className="flex items-center gap-2 text-[9.5px] font-mono text-[#A6A29A]">
                          <span>fid</span>
                          <input
                            type="range"
                            min={0}
                            max={100}
                            step={5}
                            disabled={running}
                            value={Math.round(clampCodeformerFidelity(v.codeformerFidelity) * 100)}
                            onChange={(e) => updateVariant(v.id, { codeformerFidelity: Number(e.target.value) / 100 })}
                            className="flex-1 accent-[#D97757]"
                          />
                          <span className="w-7 text-right">{clampCodeformerFidelity(v.codeformerFidelity).toFixed(2)}</span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Right comparison grid */}
          <div className="flex-1 min-w-0 min-h-0 p-3 bg-[#0F0E0D] overflow-hidden flex flex-col">
            <div className={`flex-1 grid ${gridCols} gap-2.5 min-h-0`}>
              {showInput && cropDataUrl && (
                <div className="flex flex-col rounded-lg border border-[#D4A853]/40 bg-[#141311] overflow-hidden min-h-0">
                  <div className="px-2.5 py-1.5 bg-[#181715] border-b border-[#2A2824] flex items-center justify-between">
                    <span className="text-[10px] font-mono text-[#D4A853] font-semibold">Input Crop</span>
                    <span className="text-[9.5px] font-mono text-[#6E6A63]">{clampedRect.width}×{clampedRect.height}</span>
                  </div>
                  <div
                    onPointerDown={beginPan}
                    className={`flex-1 overflow-hidden flex items-center justify-center relative ${zoom !== 'fit' ? 'cursor-grab active:cursor-grabbing' : ''}`}
                  >
                    <img
                      src={cropDataUrl}
                      draggable={false}
                      style={{
                        transform: zoom === 'fit' ? undefined : `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
                        imageRendering: zoom !== 'fit' && zoom >= 2 ? 'pixelated' : 'auto',
                      }}
                      className={zoom === 'fit' ? 'max-w-full max-h-full object-contain' : 'max-w-none max-h-none'}
                    />
                  </div>
                </div>
              )}

              {variants.map((v, idx) => {
                const res = results[v.id];
                const letter = String.fromCharCode(65 + idx);
                return (
                  <div key={v.id} className="flex flex-col rounded-lg border border-[#2A2824] bg-[#141311] overflow-hidden min-h-0">
                    <div className="px-2.5 py-1.5 bg-[#181715] border-b border-[#2A2824] flex items-center justify-between gap-2 shrink-0">
                      <div className="min-w-0">
                        <div className="text-[10.5px] font-mono text-[#ECEAE4] truncate">
                          <span className="text-[#D97757] font-semibold mr-1">{letter}</span>
                          {v.model}
                          {v.faceRestore ? ` + ${v.faceRestoreModel}` : ''}
                        </div>
                        <div className="text-[9px] font-mono text-[#6E6A63]">
                          {res?.status === 'running'
                            ? 'Running…'
                            : res?.status === 'done'
                              ? `${res.provider || ''} · ${formatDuration((res.elapsedMs || 0) / 1000)}${res.width ? ` · ${res.width}×${res.height}` : ''}`
                              : res?.status === 'error'
                                ? 'Failed'
                                : res?.status === 'cancelled'
                                  ? 'Cancelled'
                                  : 'Ready'}
                        </div>
                      </div>
                      {res?.status === 'done' && (
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            className="px-1.5 py-0.5 rounded bg-[#22211E] hover:bg-[#D97757]/20 border border-[#312F2B] hover:border-[#D97757]/60 text-[9.5px] font-mono text-[#ECEAE4] cursor-pointer"
                            onClick={() => {
                              onApplyVariant(v, 'item');
                              onClose();
                            }}
                            title="Apply to selected image"
                          >
                            Use
                          </button>
                          <button
                            className="px-1.5 py-0.5 rounded bg-[#22211E] hover:bg-[#D4A853]/20 border border-[#312F2B] hover:border-[#D4A853]/60 text-[9.5px] font-mono text-[#A6A29A] hover:text-[#D4A853] cursor-pointer"
                            onClick={() => {
                              onApplyVariant(v, 'global');
                              onClose();
                            }}
                            title="Apply as global default for all images"
                          >
                            All
                          </button>
                        </div>
                      )}
                    </div>

                    <div
                      onPointerDown={beginPan}
                      className={`flex-1 overflow-hidden flex items-center justify-center relative ${zoom !== 'fit' ? 'cursor-grab active:cursor-grabbing' : ''}`}
                    >
                      {res?.dataUrl ? (
                        <img
                          src={res.dataUrl}
                          draggable={false}
                          style={{
                            transform: zoom === 'fit' ? undefined : `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
                          }}
                          className={zoom === 'fit' ? 'max-w-full max-h-full object-contain' : 'max-w-none max-h-none'}
                        />
                      ) : res?.status === 'running' ? (
                        <span className="text-[11px] font-mono text-[#E5A93C] animate-pulse">Upscaling crop…</span>
                      ) : res?.status === 'error' ? (
                        <span className="text-[10px] font-mono text-rose-300 px-3 text-center break-words">
                          {res.error || 'Error'}
                        </span>
                      ) : (
                        <span className="text-[10px] font-mono text-[#6E6A63]">Click “Run A/B Preview”</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
