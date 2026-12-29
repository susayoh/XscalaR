import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { DEFAULT_SETTINGS, formatBytes, Job, MODELS, outputPath, Settings } from './lib/engine';

interface Item extends Job { thumb?: string; inStat?: Stat; outStat?: Stat; outThumb?: string; }
interface Stat { bytes?: number; width?: number; height?: number; }
const bridge = () => window.xscalar;
const btn = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#ECEAE4] hover:text-white bg-[#22211E] hover:bg-[#2C2A26] border border-[#312F2B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed';
const label = 'text-[10px] font-mono uppercase tracking-wider text-[#D97757] font-semibold';
const field = 'w-full px-2 py-1.5 text-xs font-mono text-[#ECEAE4] bg-[#141311] border border-[#2A2824] rounded-md';
const statusColor: Record<string, string> = { queued: '#A6A29A', running: '#E5A93C', done: '#6B9E78', error: '#f43f5e', cancelled: '#6E6A63' };

export default function App() {
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [items, setItems] = useState<Item[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<unknown[]>([]);
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [sideBySide, setSideBySide] = useState(false);
  const settingsRef = useRef(settings); settingsRef.current = settings;
  const itemsRef = useRef(items); itemsRef.current = items;

  useEffect(() => {
    const b = bridge(); if (!b) { setLog(['Electron bridge unavailable — run via npm start, not browser.']); return; }
    void b.getSettings().then(setSettings);
    void b.getHistory().then(setHistory);
    b.onLog((line) => setLog((l) => [...l.slice(-300), line]));
    b.onJobStatus((s) => {
      setItems((prev) => prev.map((it) => it.id === s.id ? { ...it, status: s.status as Item['status'], error: s.error, outStat: s.outputStat || it.outStat } : it));
      if (s.status === 'done') {
        const it = itemsRef.current.find((x) => x.id === s.id);
        if (it) void b.dataUrl(it.output).then((u) => u && setItems((prev) => prev.map((x) => x.id === s.id ? { ...x, outThumb: u } : x)));
      }
    });
    b.onQueueDone(() => setRunning(false));
  }, []);

  const save = (s: Settings) => { setSettings(s); void bridge()?.setSettings(s); };

  const addPaths = useCallback(async (paths: string[]) => {
    const b = bridge(); if (!b || !paths.length) return;
    const expanded = await b.expand(paths);
    const fresh: Item[] = [];
    for (const input of expanded) {
      if (itemsRef.current.some((i) => i.input === input)) continue;
      const s = settingsRef.current;
      const item: Item = { id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`, input, output: outputPath(input, s.outputDir, s.format, s.scale), status: 'queued' };
      item.inStat = await b.stat(input);
      item.thumb = (await b.dataUrl(input)) || undefined;
      fresh.push(item);
    }
    if (fresh.length) { setItems((p) => [...p, ...fresh]); setSelected((cur) => cur || fresh[0].id); }
  }, []);

  const runAll = useCallback(async () => {
    const b = bridge(); if (!b) return;
    const s = settingsRef.current;
    if (!s.exePath) { setLog((l) => [...l, 'Set realesrgan-ncnn-vulkan.exe path first (right panel).']); return; }
    const jobs = itemsRef.current.filter((i) => i.status !== 'done').map((i) => ({ ...i, output: outputPath(i.input, s.outputDir, s.format, s.scale), status: 'queued' as const, error: undefined }));
    if (!jobs.length) return;
    setItems((p) => p.map((i) => jobs.find((j) => j.id === i.id) || i));
    setRunning(true);
    void b.addHistory({ at: new Date().toISOString(), count: jobs.length, model: s.model, scale: s.scale }).then(setHistory);
    await b.runQueue(jobs, s);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key.toLowerCase() === 'o') { e.preventDefault(); void bridge()?.pickFiles().then((p) => p && addPaths(p)); }
      if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); void runAll(); }
      if (e.key === 'Escape') void bridge()?.cancelQueue();
    };
    const onPaste = () => { void bridge()?.pasteImage().then((p) => p ? addPaths([p]) : undefined); };
    window.addEventListener('keydown', onKey); window.addEventListener('paste', onPaste);
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('paste', onPaste); };
  }, [addPaths, runAll]);

  const sel = useMemo(() => items.find((i) => i.id === selected) || items[0], [items, selected]);
  const doneCount = items.filter((i) => i.status === 'done').length;

  return (
    <div className="h-screen flex flex-col bg-[#1A1917] text-[#ECEAE4] overflow-hidden"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => { e.preventDefault(); const b = bridge(); if (b) void addPaths([...e.dataTransfer.files].map((f) => b.pathForFile(f))); }}>
      <header className="flex items-center gap-2 px-3 py-2 bg-[#141311] border-b border-[#2A2824] shrink-0">
        <span className="text-lg font-serif-editorial font-semibold tracking-tight">Xscala<span className="text-[#D97757]">R</span></span>
        <span className="px-2 py-0.5 rounded-full bg-[#D4A853]/15 border border-[#D4A853]/50 text-[10px] font-mono text-[#D4A853]">Real-ESRGAN · NCNN/Vulkan</span>
        <div className="flex-1" />
        <span className="text-[11px] font-mono text-[#A6A29A]">{doneCount}/{items.length} done</span>
        <button className={btn} onClick={() => void bridge()?.pickFiles().then((p) => p && addPaths(p))}>Open images</button>
        <button className={btn} onClick={() => void bridge()?.pickFolder().then((p) => p ? addPaths([p]) : undefined)}>Open folder</button>
        <button className={btn + ' !bg-[#D97757] hover:!bg-[#E28769] !border-[#D97757] text-white font-semibold'} disabled={running || !items.length} onClick={() => void runAll()}>Upscale All</button>
        <button className={btn} disabled={!running} onClick={() => void bridge()?.cancelQueue()}>Cancel</button>
        <button className={btn} disabled={!sel} onClick={() => sel && void bridge()?.openOutput(sel.status === 'done' ? sel.output : settings.outputDir || sel.input)}>Open Output</button>
      </header>

      <div className="flex-1 flex min-h-0">
        <aside className="w-64 shrink-0 bg-[#141311] border-r border-[#2A2824] flex flex-col min-h-0">
          <div className="px-3 py-2 flex items-center justify-between"><span className={label}>Queue</span>
            <button className="text-[10px] font-mono text-[#A6A29A] hover:text-rose-300" onClick={() => { setItems([]); setSelected(null); }}>clear</button></div>
          <div className="flex-1 overflow-y-auto px-2 pb-2 space-y-1.5">
            {!items.length && <p className="text-xs text-[#A6A29A] px-1 py-4">Drag images or folders here, paste (Ctrl+V), or Open images.</p>}
            {items.map((it) => (
              <button key={it.id} onClick={() => setSelected(it.id)}
                className={`w-full text-left flex gap-2 p-1.5 rounded-md border transition-colors ${sel?.id === it.id ? 'bg-[#2C2A26] border-[#D97757]/60' : 'bg-[#22211E] border-[#312F2B] hover:bg-[#2C2A26]'}`}>
                {it.thumb ? <img src={it.thumb} className="w-12 h-12 object-cover rounded" /> : <div className="w-12 h-12 rounded bg-[#141311]" />}
                <span className="min-w-0 flex-1">
                  <span className="block text-xs truncate">{it.input.split(/[\\/]/).pop()}</span>
                  <span className="block text-[10px] font-mono text-[#A6A29A]">{it.inStat?.width ? `${it.inStat.width}×${it.inStat.height}` : ''} {formatBytes(it.inStat?.bytes)}</span>
                  <span className="inline-flex items-center gap-1 text-[10px] font-mono" style={{ color: statusColor[it.status] }}>
                    <span className="w-1.5 h-1.5 rounded-full" style={{ background: statusColor[it.status] }} />{it.status}{it.error ? `: ${it.error.slice(0, 40)}` : ''}
                  </span>
                </span>
              </button>
            ))}
          </div>
          {!!history.length && <div className="border-t border-[#2A2824] px-3 py-2"><div className={label}>Recent</div>
            {(history as { at: string; count: number; model: string; scale: number }[]).slice(0, 5).map((h, i) => (
              <div key={i} className="text-[10px] font-mono text-[#A6A29A] truncate">{new Date(h.at).toLocaleString()} · {h.count}× {h.model} x{h.scale}</div>))}
          </div>}
        </aside>

        <main className="flex-1 flex flex-col min-w-0 min-h-0">
          <div className="flex items-center gap-2 px-3 py-1.5 border-b border-[#2A2824] bg-[#181715]">
            <span className={label}>Preview</span>
            <button className={btn} onClick={() => setSideBySide(!sideBySide)}>{sideBySide ? 'Slider' : 'Side by side'}</button>
            <button className={btn} onClick={() => setZoom(Math.max(0.25, zoom / 1.25))}>−</button>
            <span className="text-[11px] font-mono text-[#A6A29A]">{Math.round(zoom * 100)}%</span>
            <button className={btn} onClick={() => setZoom(Math.min(8, zoom * 1.25))}>+</button>
            {sel?.outStat?.width && <span className="text-[11px] font-mono text-[#6B9E78]">→ {sel.outStat.width}×{sel.outStat.height} {formatBytes(sel.outStat.bytes)}</span>}
            <div className="flex-1" />
            {sel?.status === 'done' && <>
              <button className={btn} onClick={() => void bridge()?.copy(sel.output)}>Copy output path</button>
              <button className={btn} onClick={() => void bridge()?.openOutput(sel.output)}>Show in Explorer</button></>}
          </div>
          <div className="flex-1 overflow-auto bg-[#141311] grid place-items-center p-4 min-h-0">
            {!sel?.thumb && <p className="text-sm text-[#A6A29A]">No image selected.</p>}
            {sel?.thumb && (sideBySide || !sel.outThumb ? (
              <div className="flex gap-3 items-start" style={{ transform: `scale(${zoom})` }}>
                <figure><img src={sel.thumb} className="max-h-[70vh] rounded border border-[#312F2B]" /><figcaption className="text-[10px] font-mono text-[#A6A29A] mt-1">before</figcaption></figure>
                {sel.outThumb && <figure><img src={sel.outThumb} className="max-h-[70vh] rounded border border-[#D97757]/50" /><figcaption className="text-[10px] font-mono text-[#D97757] mt-1">after x{settings.scale}</figcaption></figure>}
              </div>
            ) : (
              <div className="relative select-none" style={{ transform: `scale(${zoom})` }}>
                <img src={sel.outThumb} className="max-h-[70vh] rounded border border-[#312F2B]" draggable={false} />
                <img src={sel.thumb} className="absolute inset-0 w-full h-full object-cover rounded" draggable={false}
                  style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }} />
                <div className="absolute top-0 bottom-0 w-0.5 bg-[#D97757]" style={{ left: `${split}%` }} />
                <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))}
                  className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize" />
              </div>
            ))}
          </div>
          <div className="h-28 shrink-0 border-t border-[#2A2824] bg-[#141311] overflow-y-auto px-3 py-1.5">
            {log.slice(-60).map((l, i) => <div key={i} className="text-[10px] font-mono text-[#A6A29A] whitespace-pre-wrap break-all">{l}</div>)}
          </div>
        </main>

        <aside className="w-60 shrink-0 bg-[#141311] border-l border-[#2A2824] overflow-y-auto p-3 space-y-4">
          <div><div className={label}>Engine exe</div>
            <div className="text-[10px] font-mono text-[#A6A29A] break-all my-1">{settings.exePath || 'not set — pick realesrgan-ncnn-vulkan.exe'}</div>
            <button className={btn} onClick={() => void bridge()?.pickExe().then((p) => p && save({ ...settings, exePath: p }))}>Select exe…</button></div>
          <div><div className={label}>Model</div>
            <select className={field} value={settings.model} onChange={(e) => save({ ...settings, model: e.target.value as Settings['model'] })}>
              {MODELS.map((m) => <option key={m}>{m}</option>)}</select></div>
          <div><div className={label}>Scale</div>
            <div className="flex gap-1 mt-1">{([2, 3, 4] as const).map((s) => (
              <button key={s} onClick={() => save({ ...settings, scale: s })}
                className={`px-2.5 py-1 rounded-md text-[11px] font-mono border ${settings.scale === s ? 'bg-[#D97757]/15 border-[#D97757]/60 text-[#D97757]' : 'bg-[#22211E] border-[#312F2B] text-[#A6A29A]'}`}>{s}x</button>))}</div></div>
          <div><div className={label}>Format</div>
            <select className={field} value={settings.format} onChange={(e) => save({ ...settings, format: e.target.value as Settings['format'] })}>
              <option>png</option><option>jpg</option><option>webp</option></select></div>
          <div><div className={label}>Tile size (0 = auto)</div>
            <input type="number" min={0} step={32} className={field} value={settings.tileSize}
              onChange={(e) => save({ ...settings, tileSize: Math.max(0, Number(e.target.value) || 0) })} />
            <p className="text-[10px] text-[#6E6A63] mt-1">Lower (128–256) if GPU VRAM is tight.</p></div>
          <div><div className={label}>Output folder</div>
            <div className="text-[10px] font-mono text-[#A6A29A] break-all my-1">{settings.outputDir || 'same folder as input'}</div>
            <div className="flex gap-1"><button className={btn} onClick={() => void bridge()?.pickFolder().then((p) => p && save({ ...settings, outputDir: p }))}>Select…</button>
            <button className={btn} onClick={() => save({ ...settings, outputDir: '' })}>Reset</button></div></div>
          <div className="text-[10px] font-mono text-[#6E6A63] space-y-0.5">
            <div>Ctrl+O open · Ctrl+Enter upscale</div><div>Esc cancel · Ctrl+V paste image</div>
          </div>
        </aside>
      </div>
    </div>
  );
}
