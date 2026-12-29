import { contextBridge, ipcRenderer, webUtils } from 'electron';

contextBridge.exposeInMainWorld('xscalar', {
  getSettings: () => ipcRenderer.invoke('settings:get'),
  setSettings: (s: unknown) => ipcRenderer.invoke('settings:set', s),
  getHistory: () => ipcRenderer.invoke('history:get'),
  addHistory: (e: unknown) => ipcRenderer.invoke('history:add', e),
  pickExe: () => ipcRenderer.invoke('pick:exe'),
  pickFiles: () => ipcRenderer.invoke('pick:files'),
  pickFolder: () => ipcRenderer.invoke('pick:folder'),
  expand: (paths: string[]) => ipcRenderer.invoke('expand', paths),
  stat: (p: string) => ipcRenderer.invoke('stat', p),
  dataUrl: (p: string) => ipcRenderer.invoke('dataurl', p),
  pasteImage: () => ipcRenderer.invoke('paste-image'),
  runQueue: (jobs: unknown, settings: unknown) => ipcRenderer.invoke('queue:run', jobs, settings),
  cancelQueue: () => ipcRenderer.invoke('queue:cancel'),
  openOutput: (p: string) => ipcRenderer.invoke('open-output', p),
  copy: (t: string) => ipcRenderer.invoke('copy', t),
  pathForFile: (f: File) => webUtils.getPathForFile(f),
  onLog: (cb: (line: string) => void) => ipcRenderer.on('log', (_e, line) => cb(line)),
  onJobStatus: (cb: (s: unknown) => void) => ipcRenderer.on('job-status', (_e, s) => cb(s)),
  onQueueDone: (cb: () => void) => ipcRenderer.on('queue-done', () => cb()),
});
