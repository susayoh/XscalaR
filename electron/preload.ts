import { contextBridge, ipcRenderer, webUtils } from 'electron';

function subscribe<T>(channel: string, cb: (payload: T) => void): () => void {
  const listener = (_event: Electron.IpcRendererEvent, payload: T) => cb(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

contextBridge.exposeInMainWorld('xscalar', {
  getSettings: () => ipcRenderer.invoke('settings:get'),
  setSettings: (s: unknown) => ipcRenderer.invoke('settings:set', s),
  detectEngine: () => ipcRenderer.invoke('engine:detect'),
  downloadEngine: () => ipcRenderer.invoke('engine:download'),
  cancelEngineDownload: () => ipcRenderer.invoke('engine:cancel-download'),
  listNcnnModels: (exePath?: string) => ipcRenderer.invoke('ncnn:list-models', exePath),
  listOnnxModels: () => ipcRenderer.invoke('onnx:list-models'),
  downloadOnnxModel: (modelId: string) => ipcRenderer.invoke('onnx:download-model', modelId),
  cancelOnnxDownload: () => ipcRenderer.invoke('onnx:cancel-download'),
  deleteOnnxModel: (modelId: string) => ipcRenderer.invoke('onnx:delete-model', modelId),
  pickCustomOnnx: () => ipcRenderer.invoke('onnx:pick-custom'),
  importCustomOnnx: (srcPath: string, scale: 2 | 3 | 4, displayName: string) =>
    ipcRenderer.invoke('onnx:import-custom', srcPath, scale, displayName),
  listFaceModels: () => ipcRenderer.invoke('face:list-models'),
  downloadFaceModel: (modelId: string) => ipcRenderer.invoke('face:download-model', modelId),
  cancelFaceDownload: () => ipcRenderer.invoke('face:cancel-download'),
  deleteFaceModel: (modelId: string) => ipcRenderer.invoke('face:delete-model', modelId),
  getQueue: () => ipcRenderer.invoke('queue:get'),
  setQueue: (jobs: unknown) => ipcRenderer.invoke('queue:set', jobs),
  getHistory: () => ipcRenderer.invoke('history:get'),
  addHistory: (e: unknown) => ipcRenderer.invoke('history:add', e),
  removeHistory: (target: { id?: string; index?: number }) => ipcRenderer.invoke('history:remove', target),
  clearHistory: () => ipcRenderer.invoke('history:clear'),
  pickExe: () => ipcRenderer.invoke('pick:exe'),
  pickFiles: () => ipcRenderer.invoke('pick:files'),
  pickFolder: () => ipcRenderer.invoke('pick:folder'),
  expand: (paths: string[]) => ipcRenderer.invoke('expand', paths),
  stat: (p: string) => ipcRenderer.invoke('stat', p),
  fileExists: (p: string) => ipcRenderer.invoke('file-exists', p),
  mediaUrl: (p: string) => ipcRenderer.invoke('media-url', p),
  dataUrl: (p: string) => ipcRenderer.invoke('dataurl', p),
  pasteImage: () => ipcRenderer.invoke('paste-image'),
  runQueue: (jobs: unknown, settings: unknown) => ipcRenderer.invoke('queue:run', jobs, settings),
  resumeJob: (job: unknown, settings: unknown) => ipcRenderer.invoke('job:resume', job, settings),
  cancelQueue: () => ipcRenderer.invoke('queue:cancel'),
  cancelJob: (jobId: string) => ipcRenderer.invoke('job:cancel', jobId),
  runCropPreview: (req: unknown) => ipcRenderer.invoke('preview:run-crop', req),
  cancelCropPreview: () => ipcRenderer.invoke('preview:cancel-crop'),
  openOutput: (p: string) => ipcRenderer.invoke('open-output', p),
  copy: (t: string) => ipcRenderer.invoke('copy', t),
  pathForFile: (f: File) => webUtils.getPathForFile(f),
  onLog: (cb: (line: string) => void) => subscribe<string>('log', cb),
  onJobStatus: (cb: (s: unknown) => void) => subscribe<unknown>('job-status', cb),
  onSettingsUpdated: (cb: (s: unknown) => void) => subscribe<unknown>('settings-updated', cb),
  onQueueDone: (cb: () => void) => subscribe<void>('queue-done', () => cb()),
  onEngineDownloadProgress: (cb: (p: unknown) => void) => subscribe<unknown>('engine-download-progress', cb),
  onOnnxDownloadProgress: (cb: (p: unknown) => void) => subscribe<unknown>('onnx-download-progress', cb),
  onFaceDownloadProgress: (cb: (p: unknown) => void) => subscribe<unknown>('face-download-progress', cb),
  onCropPreviewProgress: (cb: (p: unknown) => void) => subscribe<unknown>('crop-preview-progress', cb),
});
