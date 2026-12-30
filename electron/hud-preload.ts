import { contextBridge, ipcRenderer } from 'electron';

contextBridge.exposeInMainWorld('xscalarHud', {
  restore: () => ipcRenderer.invoke('hud:restore'),
  togglePause: () => ipcRenderer.invoke('hud:toggle-pause'),
  cancel: () => ipcRenderer.invoke('hud:cancel'),
  dismiss: () => ipcRenderer.invoke('hud:dismiss'),
  onUpdate: (cb: (state: unknown) => void) => {
    const listener = (_e: Electron.IpcRendererEvent, state: unknown) => cb(state);
    ipcRenderer.on('hud:update', listener);
    return () => ipcRenderer.removeListener('hud:update', listener);
  },
});
