import { invoke } from '@tauri-apps/api/core';

export type ServerState = 'running' | 'stopped' | 'error';

export type ServerConfig = {
  modelDir: string;
  port: number;
  maxConcurrent: number;
  stopOnQuit: boolean;
};

export type ServerStatus = {
  state: ServerState;
  pid: number | null;
  port: number;
  modelDir: string;
  uptimeSeconds: number | null;
  lastError: string | null;
};

export const defaultConfig: ServerConfig = {
  modelDir: '~/.velox/models/Qwen3-0.6B-4bit',
  port: 8000,
  maxConcurrent: 8,
  stopOnQuit: true
};

export function getServerStatus(): Promise<ServerStatus> {
  return invoke<ServerStatus>('get_server_status');
}

export function startServer(config: ServerConfig): Promise<ServerStatus> {
  return invoke<ServerStatus>('start_server', { config });
}

export function stopServer(): Promise<ServerStatus> {
  return invoke<ServerStatus>('stop_server');
}

export function restartServer(config: ServerConfig): Promise<ServerStatus> {
  return invoke<ServerStatus>('restart_server', { config });
}

export function getServerLogs(): Promise<string[]> {
  return invoke<string[]>('get_server_logs');
}

export function openServer(port: number): Promise<void> {
  return invoke<void>('open_server', { port });
}
