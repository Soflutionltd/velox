<script lang="ts">
  import {
    defaultConfig,
    getServerLogs,
    getServerStatus,
    openServer,
    restartServer,
    startServer,
    stopServer,
    type ServerConfig,
    type ServerStatus
  } from './lib/velox';

  const configStorageKey = 'velox.desktop.config';

  function loadConfig(): ServerConfig {
    try {
      const saved = localStorage.getItem(configStorageKey);
      if (!saved) {
        return { ...defaultConfig };
      }
      return { ...defaultConfig, ...JSON.parse(saved) };
    } catch {
      return { ...defaultConfig };
    }
  }

  let config = $state<ServerConfig>(loadConfig());
  let status = $state<ServerStatus>({
    state: 'stopped',
    pid: null,
    port: defaultConfig.port,
    modelDir: defaultConfig.modelDir,
    uptimeSeconds: null,
    lastError: null
  });
  let logs = $state<string[]>([]);
  let isBusy = $state(false);
  let notice = $state<string | null>(null);

  const isRunning = $derived(status.state === 'running');
  const statusLabel = $derived(
    status.state === 'running' ? 'Running' : status.state === 'error' ? 'Error' : 'Stopped'
  );
  const uptime = $derived(
    status.uptimeSeconds === null ? '—' : `${Math.floor(status.uptimeSeconds / 60)}m ${status.uptimeSeconds % 60}s`
  );

  $effect(() => {
    void refresh();
    const interval = window.setInterval(() => {
      void refresh(false);
    }, 1500);

    return () => {
      window.clearInterval(interval);
    };
  });

  $effect(() => {
    localStorage.setItem(configStorageKey, JSON.stringify(config));
  });

  async function refresh(showNotice = false) {
    try {
      status = await getServerStatus();
      logs = await getServerLogs();
      if (showNotice) {
        notice = 'Status refreshed';
      }
    } catch (error) {
      notice = error instanceof Error ? error.message : String(error);
    }
  }

  async function runAction(action: () => Promise<ServerStatus>, message: string) {
    isBusy = true;
    notice = null;
    try {
      status = await action();
      logs = await getServerLogs();
      notice = message;
    } catch (error) {
      notice = error instanceof Error ? error.message : String(error);
      await refresh(false);
    } finally {
      isBusy = false;
    }
  }
</script>

<main class="shell">
  <section class="hero" aria-labelledby="title">
    <div class="hero-copy">
      <div class="eyebrow">
        <span class="pulse" class:online={isRunning}></span>
        Velox Desktop
      </div>
      <h1 id="title">Rust-native serving, one click away.</h1>
      <p>
        Start, stop and monitor the local Velox server without touching a terminal.
        Built for macOS menu bar, Windows tray and Linux desktop environments.
      </p>
    </div>

    <div class="status-card" aria-live="polite">
      <div>
        <span class="label">Server status</span>
        <strong class:running={isRunning}>{statusLabel}</strong>
      </div>
      <div class="metric-grid">
        <div>
          <span>Port</span>
          <b>{status.port}</b>
        </div>
        <div>
          <span>PID</span>
          <b>{status.pid ?? '—'}</b>
        </div>
        <div>
          <span>Uptime</span>
          <b>{uptime}</b>
        </div>
      </div>
    </div>
  </section>

  <section class="control-grid">
    <article class="panel command-panel">
      <div class="panel-heading">
        <span class="label">Controls</span>
        <h2>Local server</h2>
      </div>

      <div class="actions">
        <button class="primary" disabled={isBusy || isRunning} onclick={() => runAction(() => startServer(config), 'Velox server started')}>
          Start
        </button>
        <button disabled={isBusy || !isRunning} onclick={() => runAction(stopServer, 'Velox server stopped')}>
          Stop
        </button>
        <button disabled={isBusy} onclick={() => runAction(() => restartServer(config), 'Velox server restarted')}>
          Restart
        </button>
        <button disabled={!isRunning} onclick={() => openServer(config.port)}>
          Open API
        </button>
      </div>

      {#if notice}
        <p class="notice">{notice}</p>
      {/if}
      {#if status.lastError}
        <p class="error">{status.lastError}</p>
      {/if}
    </article>

    <article class="panel settings-panel">
      <div class="panel-heading">
        <span class="label">Settings</span>
        <h2>Runtime</h2>
      </div>

      <label>
        <span>Model directory</span>
        <input bind:value={config.modelDir} spellcheck="false" />
      </label>

      <div class="field-row">
        <label>
          <span>Port</span>
          <input type="number" min="1024" max="65535" bind:value={config.port} />
        </label>
        <label>
          <span>Max concurrent</span>
          <input type="number" min="1" max="64" bind:value={config.maxConcurrent} />
        </label>
      </div>

      <label class="toggle">
        <input type="checkbox" bind:checked={config.stopOnQuit} />
        <span>Stop server when Velox Desktop quits</span>
      </label>
    </article>
  </section>

  <section class="panel log-panel">
    <div class="panel-heading">
      <span class="label">Logs</span>
      <h2>Process output</h2>
    </div>
    <pre>{logs.length ? logs.join('\n') : 'No logs yet.'}</pre>
  </section>
</main>
