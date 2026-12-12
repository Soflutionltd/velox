import { renderMarkdown } from "./markdown.js";
import { showUpdate, showUpdateProgress } from "./update.js";

const icons = {
  sidebar: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>`,
  newChat: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`,
  search: `<svg width="13.5" height="13.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>`,
  plus: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>`,
  folder: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/></svg>`,
  settings: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/></svg>`,
  diff: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v14"/><path d="M5 10h14"/><path d="M5 21h14"/></svg>`,
  arrowUp: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>`,
  stop: `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`,
  chevron: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 18 6-6-6-6"/></svg>`,
  close: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>`,
  edit: `<svg width="12.5" height="12.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg>`,
  trash: `<svg width="12.5" height="12.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/></svg>`,
  laptop: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M2 20h20"/></svg>`,
  cpu: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>`,
  plug: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22v-5"/><path d="M9 8V2M15 8V2"/><path d="M18 8v5a6 6 0 0 1-12 0V8Z"/></svg>`,
  link: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>`,
  sliders: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="6" x2="20" y2="6"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="18" x2="20" y2="18"/><circle cx="9" cy="6" r="2" fill="currentColor"/><circle cx="15" cy="12" r="2" fill="currentColor"/><circle cx="11" cy="18" r="2" fill="currentColor"/></svg>`,
  globe: `<svg width="13.5" height="13.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M3.6 9h16.8M3.6 15h16.8"/><path d="M12 3a13.5 13.5 0 0 0 0 18M12 3a13.5 13.5 0 0 1 0 18"/></svg>`,
};

const dict = {
  fr: {
    newChat: "Nouvelle discussion",
    search: "Rechercher…",
    projects: "Projets",
    recent: "Discussions",
    settings: "Paramètres",
    model: "Modèle",
    folder: "Ouvrir un dossier",
    diffs: "Diffs",
    placeholder: "Écrire un message…",
    queuedNote: "En attente. Part dès que Velox a fini.",
    sendNow: "Envoyer maintenant (coupe la réponse en cours)",
    cancelQueued: "Retirer ce message",
    emptyTitle: "Comment puis-je vous aider ?",
    emptySub: "Tout tourne en local sur votre machine. Choisissez un dossier en haut pour travailler sur vos fichiers.",
    emptyOffline: "Aucun moteur local actif. Ouvrez Paramètres pour démarrer un moteur.",
    reasoning: "Raisonnement",
    toolKinds: {
      read_url: ["page lue", "pages lues"],
      web_search: ["recherche web", "recherches web"],
      read_file: ["fichier lu", "fichiers lus"],
      list_files: ["dossier parcouru", "dossiers parcourus"],
      search_files: ["recherche dans les fichiers", "recherches dans les fichiers"],
      edit: ["fichier modifié", "fichiers modifiés"],
      run_shell: ["commande", "commandes"],
      run_sql: ["requête", "requêtes"],
      other: ["outil", "outils"],
    },
    toolFailed: "échec",
    dropHere: "Déposez vos fichiers pour les joindre",
    dropFailed: "Impossible de joindre",
    mcpPasteTitle: "Coller une configuration",
    mcpPasteHint: "Copiez le bloc JSON donné par la page du connecteur (GitHub, documentation) et collez-le ici. Un bloc peut contenir plusieurs serveurs.",
    mcpPasteAdd: "Ajouter",
    mcpImportTitle: "Reprendre depuis Claude et Cursor",
    mcpImportHint: "Velox lit les connecteurs déjà réglés dans Claude, Claude Code et Cursor. Rien n'est copié avant que vous cochiez.",
    mcpImportScan: "Chercher",
    mcpImportRun: "Importer la sélection",
    mcpImportNone: "Aucun connecteur trouvé dans Claude, Claude Code ni Cursor.",
    mcpImportAlready: "déjà dans Velox",
    mcpUnreadable: "Illisible",
    allowOnce: "Autoriser une fois",
    approvalMode: "Autorisations",
    approvalModes: {
      ask: ["Demander", "Velox vous demande avant chaque commande du terminal"],
      auto: ["Auto", "Les commandes qui ne font que lire passent seules ; les autres vous sont demandées"],
      accept_all: ["Tout accepter", "Plus aucune question, sauf pour les actions sensibles (administrateur, effacement de dossiers, publication)"],
    },
    acceptAllOn: "Tout accepter est actif",
    deny: "Refuser",
    accept: "Accepter",
    reject: "Refuser",
    acceptAll: "Tout accepter",
    rejectAll: "Tout refuser",
    engine: "Moteur et modèles",
    connectors: "Connecteurs MCP",
    integrations: "Intégrations",
    general: "Général",
    close: "Fermer",
    save: "Enregistrer",
    start: "Démarrer",
    stopEngine: "Arrêter",
    restart: "Redémarrer",
    test: "Tester",
    copy: "Copier",
    copied: "Copié",
    localReady: "Local",
    offline: "Hors ligne",
    thisMac: "Ce Mac",
    webSearch: "Web",
    webSearchOn: "Recherche sur Internet activée",
    webSearchOff: "Activer la recherche sur Internet",
    noDiffs: "Aucune modification en attente.",
    none: "Aucun moteur ne répond. Vérifiez vos réglages dans Moteur et modèles.",
    cancel: "Annuler",
    directEdits: "Modifs directes",
    directEditsOn: "Velox modifie vos fichiers sans attendre votre validation",
    directEditsOff: "Velox vous montre chaque modification, vous acceptez ou refusez",
    waiting: "Réponse en cours",
    newTitle: "Nouveau titre",
    projectName: "Nom du projet",
    projectInstructions: "Instructions (facultatif)",
    askShell: "Lancer cette commande dans votre dossier ?",
    askWeb: "Chercher sur Internet ?",
    askUrl: "Lire cette page ?",
    askTool: "Utiliser l'outil",
  },
  en: {
    newChat: "New chat",
    search: "Search…",
    projects: "Projects",
    recent: "Chats",
    settings: "Settings",
    model: "Model",
    folder: "Open folder",
    diffs: "Diffs",
    placeholder: "Message Velox…",
    queuedNote: "Waiting. Sends as soon as Velox is done.",
    sendNow: "Send now (cuts the running answer)",
    cancelQueued: "Remove this message",
    emptyTitle: "How can I help?",
    emptySub: "Everything runs locally on your computer. Pick a folder above to work directly on local files.",
    emptyOffline: "No local engine running. Open Settings to start an engine.",
    reasoning: "Reasoning",
    toolKinds: {
      read_url: ["page read", "pages read"],
      web_search: ["web search", "web searches"],
      read_file: ["file read", "files read"],
      list_files: ["folder listed", "folders listed"],
      search_files: ["file search", "file searches"],
      edit: ["file changed", "files changed"],
      run_shell: ["command", "commands"],
      run_sql: ["query", "queries"],
      other: ["tool", "tools"],
    },
    toolFailed: "failed",
    dropHere: "Drop your files to attach them",
    dropFailed: "Could not attach",
    mcpPasteTitle: "Paste a configuration",
    mcpPasteHint: "Copy the JSON block given on the connector's page (GitHub, docs) and paste it here. One block can hold several servers.",
    mcpPasteAdd: "Add",
    mcpImportTitle: "Bring them over from Claude and Cursor",
    mcpImportHint: "Velox reads the connectors already set up in Claude, Claude Code and Cursor. Nothing is copied until you tick it.",
    mcpImportScan: "Look for them",
    mcpImportRun: "Import selected",
    mcpImportNone: "No connector found in Claude, Claude Code or Cursor.",
    mcpImportAlready: "already in Velox",
    mcpUnreadable: "Unreadable",
    allowOnce: "Allow once",
    approvalMode: "Permissions",
    approvalModes: {
      ask: ["Ask", "Velox asks before every terminal command"],
      auto: ["Auto", "Commands that only read run alone; anything else asks"],
      accept_all: ["Accept all", "No more questions, except for sensitive actions (administrator, deleting folders, publishing)"],
    },
    acceptAllOn: "Accept all is on",
    deny: "Deny",
    accept: "Accept",
    reject: "Reject",
    acceptAll: "Accept all",
    rejectAll: "Reject all",
    engine: "Engine & models",
    connectors: "MCP connectors",
    integrations: "Integrations",
    general: "General",
    close: "Close",
    save: "Save",
    start: "Start",
    stopEngine: "Stop",
    restart: "Restart",
    test: "Test",
    copy: "Copy",
    copied: "Copied",
    localReady: "Local",
    offline: "Offline",
    thisMac: "This Mac",
    webSearch: "Web",
    webSearchOn: "Web search enabled",
    webSearchOff: "Enable web search",
    noDiffs: "No pending edits.",
    none: "No engine reachable. Check Engine & models.",
    cancel: "Cancel",
    directEdits: "Direct edits",
    directEditsOn: "Velox changes your files without waiting for your review",
    directEditsOff: "Velox shows you each change, you accept or reject it",
    waiting: "Answer on its way",
    newTitle: "New title",
    projectName: "Project name",
    projectInstructions: "Instructions (optional)",
    askShell: "Run this command in your folder?",
    askWeb: "Search the web?",
    askUrl: "Read this page?",
    askTool: "Use the tool",
  },
};

const state = {
  boot: null,
  session: null,
  query: "",
  draft: "",
  attachments: [],
  settings: false,
  tab: "engine",
  collapsed: false,
  diffs: false,
  streaming: false,
  queued: null,
  live: "",
  thinking: "",
  tools: [],
  approval: null,
  stats: "",
  error: "",
  webSearch: null,
  webTestMsg: "",
};

const t = () => dict[state.boot?.config?.language === "en" ? "en" : "fr"];
const invoke = (cmd, args = {}) => window.__TAURI__.core.invoke(cmd, args);
const $ = (html) => {
  const node = document.createElement("template");
  node.innerHTML = html.trim();
  return node.content.firstElementChild;
};
const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function copyText(value, button) {
  await navigator.clipboard.writeText(value);
  if (button) {
    const prev = button.textContent;
    button.textContent = t().copied;
    setTimeout(() => { button.textContent = prev; }, 1400);
  }
}

/** Reading the model from disk takes several seconds: it starts as soon as the person types. */
let modelWarmedAt = -Infinity;
function warmModel() {
  const recently = performance.now() - modelWarmedAt < 10 * 60 * 1000;
  if (recently || state.streaming || !["velox", "llama"].includes(state.boot?.engine.mode)) return;
  modelWarmedAt = performance.now();
  invoke("warm_model", { model: pickedModel(state.boot.engine) }).catch((error) => {
    modelWarmedAt = -Infinity;
    console.error("Model warm-up failed", error);
  });
}

/** The system web view has no `prompt()`: asks for a text in a sheet, null when cancelled. */
function askText(label, initial = "") {
  return new Promise((resolve) => {
    const scrim = $(`<div class="settings-scrim">
      <form class="ask-sheet" role="dialog" aria-modal="true" aria-label="${esc(label)}">
        <label class="field-label">${esc(label)}<input class="field" value="${esc(initial)}"></label>
        <div class="actions-row">
          <button class="btn btn-primary" type="submit">OK</button>
          <button class="btn btn-ghost" type="button" data-cancel>${esc(t().cancel)}</button>
        </div>
      </form>
    </div>`);
    const input = scrim.querySelector("input");
    const close = (answer) => { scrim.remove(); resolve(answer); };
    scrim.querySelector("form").onsubmit = (event) => { event.preventDefault(); close(input.value.trim()); };
    scrim.querySelector("[data-cancel]").onclick = () => close(null);
    scrim.onkeydown = (event) => { if (event.key === "Escape") close(null); };
    document.body.append(scrim);
    input.select();
  });
}

/** What the agent asks to do, in the language of the window. */
function approvalText(approval, labels) {
  const args = approval.arguments || {};
  if (approval.tool === "run_shell") return [labels.askShell, args.command];
  if (approval.tool === "web_search") return [labels.askWeb, args.query];
  if (approval.tool === "read_url") return [labels.askUrl, args.url];
  return [`${labels.askTool} ${approval.tool.replace(/^mcp_/, "").replace("_", " : ")} ?`, JSON.stringify(args, null, 2)];
}

function pendingEdits() {
  return (state.session?.staged_edits || []).filter((edit) => edit.status === "pending");
}

function applyTheme() {
  document.documentElement.dataset.theme = state.boot?.config?.theme === "dark" ? "dark" : "light";
  document.documentElement.lang = state.boot?.config?.language === "en" ? "en" : "fr";
}

/** llama-server only starts with the first question: until then it is at rest, not offline. */
function engineReady(engine) {
  return engine.reachable || (engine.mode === "llama" && Boolean(engine.model) && !engine.error);
}

function activeModels(engine) {
  return engine.models?.length ? engine.models : (engine.model ? [engine.model] : []);
}

function pickedModel(engine) {
  return engine.model || activeModels(engine)[0] || "";
}

async function boot(openSettings) {
  state.boot = await invoke("bootstrap");
  if (state.webSearch === null) {
    state.webSearch = Boolean(state.boot?.config?.web_search_default);
  }
  applyTheme();
  if (openSettings || state.boot.open_engine_settings) state.settings = true;
  render();
}

function scrollMessagesToBottom(force = false) {
  const scroller = document.getElementById("messages-scroll");
  if (!scroller) return;
  // While streaming, do not yank the view down if the person has scrolled up
  // to read earlier text. Only follow along when they are already at the end.
  if (!force) {
    const gap = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    if (gap > 140) return;
  }
  scroller.scrollTop = scroller.scrollHeight;
}

function updateLiveBubble() {
  const liveNode = document.getElementById("live-assistant");
  if (!liveNode) {
    render();
    return;
  }
  const labels = t();
  const replacement = messageNode(
    { role: "assistant", content: state.live, thinking: state.thinking, tool_calls: state.tools },
    labels,
    true,
  );
  replacement.id = "live-assistant";
  liveNode.replaceWith(replacement);
  scrollMessagesToBottom();
}

function render() {
  const root = document.getElementById("app");
  const labels = t();
  const engine = state.boot?.engine || {};
  const sessions = (state.boot?.sessions || []).filter((item) => {
    const q = state.query.trim().toLowerCase();
    return !q || item.title.toLowerCase().includes(q);
  });

  const activeEl = document.activeElement?.id;
  const selStart = document.activeElement?.selectionStart;

  const oldScroller = document.getElementById("messages-scroll");
  let wasAtBottom = true;
  let prevScrollTop = 0;
  if (oldScroller) {
    prevScrollTop = oldScroller.scrollTop;
    wasAtBottom = oldScroller.scrollHeight - oldScroller.scrollTop - oldScroller.clientHeight < 140;
  }

  root.innerHTML = "";
  const shell = $("<div class='shell'></div>");
  if (state.collapsed) shell.classList.add("collapsed");
  shell.append(sidebar(labels, sessions, engine), main(labels, engine));
  root.append(shell);
  if (state.settings) root.append(settingsModal(labels));

  wire();

  if (activeEl === "search") {
    const searchEl = document.getElementById("search");
    if (searchEl) {
      searchEl.focus();
      if (typeof selStart === "number") searchEl.setSelectionRange(selStart, selStart);
    }
  }
  const newScroller = document.getElementById("messages-scroll");
  if (newScroller) {
    newScroller.scrollTop = wasAtBottom ? newScroller.scrollHeight : prevScrollTop;
  }
}

function sidebar(labels, sessions, engine) {
  const node = $("<aside class='sidebar'></aside>");
  node.innerHTML = `
    <div class="side-head">
      <div class="brand"><span class="brand-mark">V</span><span>Velox</span></div>
      <button class="icon-btn" id="fold" title="Replier" aria-label="Replier">${icons.sidebar}</button>
    </div>
    <div class="side-actions">
      <button class="nav-action" id="new-chat">${icons.newChat}<span>${esc(labels.newChat)}</span></button>
      <div class="search-wrap">
        ${icons.search}
        <input class="search" id="search" placeholder="${esc(labels.search)}" value="${esc(state.query)}">
      </div>
    </div>
    <div class="side-scroll">
      <div class="side-section">
        <div class="section-label">
          <span>${esc(labels.projects)}</span>
          <button class="icon-btn" id="add-project" title="Nouveau projet" aria-label="Nouveau projet">${icons.plus}</button>
        </div>
        <div class="list" id="projects"></div>
      </div>
      <div class="side-section">
        <div class="section-label"><span>${esc(labels.recent)}</span></div>
        <div class="list" id="recents"></div>
      </div>
    </div>
    <div class="side-foot">
      <button class="status-pill" id="status-settings" title="${esc(labels.engine)}">
        <i class="dot ${engineReady(engine) ? "on" : ""}"></i>
        <span>${esc(engineReady(engine) ? labels.localReady : labels.offline)}</span>
      </button>
      <button class="settings-trigger" id="open-settings">${icons.settings}<span>${esc(labels.settings)}</span></button>
    </div>`;

  const projects = node.querySelector("#projects");
  const projectList = state.boot?.projects || [];
  if (!projectList.length) {
    projects.append($(`<div class="side-empty">Aucun projet</div>`));
  }
  for (const project of projectList) {
    const row = $(`<button class="row">${icons.folder}<span class="row-title">${esc(project.name)}</span></button>`);
    row.title = project.workspace_path || project.name;
    row.onclick = () => invoke("create_session", { projectId: project.id }).then(openSession);
    projects.append(row);
  }

  const recents = node.querySelector("#recents");
  for (const item of sessions) {
    const wrap = $("<div class='row-wrap'></div>");
    const row = $(`<button class="row ${state.session?.id === item.id ? "active" : ""}">
      <span class="row-title">${esc(item.title)}</span>
      <span class="row-meta">${item.message_count || 0}</span>
    </button>`);
    row.onclick = () => invoke("load_session_cmd", { id: item.id }).then(openSession);
    const actions = $(`<div class="row-actions">
      <button class="icon-btn" data-rename aria-label="Renommer">${icons.edit}</button>
      <button class="icon-btn" data-del aria-label="Supprimer">${icons.trash}</button>
    </div>`);
    actions.querySelector("[data-rename]").onclick = async (event) => {
      event.stopPropagation();
      const title = await askText(labels.newTitle, item.title);
      if (title) { await invoke("rename_session", { id: item.id, title }); await boot(false); }
    };
    actions.querySelector("[data-del]").onclick = async (event) => {
      event.stopPropagation();
      await invoke("delete_session", { id: item.id });
      if (state.session?.id === item.id) state.session = null;
      await boot(false);
    };
    wrap.append(row, actions);
    recents.append(wrap);
  }
  return node;
}

function main(labels, engine) {
  const node = $("<section class='main'></section>");
  const folder = state.session?.workspace_path?.split(/[/\\]/).filter(Boolean).pop();
  const count = pendingEdits().length;
  const title = state.session?.title || labels.newChat;
  const currentModel = pickedModel(engine);

  const directEdits = Boolean(state.boot?.config?.auto_apply_edits);
  const approvalMode = state.boot?.config?.approval_mode || "auto";
  node.innerHTML = `
    <header class="chat-head">
      <div class="head-left">
        <button class="icon-btn ${state.collapsed ? "" : "hidden"}" id="unfold" aria-label="Afficher la barre">${icons.sidebar}</button>
        <span class="chat-title">${esc(title)}</span>
      </div>
      <div class="head-right">
        <button class="head-btn ${folder ? "has-folder" : ""}" id="folder" title="${esc(state.session?.workspace_path || labels.folder)}">
          ${icons.folder}<span>${esc(folder || labels.folder)}</span>
        </button>
        <button class="head-btn" id="diffs">
          ${icons.diff}<span>${esc(labels.diffs)}</span>${count ? `<span class="badge">${count}</span>` : ""}
        </button>
      </div>
    </header>
    <div class="messages-scroll" id="messages-scroll">
      <div class="messages-inner" id="messages"></div>
    </div>
    <div class="composer-area">
      <div class="composer-shell">
        ${state.error ? `<div class="foot-error">${esc(state.error)}</div>` : ""}
        <form class="composer-card" id="composer">
          <div class="chips ${state.attachments.length ? "" : "hidden"}" id="chips"></div>
          <textarea id="prompt" rows="1" placeholder="${esc(labels.placeholder)}">${esc(state.draft)}</textarea>
          <div class="composer-bar">
            <div class="composer-left">
              <button type="button" class="attach-btn" id="attach" title="Joindre un fichier" aria-label="Joindre">${icons.plus}</button>
              <button type="button" class="web-toggle ${state.webSearch ? "active" : ""}" id="web-toggle" aria-pressed="${state.webSearch ? "true" : "false"}" title="${esc(state.webSearch ? labels.webSearchOn : labels.webSearchOff)}">
                ${icons.globe}<span>${esc(labels.webSearch)}</span>
              </button>
              <button type="button" class="web-toggle ${directEdits ? "active" : ""}" id="direct-edits" aria-pressed="${directEdits}" title="${esc(directEdits ? labels.directEditsOn : labels.directEditsOff)}">
                ${icons.edit}<span>${esc(labels.directEdits)}</span>
              </button>
            </div>
            <div class="composer-right">
              <select class="model-select mode-select ${approvalMode === "accept_all" ? "risky" : ""}" id="approval-mode" aria-label="${esc(labels.approvalMode)}" title="${esc(labels.approvalModes[approvalMode][1])}">
                ${Object.entries(labels.approvalModes).map(([mode, [name, hint]]) => `<option value="${mode}" title="${esc(hint)}" ${mode === approvalMode ? "selected" : ""}>${esc(name)}</option>`).join("")}
              </select>
              <select class="model-select" id="model" aria-label="${esc(labels.model)}"></select>
              <button class="send-btn" id="go" type="submit" aria-label="${state.streaming ? "Stop" : "Envoyer"}">
                ${state.streaming ? icons.stop : icons.arrowUp}
              </button>
            </div>
          </div>
        </form>
        <div class="composer-foot">
          <span class="foot-host">${icons.laptop}<span>${esc(folder || labels.thisMac)}</span>${state.webSearch ? `<span class="foot-web">· ${icons.globe} ${esc(labels.webSearchOn)}</span>` : ""}${approvalMode === "accept_all" ? `<span class="foot-risky">· ${esc(labels.acceptAllOn)}</span>` : ""}</span>
          <span>${esc(state.stats || (engineReady(engine) ? currentModel : labels.offline))}</span>
        </div>
      </div>
    </div>`;

  const chips = node.querySelector("#chips");
  state.attachments.forEach((doc, index) => {
    const chip = $(`<span class="chip"><span>${esc(doc.name)}</span><button type="button" aria-label="Retirer">${icons.close}</button></span>`);
    chip.querySelector("button").onclick = () => {
      state.attachments.splice(index, 1);
      render();
    };
    chips.append(chip);
  });

  const select = node.querySelector("#model");
  const models = activeModels(engine);
  if (!models.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = labels.model;
    select.append(opt);
  }
  for (const model of models) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    if (model === currentModel) option.selected = true;
    select.append(option);
  }

  const box = node.querySelector("#messages");
  const msgs = state.session?.messages || [];
  if (!msgs.length && !state.streaming) {
    box.append($(`<div class="empty-state">
      <div class="empty-mark">V</div>
      <h1>${esc(labels.emptyTitle)}</h1>
      <p>${esc(engineReady(engine) ? labels.emptySub : labels.emptyOffline)}</p>
    </div>`));
  }
  for (const message of msgs) box.append(messageNode(message, labels));
  if (state.streaming) {
    const liveNode = messageNode(
      { role: "assistant", content: state.live, thinking: state.thinking, tool_calls: state.tools },
      labels,
      true,
    );
    liveNode.id = "live-assistant";
    box.append(liveNode);
  }
  if (state.queued) {
    const queued = $(`<article class="bubble user queued">
      <div class="queued-text">${esc(state.queued.prompt)}</div>
      <div class="queued-foot">
        <span class="queued-note">${esc(labels.queuedNote)}</span>
        <button class="queued-btn" data-send title="${esc(labels.sendNow)}">${icons.arrowUp}</button>
        <button class="queued-btn" data-cancel title="${esc(labels.cancelQueued)}">${icons.close}</button>
      </div>
    </article>`);
    queued.querySelector("[data-send]").onclick = async () => { await invoke("stop_generation"); };
    queued.querySelector("[data-cancel]").onclick = () => { state.queued = null; render(); };
    box.append(queued);
  }
  if (state.diffs) node.append(diffPanel(labels));
  return node;
}

const EDIT_TOOLS = new Set(["propose_edit", "create_file", "delete_file", "rename_file"]);

function toolKind(name) {
  if (EDIT_TOOLS.has(name)) return "edit";
  return ["read_url", "web_search", "read_file", "list_files", "search_files", "run_shell", "run_sql"].includes(name)
    ? name
    : "other";
}

function toolTarget(tool) {
  const args = tool.arguments || {};
  const target = args.url ?? args.query ?? args.path ?? args.command ?? args.sql ?? args.pattern;
  if (typeof target === "string" && target) return target;
  return tool.name.replace(/^mcp_/, "").replace("_", " : ");
}

// One discreet line per message ("6 pages read · 1 web search"); each call opens to its result.
function toolStrip(tools, labels) {
  if (!tools.length) return null;
  const counts = new Map();
  for (const tool of tools) {
    const kind = toolKind(tool.name);
    counts.set(kind, (counts.get(kind) || 0) + 1);
  }
  const summary = [...counts].map(([kind, count]) => `${count} ${labels.toolKinds[kind][count > 1 ? 1 : 0]}`).join(" · ");
  const running = tools.some((tool) => tool.pending);
  const strip = $(`<details class="tool-strip">
    <summary>${icons.chevron}<span>${esc(summary)}</span>${running ? `<span class="waiting-dots small" aria-hidden="true"><span></span><span></span><span></span></span>` : ""}</summary>
    <div class="tool-list"></div>
  </details>`);
  const list = strip.querySelector(".tool-list");
  for (const tool of tools) {
    const kind = labels.toolKinds[toolKind(tool.name)][0];
    list.append($(`<details class="tool-call${tool.is_error ? " failed" : ""}">
      <summary><span class="tool-kind">${esc(kind)}</span><span class="tool-target">${esc(toolTarget(tool))}</span>${tool.is_error ? `<span class="tool-failed">${esc(labels.toolFailed)}</span>` : ""}</summary>
      <pre>${esc(tool.result || "")}</pre>
    </details>`));
  }
  return strip;
}

function messageNode(message, labels, live = false) {
  const isUser = message.role === "user";
  const node = $(`<article class="bubble ${isUser ? "user" : "assistant"}"></article>`);
  if (!isUser && message.thinking) {
    const think = $(`<details class="think" ${live && !message.content ? "open" : ""}>
      <summary>${icons.chevron}<span>${esc(labels.reasoning)}</span></summary>
      <div class="think-body"></div>
    </details>`);
    think.querySelector(".think-body").innerHTML = renderMarkdown(message.thinking);
    node.append(think);
  }
  const body = document.createElement("div");
  body.className = "msg-body";
  const toolRunning = (message.tool_calls || []).some((tool) => tool.pending);
  body.innerHTML = message.content || !live || toolRunning
    ? renderMarkdown(message.content || "")
    : `<span class="waiting-dots" role="status" aria-label="${esc(labels.waiting)}"><span></span><span></span><span></span></span>`;
  node.append(body);

  const strip = toolStrip(message.tool_calls || [], labels);
  if (strip) node.insertBefore(strip, body);

  if (state.approval && live) {
    const [question, detail] = approvalText(state.approval, labels);
    const card = $(`<div class="approval">
      <div class="approval-title">${esc(question)}</div>
      <pre class="approval-detail">${esc(detail || "")}</pre>
      <div class="approval-actions">
        <button class="btn btn-primary btn-sm" data-dec="allow_once">${esc(labels.allowOnce)}</button>
        <button class="btn btn-ghost btn-sm" data-dec="deny">${esc(labels.deny)}</button>
      </div>
    </div>`);
    card.querySelectorAll("button").forEach((button) => {
      button.onclick = () =>
        invoke("respond_approval", { id: state.approval.id, decision: button.dataset.dec }).then(() => {
          state.approval = null;
          updateLiveBubble();
        });
    });
    node.append(card);
  }

  if (!isUser) decorateCode(body);
  return node;
}

function decorateCode(root) {
  root.querySelectorAll(".code-block").forEach((block) => {
    const button = block.querySelector("[data-copy-code]");
    button.textContent = t().copy;
    button.onclick = () => copyText(block.querySelector("code").innerText, button);
  });
}

function diffPanel(labels) {
  const edits = pendingEdits();
  const node = $("<aside class='diffs'></aside>");
  node.innerHTML = `
    <div class="diffs-head">
      <b>${esc(labels.diffs)} (${edits.length})</b>
      <div class="actions-row">
        ${edits.length ? `<button class="btn btn-primary btn-sm" id="accept-all">${esc(labels.acceptAll)}</button>
        <button class="btn btn-ghost btn-sm" id="reject-all">${esc(labels.rejectAll)}</button>` : ""}
        <button class="icon-btn" id="close-diffs" aria-label="${esc(labels.close)}">${icons.close}</button>
      </div>
    </div>
    <div class="diffs-body" id="diff-list"></div>`;
  const list = node.querySelector("#diff-list");
  if (!edits.length) {
    list.append($(`<p class="muted">${esc(labels.noDiffs)}</p>`));
  }
  for (const edit of edits) {
    const card = $(`<div class="diff-card">
      <b>${esc(edit.path)}</b>
      <p class="muted">${esc(edit.summary || edit.kind)}</p>
      <pre>${esc(edit.diff || "")}</pre>
      <div class="actions-row">
        <button class="btn btn-primary btn-sm" data-ok>${esc(labels.accept)}</button>
        <button class="btn btn-secondary btn-sm" data-no>${esc(labels.reject)}</button>
      </div>
    </div>`);
    card.querySelector("[data-ok]").onclick = () => invoke("apply_edit", { sessionId: state.session.id, editId: edit.id }).then(openSession);
    card.querySelector("[data-no]").onclick = () => invoke("discard_edit", { sessionId: state.session.id, editId: edit.id }).then(openSession);
    list.append(card);
  }
  node.querySelector("#accept-all")?.addEventListener("click", () => invoke("apply_all_edits", { sessionId: state.session.id }).then(openSession));
  node.querySelector("#reject-all")?.addEventListener("click", () => invoke("discard_all_edits", { sessionId: state.session.id }).then(openSession));
  node.querySelector("#close-diffs").onclick = () => { state.diffs = false; render(); };
  return node;
}

function settingsModal(labels) {
  const scrim = $("<div class='settings-scrim'></div>");
  scrim.onclick = (event) => { if (event.target === scrim) { state.settings = false; render(); } };
  const tabs = [
    ["engine", labels.engine, icons.cpu],
    ["mcp", labels.connectors, icons.plug],
    ["links", labels.integrations, icons.link],
    ["general", labels.general, icons.sliders],
  ];
  const currentTab = tabs.find(([id]) => id === state.tab) || tabs[0];
  const sheet = $("<div class='sheet'></div>");
  sheet.innerHTML = `
    <nav class="sheet-nav">
      <div class="sheet-nav-title">${esc(labels.settings)}</div>
      ${tabs.map(([id, label, icon]) => `<button class="tab-btn" data-tab="${id}" aria-selected="${id === state.tab}">${icon}<span>${esc(label)}</span></button>`).join("")}
    </nav>
    <div class="sheet-main">
      <div class="sheet-head">
        <h2>${esc(currentTab[1])}</h2>
        <button class="icon-btn" id="close-settings" aria-label="${esc(labels.close)}">${icons.close}</button>
      </div>
      <div class="sheet-body" id="panel"></div>
    </div>`;
  sheet.querySelectorAll("[data-tab]").forEach((button) => {
    button.onclick = () => { state.tab = button.dataset.tab; render(); };
  });
  sheet.querySelector("#close-settings").onclick = () => { state.settings = false; render(); };
  sheet.querySelector("#panel").append(panel(labels));
  scrim.append(sheet);
  return scrim;
}

function panel(labels) {
  if (state.tab === "mcp") return mcpPanel(labels);
  if (state.tab === "links") return linkPanel(labels);
  if (state.tab === "general") return generalPanel(labels);
  return enginePanel(labels);
}

function enginePanel(labels) {
  const engine = state.boot.engine;
  const cfg = state.boot.config;
  const frag = document.createDocumentFragment();

  const statusCard = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">Moteur actif</span>
      <span class="status-tag ${engine.reachable ? "ok" : "warn"}">
        <i class="dot ${engine.reachable ? "on" : ""}"></i>
        ${esc(engine.reachable ? engine.base_url : labels.offline)}
      </span>
    </div>
    <div class="radio-grid" id="modes"></div>
    <p class="muted">${esc(engine.omlx_available
      ? `Moteur MLX local détecté sur ${engine.omlx_host}:${engine.omlx_port}.`
      : "Sélectionnez Velox, llama-server ou un serveur OpenAI externe.")}</p>
    <div class="actions-row">
      <button class="btn btn-primary" id="save-engine">${esc(labels.save)}</button>
      <button class="btn btn-secondary" id="start-engine">${esc(labels.start)}</button>
      <button class="btn btn-secondary" id="stop-engine">${esc(labels.stopEngine)}</button>
      <button class="btn btn-secondary" id="restart-engine">${esc(labels.restart)}</button>
      <button class="btn btn-ghost" id="test-engine">${esc(labels.test)}</button>
    </div>
    <p class="foot-error" id="engine-problem" role="alert"></p>
  </div>`);

  const modes = [
    ["omlx", "oMLX (MLX local)", engine.omlx_available],
    ["velox", "Velox (Rust natif)", true],
    ["llama", "llama-server", true],
    ["external", "Serveur externe", true],
  ];
  const modesBox = statusCard.querySelector("#modes");
  const activeMode = cfg.engine_mode === "auto" ? engine.mode : cfg.engine_mode;
  for (const [id, label, show] of modes) {
    if (!show) continue;
    modesBox.append($(`<label class="radio-card">
      <input type="radio" name="mode" value="${id}" ${activeMode === id ? "checked" : ""}>
      <span>${esc(label)}</span>
    </label>`));
  }

  const configCard = $(`<div class="card">
    <span class="card-title">Paramètres des moteurs</span>
    <div class="grid-2">
      <label class="field-label">Binaire Velox<input class="field" id="velox-bin" value="${esc(cfg.velox_bin || engine.velox_bin)}" placeholder="VELOX_BIN"></label>
      <label class="field-label">Dossier de modèles Velox<input class="field" id="velox-dir" value="${esc(cfg.velox_model_dir || "")}" placeholder="~/.velox/models"></label>
      <label class="field-label">Port Velox<input class="field" id="velox-port" type="number" value="${cfg.velox_port || 8002}"></label>
      <label class="field-label">Modèle par défaut<input class="field" id="default-model" value="${esc(pickedModel(engine))}"></label>
      <label class="field-label">Binaire llama-server<input class="field" id="llama-bin" value="${esc(cfg.llama_server_path || engine.llama_bin)}" placeholder="binaire déjà installé"></label>
      <label class="field-label">Modèle GGUF<input class="field" id="llama-model" value="${esc(cfg.llama_model_path || "")}"></label>
      <label class="field-label">Port llama-server<input class="field" id="llama-port" type="number" value="${cfg.llama_port || 8088}"></label>
      <label class="field-label">Fenêtre de contexte<input class="field" id="ctx" type="number" value="${cfg.context_window || 0}" placeholder="0 = auto"></label>
      <label class="field-label">URL externe<input class="field" id="ext-url" value="${esc(cfg.external_base_url || "")}" placeholder="https://…/v1"></label>
      <label class="field-label">Clé API externe<input class="field" id="ext-key" type="password" placeholder="stockée hors config"></label>
    </div>
    ${engine.log_tail ? `<pre class="log-box">${esc(engine.log_tail)}</pre>` : ""}
  </div>`);

  const problem = statusCard.querySelector("#engine-problem");
  const onEngineButton = (id, action) => {
    statusCard.querySelector(id).onclick = async () => {
      problem.textContent = "";
      try {
        await action();
        render();
      } catch (error) {
        problem.textContent = String(error);
      }
    };
  };
  onEngineButton("#save-engine", saveEngine);
  onEngineButton("#start-engine", async () => { await saveEngine(); state.boot = await invoke("start_engine"); });
  onEngineButton("#stop-engine", async () => { state.boot = await invoke("stop_engine"); });
  onEngineButton("#restart-engine", async () => { state.boot = await invoke("restart_engine"); });
  statusCard.querySelector("#test-engine").onclick = async () => {
    const result = await invoke("test_engine");
    state.error = result.ok ? "" : result.message;
    state.boot = await invoke("bootstrap");
    render();
  };

  frag.append(statusCard, providerCard(cfg), configCard);
  return frag;
}

const providers = [
  ["OpenRouter", "https://openrouter.ai/api/v1"],
  ["Mistral", "https://api.mistral.ai/v1"],
  ["Groq", "https://api.groq.com/openai/v1"],
  ["DeepSeek", "https://api.deepseek.com/v1"],
];

/** Online providers: choose a service, paste its key, then pick one of its models. */
function providerCard(cfg) {
  const current = cfg.external_base_url || providers[0][1];
  const known = providers.some(([, url]) => url === current);
  const card = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">Modèles en ligne (clé API)</span>
      ${cfg.engine_mode === "external" ? `<span class="status-tag ok">${esc(cfg.external_model_name || "")}</span>` : ""}
    </div>
    <p class="muted">OpenRouter donne accès à des centaines de modèles avec une seule clé. Vos messages et les fichiers lus par l'agent partent alors chez ce service, qui peut facturer. Avec le moteur Velox, rien ne quitte votre Mac.</p>
    <div class="grid-2">
      <label class="field-label">Service<select class="select-field" id="pv-service">
        ${providers.map(([name, url]) => `<option value="${esc(url)}" ${url === current ? "selected" : ""}>${esc(name)}</option>`).join("")}
        <option value="" ${known ? "" : "selected"}>Autre adresse</option>
      </select></label>
      <label class="field-label">Clé API<input class="field" id="pv-key" type="password" autocomplete="off" placeholder="laisser vide si déjà enregistrée"></label>
      <label class="field-label ${known ? "hidden" : ""}" id="pv-url-row">Adresse<input class="field" id="pv-url" value="${esc(known ? "" : current)}" placeholder="https://…/v1"></label>
      <label class="field-label">Modèle<input class="field" id="pv-model" list="pv-models" value="${esc(cfg.external_model_name || "")}" placeholder="chargez la liste, puis tapez un nom"></label>
    </div>
    <datalist id="pv-models"></datalist>
    <div class="actions-row">
      <button class="btn btn-secondary" id="pv-list">Charger la liste des modèles</button>
      <button class="btn btn-primary" id="pv-use">Utiliser ce modèle</button>
    </div>
    <p class="muted" id="pv-status" role="status"></p>
  </div>`);
  const field = (id) => card.querySelector(id);
  const status = field("#pv-status");
  const address = () => field("#pv-service").value || field("#pv-url").value;
  const attempt = async (button, action) => {
    button.disabled = true;
    status.textContent = "Connexion…";
    try {
      await action();
    } catch (error) {
      status.textContent = String(error);
    } finally {
      button.disabled = false;
    }
  };
  field("#pv-service").onchange = (event) => field("#pv-url-row").classList.toggle("hidden", Boolean(event.target.value));
  field("#pv-list").onclick = (event) => attempt(event.currentTarget, async () => {
    const models = await invoke("provider_models", { url: address(), key: field("#pv-key").value });
    field("#pv-models").innerHTML = models.map((model) => `<option value="${esc(model)}"></option>`).join("");
    status.textContent = `${models.length} modèles disponibles.`;
  });
  field("#pv-use").onclick = (event) => attempt(event.currentTarget, async () => {
    state.boot = await invoke("use_provider", { url: address(), key: field("#pv-key").value, model: field("#pv-model").value });
    render();
  });
  return card;
}

function formMode() {
  return document.querySelector("input[name=mode]:checked")?.value || state.boot.config.engine_mode || "auto";
}

async function saveEngine() {
  state.boot = await invoke("save_engine", {
    form: {
      mode: formMode(),
      veloxBin: value("#velox-bin"),
      veloxModelDir: value("#velox-dir"),
      veloxPort: Number(value("#velox-port")) || 0,
      llamaBin: value("#llama-bin"),
      llamaModel: value("#llama-model"),
      llamaPort: Number(value("#llama-port")) || 0,
      externalUrl: value("#ext-url"),
      externalKey: value("#ext-key"),
      clearKey: false,
      contextWindow: Number(value("#ctx")) || 0,
      selectedModelId: value("#default-model"),
    },
  });
}

function mcpPanel(labels) {
  const frag = document.createDocumentFragment();
  const trusted = state.session?.workspace_path &&
    state.boot.config.trusted_mcp_workspaces?.some((item) => item === state.session.workspace_path);

  const trustCard = $(`<div class="card">
    <label class="switch-row">
      <span>Faire confiance aux serveurs MCP du dossier courant (<code>.velox/mcp.json</code>)</span>
      <input class="switch" type="checkbox" id="trust" ${trusted ? "checked" : ""}>
    </label>
    <p class="muted">Les serveurs globaux vivent dans le dossier de configuration système. Les serveurs d'un projet ne démarrent jamais sans votre accord.</p>
  </div>`);
  trustCard.querySelector("#trust").onchange = async (event) => {
    if (!state.session?.workspace_path) return;
    state.boot = await invoke("set_workspace_trust", {
      workspacePath: state.session.workspace_path,
      trusted: event.target.checked,
    });
    render();
  };
  frag.append(trustCard);

  for (const server of state.boot.mcp || []) {
    const card = $(`<div class="card">
      <div class="card-head">
        <div>
          <div class="card-title">${esc(server.name)}</div>
          <p class="muted">${server.error ? esc(server.error) : `${server.tools?.length || 0} outils · ${esc(server.scope)}`}</p>
        </div>
        <div class="actions-row">
          <input class="switch" type="checkbox" ${server.enabled ? "checked" : ""}>
          <button class="btn btn-secondary btn-sm" data-test>${esc(labels.test)}</button>
          <button class="btn btn-danger btn-sm" data-rm>Retirer</button>
        </div>
      </div>
      ${(server.tools || []).length ? `<details class="think"><summary>${icons.chevron}<span>Voir les outils (${server.tools.length})</span></summary>
        <div class="think-body">${server.tools.map((tool) => `<div><code>${esc(tool.name)}</code></div>`).join("")}</div></details>` : ""}
    </div>`);
    const ref = { scope: server.scope, name: server.name, workspacePath: state.session?.workspace_path || null };
    card.querySelector(".switch").onchange = async (event) => {
      state.boot = await invoke("toggle_mcp", { target: { ...ref, enabled: event.target.checked } });
      render();
    };
    card.querySelector("[data-test]").onclick = async () => {
      const status = await invoke("test_mcp", { target: ref });
      state.error = status.error || "";
      state.boot = await invoke("bootstrap");
      render();
    };
    card.querySelector("[data-rm]").onclick = async () => {
      state.boot = await invoke("remove_mcp", { target: ref });
      render();
    };
    frag.append(card);
  }

  const workspacePath = state.session?.workspace_path || null;
  const pasteCard = $(`<div class="card">
    <span class="card-title">${esc(labels.mcpPasteTitle)}</span>
    <p class="muted">${esc(labels.mcpPasteHint)}</p>
    <textarea class="area-field" id="mcp-block" spellcheck="false" placeholder='{ "mcpServers": { "rocketwright": { "command": "npx", "args": ["-y", "rocketwright"] } } }'></textarea>
    <div class="actions-row">
      <select class="select-field" id="mcp-block-scope"><option value="global">Global</option><option value="workspace" ${workspacePath ? "" : "disabled"}>Dossier courant</option></select>
      <button class="btn btn-primary" id="mcp-block-add">${esc(labels.mcpPasteAdd)}</button>
    </div>
    <p class="muted" id="mcp-block-status" role="status"></p>
  </div>`);
  pasteCard.querySelector("#mcp-block-add").onclick = async (event) => {
    const button = event.currentTarget;
    const status = pasteCard.querySelector("#mcp-block-status");
    button.disabled = true;
    try {
      state.boot = await invoke("import_mcp_block", {
        input: { text: pasteCard.querySelector("#mcp-block").value, scope: value("#mcp-block-scope"), workspacePath },
      });
      render();
    } catch (error) {
      status.textContent = String(error);
      button.disabled = false;
    }
  };
  frag.append(pasteCard);

  const scan = state.mcpScan;
  const importCard = $(`<div class="card">
    <span class="card-title">${esc(labels.mcpImportTitle)}</span>
    <p class="muted">${esc(labels.mcpImportHint)}</p>
    ${scan ? `<div class="import-list">${scan.servers.length ? scan.servers.map((server, index) => `
      <label class="import-row">
        <input type="checkbox" data-pick="${index}" ${server.already ? "" : "checked"}>
        <span class="import-name">${esc(server.name)}</span>
        <span class="import-source">${esc(server.source)}${server.already ? ` · ${esc(labels.mcpImportAlready)}` : ""}</span>
        <code class="import-target">${esc(server.target)}</code>
      </label>`).join("") : `<p class="muted">${esc(labels.mcpImportNone)}</p>`}
      ${scan.problems.map((problem) => `<p class="muted tool-failed">${esc(labels.mcpUnreadable)} : ${esc(problem)}</p>`).join("")}
    </div>` : ""}
    <div class="actions-row">
      <button class="btn btn-secondary" id="mcp-scan">${esc(labels.mcpImportScan)}</button>
      ${scan?.servers.length ? `<button class="btn btn-primary" id="mcp-import">${esc(labels.mcpImportRun)}</button>` : ""}
    </div>
    <p class="muted" id="mcp-import-status" role="status"></p>
  </div>`);
  const importStatus = importCard.querySelector("#mcp-import-status");
  importCard.querySelector("#mcp-scan").onclick = async () => {
    try {
      state.mcpScan = await invoke("scan_other_apps_mcp");
      render();
    } catch (error) {
      importStatus.textContent = String(error);
    }
  };
  const importButton = importCard.querySelector("#mcp-import");
  if (importButton) {
    importButton.onclick = async () => {
      const picks = [...importCard.querySelectorAll("[data-pick]:checked")].map((box) => {
        const server = scan.servers[Number(box.dataset.pick)];
        return { source: server.source, name: server.name };
      });
      importButton.disabled = true;
      try {
        state.boot = await invoke("import_other_apps_mcp", { picks, workspacePath });
        state.mcpScan = null;
        render();
      } catch (error) {
        importStatus.textContent = String(error);
        importButton.disabled = false;
      }
    };
  }
  frag.append(importCard);

  const addCard = $(`<div class="card">
    <span class="card-title">Ajouter un serveur MCP</span>
    <div class="grid-2">
      <label class="field-label">Nom<input class="field" id="mcp-name" placeholder="ex. filesystem"></label>
      <label class="field-label">Portée<select class="select-field" id="mcp-scope"><option value="global">Global</option><option value="workspace">Dossier courant</option></select></label>
      <label class="field-label">Transport<select class="select-field" id="mcp-transport"><option value="stdio">stdio (local)</option><option value="http">Streamable HTTP / SSE</option></select></label>
      <label class="field-label">Commande (stdio)<input class="field" id="mcp-command" placeholder="npx"></label>
      <label class="field-label">Arguments (un par ligne)<textarea class="area-field" id="mcp-args" style="min-height:54px"></textarea></label>
      <label class="field-label">URL (HTTP / SSE)<input class="field" id="mcp-url" placeholder="http://127.0.0.1:…"></label>
    </div>
    <label class="field-label">En-têtes HTTP (Nom: valeur, un par ligne)<textarea class="area-field" id="mcp-headers" style="min-height:48px"></textarea></label>
    <div class="actions-row"><button class="btn btn-primary" id="mcp-add">${esc(labels.save)}</button></div>
  </div>`);
  addCard.querySelector("#mcp-add").onclick = async () => {
    const headers = {};
    for (const line of value("#mcp-headers").split("\n")) {
      const [name, ...rest] = line.split(":");
      if (name && rest.length) headers[name.trim()] = rest.join(":").trim();
    }
    state.boot = await invoke("save_mcp", {
      input: {
        scope: value("#mcp-scope"),
        name: value("#mcp-name"),
        transport: value("#mcp-transport"),
        command: value("#mcp-command"),
        args: value("#mcp-args").split("\n").map((line) => line.trim()).filter(Boolean),
        env: {},
        url: value("#mcp-url"),
        headers,
        enabled: true,
        workspacePath: state.session?.workspace_path || null,
      },
    });
    render();
  };
  frag.append(addCard);
  return frag;
}

function linkPanel(labels) {
  const g = state.boot.gateway;
  const c = state.boot.claude;
  const u = state.boot.cursor;
  const frag = document.createDocumentFragment();

  const lfCard = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">LightFrame</span>
      <span class="status-tag ${g.lightframe_ready ? "ok" : "warn"}">${g.lightframe_ready ? "Prêt pour le scan" : "Port manuel"}</span>
    </div>
    <p class="muted">${esc(g.note)}</p>
    <div class="copy-row">
      <input class="field" readonly value="${esc(g.url)}">
      <button class="btn btn-secondary btn-sm" id="copy-gw">${esc(labels.copy)}</button>
    </div>
    <label class="switch-row">
      <span>Autoriser <code>127.0.0.1</code> sans clé API</span>
      <input class="switch" type="checkbox" id="loopback" ${g.allow_loopback_without_key ? "checked" : ""}>
    </label>
    <div class="grid-2">
      <label class="field-label">Port annoncé (0 = auto)<input class="field" id="announced" type="number" value="${g.announced_port || 0}"></label>
    </div>
    <div class="actions-row"><button class="btn btn-primary btn-sm" id="save-gw">${esc(labels.save)}</button></div>
  </div>`);
  lfCard.querySelector("#copy-gw").onclick = (event) => copyText(g.url, event.currentTarget);
  lfCard.querySelector("#save-gw").onclick = async () => {
    state.boot = await invoke("set_gateway", {
      form: {
        allowLoopbackWithoutKey: lfCard.querySelector("#loopback").checked,
        announcedPort: Number(value("#announced")) || 0,
      },
    });
    render();
  };

  const claudeCard = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">Claude Code</span>
      <span class="status-tag ${c.connected ? "ok" : ""}">${c.connected ? "Connecté" : "Cloud par défaut"}</span>
    </div>
    <label class="switch-row">
      <span>Connecter Claude Code à Velox (sauvegarde et restaure votre config)</span>
      <input class="switch" type="checkbox" id="claude" ${c.connected ? "checked" : ""}>
    </label>
    <p class="muted">${esc(c.settings_path)}</p>
    <div class="copy-row">
      <input class="field" readonly value="${esc(c.session_command)}">
      <button class="btn btn-secondary btn-sm" id="copy-claude">${esc(labels.copy)}</button>
    </div>
  </div>`);
  claudeCard.querySelector("#claude").onchange = async (event) => {
    state.boot = await invoke(event.target.checked ? "connect_claude" : "disconnect_claude");
    render();
  };
  claudeCard.querySelector("#copy-claude").onclick = (event) => copyText(c.session_command, event.currentTarget);

  const cursorCard = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">Cursor</span>
      <span class="status-tag ${u.running ? "ok" : (u.cloudflared_installed ? "" : "warn")}">
        ${u.running ? "Tunnel actif" : (u.cloudflared_installed ? "cloudflared prêt" : "cloudflared manquant")}
      </span>
    </div>
    <p class="muted">Les serveurs de Cursor ne peuvent pas joindre localhost : ils exigent une URL HTTPS publique protégée par jeton Bearer.</p>
    ${u.cloudflared_installed ? "" : `<a href="${esc(u.download_url)}" id="cf-link" class="muted">${esc(u.download_url)}</a>`}
    <label class="switch-row">
      <span>Activer le tunnel HTTPS pour Cursor</span>
      <input class="switch" type="checkbox" id="tunnel" ${u.running ? "checked" : ""}>
    </label>
    <label class="field-label">Override OpenAI Base URL
      <div class="copy-row">
        <input class="field" readonly value="${esc(u.openai_base)}">
        <button class="btn btn-secondary btn-sm" id="copy-base">${esc(labels.copy)}</button>
      </div>
    </label>
    <label class="field-label">OpenAI API Key (Bearer obligatoire)
      <div class="copy-row">
        <input class="field" readonly value="${esc(u.token)}">
        <button class="btn btn-secondary btn-sm" id="copy-key">${esc(labels.copy)}</button>
      </div>
    </label>
    <label class="field-label">Model ID
      <div class="copy-row">
        <input class="field" readonly value="${esc(u.model)}">
        <button class="btn btn-secondary btn-sm" id="copy-model">${esc(labels.copy)}</button>
      </div>
    </label>
    <div class="grid-2">
      <label class="field-label">Tunnel nommé Cloudflare<input class="field" id="named-name" value="${esc(u.named_name)}" placeholder="optionnel"></label>
      <label class="field-label">URL fixe<input class="field" id="named-url" value="${esc(u.named_url)}" placeholder="https://…"></label>
    </div>
    <div class="actions-row"><button class="btn btn-secondary btn-sm" id="save-cursor">${esc(labels.save)}</button></div>
  </div>`);
  cursorCard.querySelector("#tunnel").onchange = async (event) => {
    try {
      state.boot = await invoke(event.target.checked ? "start_cursor_tunnel" : "stop_cursor_tunnel");
      state.error = "";
    } catch (error) {
      state.error = String(error);
    }
    render();
  };
  cursorCard.querySelector("#copy-base").onclick = (event) => copyText(u.openai_base, event.currentTarget);
  cursorCard.querySelector("#copy-key").onclick = (event) => copyText(u.token, event.currentTarget);
  cursorCard.querySelector("#copy-model").onclick = (event) => copyText(u.model, event.currentTarget);
  cursorCard.querySelector("#save-cursor").onclick = async () => {
    state.boot = await invoke("save_cursor", { form: { namedUrl: value("#named-url"), namedName: value("#named-name") } });
    render();
  };
  const cfLink = cursorCard.querySelector("#cf-link");
  if (cfLink) cfLink.onclick = (event) => { event.preventDefault(); window.__TAURI__?.opener?.openUrl?.(u.download_url) || window.open(u.download_url); };

  frag.append(lfCard, claudeCard, cursorCard);
  return frag;
}

function generalPanel(labels) {
  const cfg = state.boot.config;
  const provider = cfg.web_search_provider || "duckduckgo";
  const frag = document.createDocumentFragment();

  const card = $(`<div class="card">
    <div class="grid-2">
      <label class="field-label">Thème
        <select class="select-field" id="theme">
          <option value="light">Clair (Apple)</option>
          <option value="dark">Sombre</option>
        </select>
      </label>
      <label class="field-label">Langue
        <select class="select-field" id="lang">
          <option value="fr">Français</option>
          <option value="en">English</option>
        </select>
      </label>
      <label class="field-label">Contexte par défaut<input class="field" id="g-ctx" type="number" value="${cfg.context_window || 0}"></label>
      <label class="field-label">Modèle par défaut<input class="field" id="g-model" value="${esc(pickedModel(state.boot.engine))}"></label>
    </div>
    <label class="field-label">Mémoire persistante<textarea class="area-field" id="memory" placeholder="Contexte permanent rappelé à chaque conversation…">${esc(cfg.personal_context || "")}</textarea></label>
    <label class="switch-row">
      <span>Lancement au démarrage</span>
      <input class="switch" type="checkbox" id="autostart" ${cfg.run_in_background ? "checked" : ""}>
    </label>
  </div>`);
  card.querySelector("#theme").value = cfg.theme === "dark" ? "dark" : "light";
  card.querySelector("#lang").value = cfg.language === "en" ? "en" : "fr";

  const webCard = $(`<div class="card">
    <div class="card-head">
      <span class="card-title">Recherche sur Internet</span>
      <span class="status-tag ${provider === "duckduckgo" || state.boot.web_search_has_key || cfg.web_search_searxng_url ? "ok" : "warn"}">
        ${esc(provider === "duckduckgo" ? "DuckDuckGo (prêt)" : provider)}
      </span>
    </div>
    <p class="muted">Activez le bouton Web dans la zone de message pour autoriser la recherche en ligne et la lecture de pages publiques.</p>
    <div class="grid-2">
      <label class="field-label">Moteur de recherche
        <select class="select-field" id="ws-provider">
          <option value="duckduckgo">DuckDuckGo (gratuit, sans clé)</option>
          <option value="brave">Brave Search API</option>
          <option value="tavily">Tavily API</option>
          <option value="searxng">SearXNG (auto-hébergé)</option>
        </select>
      </label>
      <label class="field-label">Clé API (Brave / Tavily)
        <input class="field" id="ws-key" type="password" placeholder="${state.boot.web_search_has_key ? "clé enregistrée (laisser vide pour conserver)" : "optionnelle pour DuckDuckGo"}">
      </label>
      <label class="field-label">URL SearXNG
        <input class="field" id="ws-searxng" value="${esc(cfg.web_search_searxng_url || "")}" placeholder="http://127.0.0.1:8888">
      </label>
    </div>
    <label class="switch-row">
      <span>Activer la recherche Web par défaut</span>
      <input class="switch" type="checkbox" id="ws-default" ${cfg.web_search_default ? "checked" : ""}>
    </label>
    ${state.webTestMsg ? `<p class="muted">${esc(state.webTestMsg)}</p>` : ""}
    <div class="actions-row">
      <button class="btn btn-primary" id="save-general">${esc(labels.save)}</button>
      <button class="btn btn-secondary" id="test-web">${esc(labels.test)}</button>
    </div>
  </div>`);
  webCard.querySelector("#ws-provider").value = provider;

  const saveAll = async () => {
    const wsDefault = webCard.querySelector("#ws-default").checked;
    state.boot = await invoke("save_general", {
      form: {
        theme: value("#theme"),
        language: value("#lang"),
        memory: value("#memory"),
        autostart: card.querySelector("#autostart").checked,
        contextWindow: Number(value("#g-ctx")) || 0,
        selectedModelId: value("#g-model"),
        webSearchDefault: wsDefault,
        webSearchProvider: value("#ws-provider"),
        webSearchApiKey: value("#ws-key") || null,
        webSearchSearxngUrl: value("#ws-searxng"),
      },
    });
    state.webSearch = wsDefault;
    applyTheme();
    render();
  };

  webCard.querySelector("#save-general").onclick = saveAll;
  webCard.querySelector("#test-web").onclick = async () => {
    await saveAll();
    const res = await invoke("test_web_search");
    state.webTestMsg = res.message;
    render();
  };

  frag.append(card, webCard);
  return frag;
}

function value(selector) {
  return document.querySelector(selector)?.value || "";
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
}

function wire() {
  document.getElementById("fold")?.addEventListener("click", () => { state.collapsed = true; render(); });
  document.getElementById("unfold")?.addEventListener("click", () => { state.collapsed = false; render(); });
  document.getElementById("open-settings")?.addEventListener("click", () => { state.settings = true; render(); });
  document.getElementById("status-settings")?.addEventListener("click", () => { state.tab = "engine"; state.settings = true; render(); });
  document.getElementById("new-chat")?.addEventListener("click", async () => openSession(await invoke("create_session", { projectId: null })));
  document.getElementById("search")?.addEventListener("input", (event) => { state.query = event.target.value; render(); });
  document.getElementById("add-project")?.addEventListener("click", async () => {
    const path = await invoke("pick_folder");
    if (!path) return;
    const defaultName = path.split(/[/\\]/).filter(Boolean).pop() || "Projet";
    const name = await askText(t().projectName, defaultName);
    if (name === null) return;
    const instructions = await askText(t().projectInstructions);
    if (instructions === null) return;
    await invoke("create_project_cmd", { project: { name: name || defaultName, instructions, workspacePath: path } });
    await boot(false);
  });
  document.getElementById("folder")?.addEventListener("click", async () => {
    if (!state.session) state.session = await invoke("create_session", { projectId: null });
    const path = await invoke("pick_folder");
    if (!path) return;
    state.session = await invoke("set_workspace", { sessionId: state.session.id, path });
    await boot(false);
  });
  document.getElementById("diffs")?.addEventListener("click", () => { state.diffs = !state.diffs; render(); });
  document.getElementById("attach")?.addEventListener("click", async () => {
    const doc = await invoke("import_attachment");
    if (!doc) return;
    state.attachments.push(doc);
    render();
  });
  document.getElementById("web-toggle")?.addEventListener("click", () => {
    state.webSearch = !state.webSearch;
    render();
  });
  document.getElementById("approval-mode")?.addEventListener("change", async (event) => {
    state.boot.config.approval_mode = await invoke("set_approval_mode", { mode: event.target.value });
    const waiting = state.approval;
    if (waiting) {
      const needed = await invoke("approval_still_needed", { tool: waiting.tool, command: waiting.arguments?.command ?? null });
      if (!needed && state.approval === waiting) {
        await invoke("respond_approval", { id: waiting.id, decision: "allow_once" });
        state.approval = null;
      }
    }
    render();
  });
  document.getElementById("direct-edits")?.addEventListener("click", async () => {
    state.boot.config.auto_apply_edits = await invoke("set_direct_edits", { enabled: !state.boot.config.auto_apply_edits });
    render();
  });
  document.getElementById("messages")?.addEventListener("click", (event) => {
    const link = event.target.closest?.("a[data-external-link]");
    if (!link) return;
    event.preventDefault();
    const url = link.getAttribute("data-external-link");
    if (url) {
      window.__TAURI__?.opener?.openUrl?.(url) || window.open(url, "_blank", "noopener,noreferrer");
    }
  });
  document.getElementById("model")?.addEventListener("change", async (event) => {
    if (!event.target.value) return;
    state.boot = await invoke("save_general", {
      form: {
        theme: state.boot.config.theme,
        language: state.boot.config.language,
        memory: state.boot.config.personal_context,
        autostart: state.boot.config.run_in_background,
        contextWindow: state.boot.config.context_window,
        selectedModelId: event.target.value,
      },
    });
    render();
  });

  const promptEl = document.getElementById("prompt");
  if (promptEl) {
    autoResize(promptEl);
    promptEl.addEventListener("input", () => {
      state.draft = promptEl.value;
      warmModel();
      autoResize(promptEl);
    });
    promptEl.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        document.getElementById("composer")?.requestSubmit();
      }
    });
  }

  document.getElementById("composer")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.streaming) {
      const text = state.draft.trim();
      // The square with an empty box stops; text typed while Velox works waits
      // its turn instead of cutting the running answer.
      if (!text) { await invoke("stop_generation"); return; }
      state.queued = { prompt: text, attachments: [...state.attachments] };
      state.draft = "";
      state.attachments = [];
      render();
      return;
    }
    const promptText = state.draft.trim();
    if (!promptText) return;
    const attachments = [...state.attachments];
    state.draft = "";
    state.attachments = [];
    await runTurn(promptText, attachments);
  });
}

async function runTurn(promptText, attachments) {
  if (!state.session) state.session = await invoke("create_session", { projectId: null });
  state.streaming = true;
  state.live = "";
  state.thinking = "";
  state.tools = [];
  state.error = "";
  state.session.messages.push({ role: "user", content: promptText });
  render();
  requestAnimationFrame(() => scrollMessagesToBottom(true));
  try {
    state.session = await invoke("send_message", {
      input: {
        sessionId: state.session.id,
        prompt: promptText,
        attachments,
        webSearchEnabled: Boolean(state.webSearch),
      },
    });
    await boot(false);
  } catch (error) {
    state.error = String(error);
  } finally {
    state.streaming = false;
    state.approval = null;
    render();
  }
  if (state.queued) {
    const next = state.queued;
    state.queued = null;
    await runTurn(next.prompt, next.attachments);
  }
}

function openSession(session) {
  state.session = session;
  state.live = "";
  state.streaming = false;
  state.diffs = false;
  render();
}

// Files dropped anywhere on the window join the message being written.
function listenForDroppedFiles() {
  const overlay = $(`<div class="drop-overlay" aria-hidden="true"><div class="drop-card">${icons.plus}<span></span></div></div>`);
  document.body.append(overlay);
  const show = (visible) => {
    overlay.querySelector("span").textContent = t().dropHere;
    overlay.classList.toggle("visible", visible);
  };
  const { listen } = window.__TAURI__.event;
  listen("tauri://drag-enter", () => show(true));
  listen("tauri://drag-leave", () => show(false));
  listen("tauri://drag-drop", async (event) => {
    show(false);
    const paths = event.payload?.paths || [];
    if (!paths.length) return;
    const files = await invoke("import_dropped", { paths });
    const failed = files.filter((file) => file.error);
    state.attachments.push(...files.filter((file) => file.document).map((file) => file.document));
    state.error = failed.map((file) => `${t().dropFailed} ${file.name} : ${file.error}`).join("\n");
    render();
  });
}

async function mainStart() {
  if (!window.__TAURI__) {
    document.getElementById("app").textContent = "Ouvre Velox dans sa fenêtre, pas dans un navigateur.";
    return;
  }
  listenForDroppedFiles();
  await window.__TAURI__.event.listen("velox://agent", (event) => {
    const data = event.payload;
    if (data.type === "thinking_delta") state.thinking += data.text;
    if (data.type === "content_delta") state.live += data.text;
    if (data.type === "tool_call_start") state.tools.push({ name: data.name, arguments: data.arguments, pending: true });
    if (data.type === "tool_call_result") {
      const started = state.tools.find((tool) => tool.pending && tool.name === data.name);
      const finished = { result: data.result, is_error: data.is_error, pending: false };
      if (started) Object.assign(started, finished);
      else state.tools.push({ name: data.name, ...finished });
    }
    if (data.type === "approval_required") state.approval = data;
    if (data.type === "turn_finished") {
      const tps = data.tokens_per_sec ? `${data.tokens_per_sec.toFixed(1)} tok/s` : "";
      state.stats = [tps, data.prompt_tokens ? `${data.prompt_tokens} in` : "", data.completion_tokens ? `${data.completion_tokens} out` : ""]
        .filter(Boolean)
        .join(" · ");
    }
    if (state.streaming) updateLiveBubble();
  });
  await window.__TAURI__.event.listen("velox://update-available", (event) => showUpdate(event.payload));
  await window.__TAURI__.event.listen("velox://update-progress", (event) => showUpdateProgress(event.payload));
  await boot(false);
}

mainStart().catch((error) => {
  document.getElementById("app").textContent = String(error);
});
