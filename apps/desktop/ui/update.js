const texts = {
  fr: {
    title: (version) => `Velox ${version} est disponible`,
    later: "Plus tard",
    install: "Mettre à jour",
    retry: "Réessayer",
    downloading: "Téléchargement…",
    failed: "La mise à jour n'a pas abouti",
  },
  en: {
    title: (version) => `Velox ${version} is available`,
    later: "Later",
    install: "Update",
    retry: "Try again",
    downloading: "Downloading…",
    failed: "The update did not complete",
  },
};

const labels = () => texts[document.documentElement.lang === "en" ? "en" : "fr"];

/** Version put off with "Later": offered again at the next launch, or when a newer one is out. */
let postponedVersion = null;
let toast = null;
let installing = false;

/** Shows the update toast, or refreshes it when a newer version came out meanwhile. */
export function showUpdate(info) {
  if (installing || info.version === postponedVersion) return;
  toast?.remove();
  toast = document.createElement("div");
  toast.className = "update-toast";
  toast.setAttribute("role", "alert");

  const text = document.createElement("div");
  text.className = "update-text";
  const title = document.createElement("b");
  title.textContent = labels().title(info.version);
  const notes = document.createElement("span");
  notes.textContent = info.notes || "";
  text.append(title, notes);

  const later = button("btn btn-ghost btn-sm", labels().later, () => {
    postponedVersion = info.version;
    toast.remove();
    toast = null;
  });
  const install = button("btn btn-primary btn-sm", labels().install, () => startInstall(notes, install, later));

  const bar = document.createElement("i");
  bar.className = "update-bar";
  toast.append(text, later, install, bar);
  document.body.append(toast);
}

export function showUpdateProgress({ downloaded, total }) {
  if (toast && total) toast.style.setProperty("--progress", `${Math.round((downloaded / total) * 100)}%`);
}

function button(className, label, onClick) {
  const node = document.createElement("button");
  node.type = "button";
  node.className = className;
  node.textContent = label;
  node.onclick = onClick;
  return node;
}

/** The app restarts by itself at the end, so this only returns after a failure. */
async function startInstall(notes, install, later) {
  installing = true;
  install.disabled = true;
  later.disabled = true;
  notes.textContent = labels().downloading;
  try {
    await window.__TAURI__.core.invoke("install_update");
  } catch (error) {
    notes.textContent = `${labels().failed} : ${error}`;
    install.textContent = labels().retry;
  } finally {
    installing = false;
    install.disabled = false;
    later.disabled = false;
  }
}
