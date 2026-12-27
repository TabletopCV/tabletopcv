// SPDX-License-Identifier: Apache-2.0
// Shared color-scheme toggle for hosted pages that do not load /site.js (/demo/, /inspect/).
// Syncs light/dark preference across every tabletop.cv route via localStorage["color-scheme"].

const THEME_STORE = "color-scheme";

function readStoredScheme() {
  try {
    const val = localStorage.getItem(THEME_STORE);
    return val === "dark" || val === "light" ? val : null;
  } catch {
    return null;
  }
}

function applyColorScheme(stored) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (stored === "dark" || stored === "light") {
    if (meta) meta.setAttribute("content", stored);
    document.documentElement.dataset.theme = stored;
  } else {
    if (meta) meta.setAttribute("content", "light dark");
    delete document.documentElement.dataset.theme;
  }
}

const button = document.getElementById("theme-toggle");
const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
let activeOverride = readStoredScheme();
applyColorScheme(activeOverride);

if (button) {
  button.addEventListener("click", () => {
    const system = systemDark.matches ? "dark" : "light";
    const rendered = activeOverride ?? system;
    const target = rendered === "dark" ? "light" : "dark";
    if (target === system) {
      activeOverride = null;
      try {
        localStorage.removeItem(THEME_STORE);
      } catch {
        // Storage blocked; keep in-memory reset.
      }
    } else {
      activeOverride = target;
      try {
        localStorage.setItem(THEME_STORE, target);
      } catch {
        // Storage blocked; apply for current session.
      }
    }
    applyColorScheme(activeOverride);
  });
}

window.addEventListener("storage", (event) => {
  if (event.key !== THEME_STORE) return;
  activeOverride = readStoredScheme();
  applyColorScheme(activeOverride);
});
