# SPDX-License-Identifier: Apache-2.0
"""Built-in zero-build Obsidian UIs for ``tabletopcv bridge`` (``/overlay`` and ``/desk``).

Served with strict same-origin CSP (no inline scripts or styles, zero ``innerHTML``) using
Palette #1 exclusively: obsidian ``#0B0A10`` / ``#14121B`` / ``#F7F4FA``, violet ``#C4B5FD``
(locked), rose ``#FF6B9D`` (held or alert), and cyan ``#5CE1E6`` (rotated or tapped).
"""

from __future__ import annotations

from html import escape

OVERLAY_CSS = """/* SPDX-License-Identifier: Apache-2.0 */
:root {
  --bg: #0B0A10;
  --surface: #14121B;
  --ink: #F7F4FA;
  --muted: #B9B2C8;
  --subtle: #847B96;
  --violet: #C4B5FD;
  --violet-glow: rgba(196, 181, 253, 0.28);
  --rose: #FF6B9D;
  --cyan: #5CE1E6;
}

* {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  width: 100vw;
  height: 100vh;
  overflow: hidden;
  background: transparent;
  color: var(--ink);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}

.stage {
  position: fixed;
  inset: 0;
  padding: 36px;
  display: flex;
  pointer-events: none;
}

.stage[data-corner="bl"] {
  align-items: flex-end;
  justify-content: flex-start;
}

.stage[data-corner="br"] {
  align-items: flex-end;
  justify-content: flex-end;
}

.stage[data-corner="tl"] {
  align-items: flex-start;
  justify-content: flex-start;
}

.stage[data-corner="tr"] {
  align-items: flex-start;
  justify-content: flex-end;
}

.spotlight-anchor {
  transform-origin: bottom left;
  transform: scale(var(--overlay-scale, 1));
}

.stage[data-corner="br"] .spotlight-anchor {
  transform-origin: bottom right;
}

.stage[data-corner="tl"] .spotlight-anchor {
  transform-origin: top left;
}

.stage[data-corner="tr"] .spotlight-anchor {
  transform-origin: top right;
}

.card-shell {
  position: relative;
  width: 316px;
  max-width: 42vw;
  padding: 12px;
  border-radius: 16px;
  background: rgba(11, 10, 16, 0.90);
  border: 1px solid rgba(196, 181, 253, 0.34);
  box-shadow:
    0 22px 60px rgba(0, 0, 0, 0.62),
    0 0 0 1px rgba(196, 181, 253, 0.08),
    0 0 36px var(--violet-glow);
  backdrop-filter: blur(14px);
  opacity: 0;
  transform: translate3d(0, 22px, 0) scale(0.94);
  transition:
    opacity 220ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 260ms cubic-bezier(0.22, 1, 0.36, 1);
  will-change: transform, opacity;
}

.stage[data-corner="tl"] .card-shell,
.stage[data-corner="tr"] .card-shell {
  transform: translate3d(0, -22px, 0) scale(0.94);
}

.card-shell.is-visible {
  opacity: 1;
  transform: translate3d(0, 0, 0) scale(1);
}

.corner-bracket {
  position: absolute;
  width: 16px;
  height: 16px;
  border-color: var(--violet);
  border-style: solid;
  border-width: 0;
  pointer-events: none;
}

.corner-tl {
  top: -1px;
  left: -1px;
  border-top-width: 2.5px;
  border-left-width: 2.5px;
  border-top-left-radius: 16px;
}

.corner-tr {
  top: -1px;
  right: -1px;
  border-top-width: 2.5px;
  border-right-width: 2.5px;
  border-top-right-radius: 16px;
}

.corner-bl {
  bottom: -1px;
  left: -1px;
  border-bottom-width: 2.5px;
  border-left-width: 2.5px;
  border-bottom-left-radius: 16px;
}

.corner-br {
  bottom: -1px;
  right: -1px;
  border-bottom-width: 2.5px;
  border-right-width: 2.5px;
  border-bottom-right-radius: 16px;
}

.art-frame {
  width: 100%;
  border-radius: 10px;
  overflow: hidden;
  background: var(--surface);
  border: 1px solid rgba(247, 244, 250, 0.10);
  display: flex;
  align-items: center;
  justify-content: center;
}

.art-image {
  display: block;
  width: 100%;
  height: auto;
  max-height: 390px;
  object-fit: contain;
}

.art-fallback {
  width: 100%;
  min-height: 132px;
  padding: 20px 16px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 8px;
  background: radial-gradient(circle at 20% 10%, rgba(196, 181, 253, 0.18), rgba(20, 18, 27, 0.96) 72%);
}

.art-fallback-game {
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--violet);
  font-weight: 600;
}

.art-fallback-name {
  font-size: 20px;
  line-height: 1.2;
  font-weight: 700;
  color: var(--ink);
  word-break: break-word;
}

.meta {
  margin-top: 10px;
  padding: 0 2px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.meta-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}

.card-name {
  font-size: 15px;
  font-weight: 650;
  color: var(--ink);
  line-height: 1.25;
}

.card-id {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11px;
  color: var(--violet);
  background: rgba(196, 181, 253, 0.12);
  border: 1px solid rgba(196, 181, 253, 0.25);
  border-radius: 6px;
  padding: 2px 6px;
  white-space: nowrap;
  flex-shrink: 0;
}

.attribution {
  font-size: 10px;
  color: var(--subtle);
  line-height: 1.3;
  pointer-events: auto;
}

.attribution a {
  color: var(--muted);
  text-decoration: none;
}

.attribution a:hover {
  color: var(--violet);
  text-decoration: underline;
}
"""

OVERLAY_JS = """// SPDX-License-Identifier: Apache-2.0
(function () {
  "use strict";

  const params = new URLSearchParams(window.location.search);
  const rawCorner = (params.get("corner") || "bl").toLowerCase();
  const corner = ["bl", "br", "tl", "tr"].includes(rawCorner) ? rawCorner : "bl";
  const parsedScale = Number.parseFloat(params.get("scale") || "1");
  const scale = Number.isFinite(parsedScale) ? Math.min(2.0, Math.max(0.5, parsedScale)) : 1.0;

  const stage = document.getElementById("stage");
  const anchor = document.getElementById("anchor");
  if (!stage || !anchor) return;

  stage.dataset.corner = corner;
  anchor.style.setProperty("--overlay-scale", String(scale));

  let activeCardEl = null;
  let activeKey = "";
  let gameLabel = "";
  let hideTimer = null;
  let disconnectTimer = null;
  let reconnectTimer = null;
  let reconnectDelayMs = 1000;
  let lastSeq = 0;
  let closedByPage = false;

  function isSafeHttpsUrl(value) {
    if (typeof value !== "string" || !value.startsWith("https://")) return false;
    try {
      const parsed = new URL(value);
      return parsed.protocol === "https:";
    } catch (_) {
      return false;
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function buildFallback(spot) {
    const box = el("div", "art-fallback");
    if (gameLabel) {
      box.appendChild(el("div", "art-fallback-game", gameLabel));
    }
    box.appendChild(el("div", "art-fallback-name", spot.name || spot.cardId));
    return box;
  }

  function buildCardShell(spot) {
    const shell = el("div", "card-shell");
    shell.appendChild(el("div", "corner-bracket corner-tl"));
    shell.appendChild(el("div", "corner-bracket corner-tr"));
    shell.appendChild(el("div", "corner-bracket corner-bl"));
    shell.appendChild(el("div", "corner-bracket corner-br"));

    const artFrame = el("div", "art-frame");
    if (isSafeHttpsUrl(spot.artUrl)) {
      const img = document.createElement("img");
      img.className = "art-image";
      img.alt = spot.name || spot.cardId || "Card";
      img.decoding = "async";
      img.referrerPolicy = "no-referrer";
      img.addEventListener("error", function () {
        artFrame.replaceChildren(buildFallback(spot));
      }, { once: true });
      img.src = spot.artUrl;
      artFrame.appendChild(img);
    } else {
      artFrame.appendChild(buildFallback(spot));
    }
    shell.appendChild(artFrame);

    const meta = el("div", "meta");
    const top = el("div", "meta-top");
    top.appendChild(el("div", "card-name", spot.name || spot.cardId));
    top.appendChild(el("div", "card-id", spot.cardId));
    meta.appendChild(top);

    if (typeof spot.artAttribution === "string" && spot.artAttribution.trim()) {
      const attr = el("div", "attribution");
      if (isSafeHttpsUrl(spot.artAttributionUrl)) {
        const link = el("a", "", spot.artAttribution.trim());
        link.href = spot.artAttributionUrl;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        attr.appendChild(link);
      } else {
        attr.textContent = spot.artAttribution.trim();
      }
      meta.appendChild(attr);
    }
    shell.appendChild(meta);
    return shell;
  }

  function renderSpotlight(spot) {
    if (hideTimer !== null) {
      window.clearTimeout(hideTimer);
      hideTimer = null;
    }

    if (!spot || !spot.cardId) {
      activeKey = "";
      if (activeCardEl) {
        const dying = activeCardEl;
        activeCardEl = null;
        dying.classList.remove("is-visible");
        hideTimer = window.setTimeout(function () {
          if (dying.parentNode === anchor) anchor.removeChild(dying);
          hideTimer = null;
        }, 280);
      }
      return;
    }

    const nextKey = [spot.cardId, spot.name || "", spot.artUrl || "", spot.setAt || ""].join("|");
    if (nextKey === activeKey && activeCardEl) return;
    activeKey = nextKey;

    const shell = buildCardShell(spot);
    anchor.replaceChildren(shell);
    activeCardEl = shell;
    window.requestAnimationFrame(function () {
      if (activeCardEl === shell) {
        shell.classList.add("is-visible");
      }
    });
  }

  function handleEvent(raw) {
    let ev;
    try {
      ev = JSON.parse(raw);
    } catch (_) {
      return;
    }
    if (!ev || ev.schemaVersion !== 1 || !ev.payload) return;
    if (typeof ev.seq !== "number" || ev.seq <= lastSeq) return;
    lastSeq = ev.seq;
    if (disconnectTimer !== null) {
      window.clearTimeout(disconnectTimer);
      disconnectTimer = null;
    }
    if (ev.kind === "table.snapshot") {
      if (typeof ev.payload.displayName === "string") gameLabel = ev.payload.displayName;
      renderSpotlight(ev.payload.spotlight || null);
    } else if (ev.kind === "card.spotlight") {
      renderSpotlight(ev.payload.spotlight || null);
    }
  }

  function scheduleReconnect() {
    if (closedByPage || reconnectTimer !== null) return;
    const delay = reconnectDelayMs;
    reconnectDelayMs = Math.min(10000, reconnectDelayMs * 2);
    reconnectTimer = window.setTimeout(function () {
      reconnectTimer = null;
      connect();
    }, delay);
  }

  let activeSource = null;

  function connect() {
    if (closedByPage) return;
    if (activeSource) activeSource.close();
    const source = new EventSource("/events");
    activeSource = source;
    source.addEventListener("open", function () {
      lastSeq = 0;
      reconnectDelayMs = 1000;
      if (disconnectTimer !== null) {
        window.clearTimeout(disconnectTimer);
        disconnectTimer = null;
      }
    });
    source.addEventListener("table.snapshot", function (e) { handleEvent(e.data); });
    source.addEventListener("card.spotlight", function (e) { handleEvent(e.data); });
    source.addEventListener("error", function () {
      if (disconnectTimer === null) {
        disconnectTimer = window.setTimeout(function () {
          disconnectTimer = null;
          renderSpotlight(null);
        }, 3000);
      }
      if (source.readyState === EventSource.CLOSED) {
        scheduleReconnect();
      }
    });
  }

  window.addEventListener("pagehide", function () {
    closedByPage = true;
    if (disconnectTimer !== null) window.clearTimeout(disconnectTimer);
    if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
    if (activeSource) {
      activeSource.close();
      activeSource = null;
    }
  });

  connect();
})();
"""

DESK_CSS = """/* SPDX-License-Identifier: Apache-2.0 */
:root {
  --bg: #0B0A10;
  --surface: #14121B;
  --elevated: #1C1926;
  --ink: #F7F4FA;
  --muted: #B9B2C8;
  --subtle: #847B96;
  --border: rgba(196, 181, 253, 0.16);
  --border-dim: rgba(247, 244, 250, 0.08);
  --violet: #C4B5FD;
  --violet-soft: rgba(196, 181, 253, 0.14);
  --violet-glow: rgba(196, 181, 253, 0.24);
  --rose: #FF6B9D;
  --rose-soft: rgba(255, 107, 157, 0.14);
  --cyan: #5CE1E6;
  --cyan-soft: rgba(92, 225, 230, 0.14);
}

* {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  min-height: 100vh;
  background: var(--bg);
  color: var(--ink);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}

.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

.shell {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
  max-width: 1640px;
  margin: 0 auto;
  padding: 16px 20px 24px;
  gap: 16px;
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}

.brand-mark {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  border: 1.5px solid var(--violet);
  background: var(--violet-soft);
  display: grid;
  place-items: center;
  color: var(--violet);
  font-size: 13px;
  font-weight: 700;
}

.brand-title {
  margin: 0;
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.01em;
}

.brand-sub {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
}

.status-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: var(--rose);
  box-shadow: 0 0 8px rgba(255, 107, 157, 0.55);
}

.status-dot.is-online {
  background: var(--violet);
  box-shadow: 0 0 8px rgba(196, 181, 253, 0.65);
}

.status-dot.is-cam {
  background: var(--cyan);
  box-shadow: 0 0 8px rgba(92, 225, 230, 0.65);
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.02em;
  border: 1px solid var(--border);
  color: var(--muted);
  background: rgba(255, 255, 255, 0.03);
}

.pill-violet {
  color: var(--violet);
  border-color: rgba(196, 181, 253, 0.35);
  background: var(--violet-soft);
}

.pill-cyan {
  color: var(--cyan);
  border-color: rgba(92, 225, 230, 0.38);
  background: var(--cyan-soft);
}

.pill-rose {
  color: var(--rose);
  border-color: rgba(255, 107, 157, 0.38);
  background: var(--rose-soft);
}

.top-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.obs-url-box {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 6px 4px 10px;
  background: var(--bg);
  border: 1px solid var(--border-dim);
  border-radius: 10px;
}

.obs-url {
  font-size: 12px;
  color: var(--muted);
  max-width: 260px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

button,
.btn-link,
select,
input,
textarea {
  font-family: inherit;
  font-size: 12px;
  color: var(--ink);
}

button,
.btn-link {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 7px 12px;
  border-radius: 9px;
  border: 1px solid var(--border);
  background: var(--elevated);
  cursor: pointer;
  font-weight: 600;
  text-decoration: none;
  transition: border-color 140ms ease, background-color 140ms ease, transform 100ms ease;
}

button:hover,
.btn-link:hover {
  border-color: rgba(196, 181, 253, 0.48);
  background: #242033;
}

button:active {
  transform: translateY(1px);
}

button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible,
.btn-link:focus-visible {
  outline: 2px solid var(--violet);
  outline-offset: 2px;
}

.btn-primary {
  background: var(--violet);
  color: #0B0A10;
  border-color: var(--violet);
}

.btn-primary:hover {
  background: #D6CCFE;
  border-color: #D6CCFE;
}

.btn-cyan {
  border-color: rgba(92, 225, 230, 0.45);
  color: var(--cyan);
  background: var(--cyan-soft);
}

.btn-cyan:hover {
  background: rgba(92, 225, 230, 0.22);
  border-color: var(--cyan);
}

.btn-rose {
  border-color: rgba(255, 107, 157, 0.45);
  color: var(--rose);
  background: var(--rose-soft);
}

.btn-rose:hover {
  background: rgba(255, 107, 157, 0.22);
  border-color: var(--rose);
}

.btn-sm {
  padding: 4px 9px;
  font-size: 11px;
  border-radius: 7px;
}

select,
input[type="text"],
input[type="number"],
textarea {
  background: var(--bg);
  border: 1px solid var(--border-dim);
  border-radius: 8px;
  padding: 6px 9px;
  color: var(--ink);
}

textarea {
  resize: vertical;
  min-height: 76px;
  line-height: 1.4;
}

.workspace {
  display: grid;
  grid-template-columns: minmax(0, 1.85fr) minmax(300px, 1fr);
  gap: 16px;
  align-items: stretch;
}

@media (max-width: 1080px) {
  .workspace {
    grid-template-columns: 1fr;
  }
}

.panel {
  background: var(--surface);
  border: 1px solid var(--border-dim);
  border-radius: 14px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.panel-title {
  margin: 0;
  font-size: 13px;
  font-weight: 650;
  letter-spacing: 0.01em;
}

.panel-hint {
  font-size: 11px;
  color: var(--subtle);
}

.table-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 12px;
  overflow: hidden;
  background-color: #0D0B14;
  background-image:
    radial-gradient(circle at 50% 50%, rgba(196, 181, 253, 0.07), transparent 68%),
    linear-gradient(to right, rgba(247, 244, 250, 0.035) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(247, 244, 250, 0.035) 1px, transparent 1px);
  background-size: 100% 100%, 8.333% 100%, 100% 11.111%;
  border: 1px solid var(--border);
}

.table-empty {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  color: var(--subtle);
  text-align: center;
  padding: 20px;
  pointer-events: none;
}

.table-empty-title {
  font-size: 13px;
  color: var(--muted);
  font-weight: 600;
}

.exclude-rect {
  position: absolute;
  border: 1px dashed rgba(185, 178, 200, 0.36);
  background: rgba(11, 10, 16, 0.42);
  border-radius: 6px;
  pointer-events: none;
}

.exclude-tag {
  position: absolute;
  top: 4px;
  left: 6px;
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--subtle);
}

.hand-box {
  position: absolute;
  border: 1.5px solid rgba(255, 107, 157, 0.55);
  background: rgba(255, 107, 157, 0.10);
  border-radius: 8px;
  pointer-events: none;
}

.table-card {
  position: absolute;
  z-index: 5;
  border: 1.5px solid var(--violet);
  border-radius: 8px;
  background: rgba(20, 18, 27, 0.92);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.52), 0 0 18px var(--violet-glow);
  padding: 4px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 3px;
  cursor: pointer;
  overflow: hidden;
  transition: transform 140ms ease, box-shadow 140ms ease, border-color 140ms ease;
}

.table-card:hover {
  z-index: 12;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.65), 0 0 24px rgba(196, 181, 253, 0.45);
}

.table-card.is-tapped {
  border-color: var(--cyan);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.52), 0 0 18px rgba(92, 225, 230, 0.24);
}

.table-card.is-held {
  border-color: var(--rose);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.52), 0 0 18px rgba(255, 107, 157, 0.28);
}

.table-card.is-spotlight {
  border-color: var(--violet);
  box-shadow: 0 0 0 2px var(--violet), 0 0 28px rgba(196, 181, 253, 0.55);
  z-index: 10;
}

.table-card.is-suppressed {
  opacity: 0.42;
  border-style: dashed;
  border-color: var(--rose);
}

.table-card.is-suspect {
  border-style: dashed;
  border-color: var(--rose);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.52), 0 0 18px rgba(255, 107, 157, 0.28);
}

.table-stage.is-drawing-roi {
  cursor: crosshair;
  touch-action: none;
  user-select: none;
}

.table-stage.is-drawing-roi .table-card {
  pointer-events: none;
}

.roi-dim {
  position: absolute;
  background: rgba(11, 10, 16, 0.56);
  pointer-events: none;
  z-index: 3;
}

.table-roi-box {
  position: absolute;
  border: 1.5px dashed var(--violet);
  border-radius: 6px;
  pointer-events: none;
  z-index: 4;
  box-shadow: 0 0 0 1px rgba(196, 181, 253, 0.14);
}

.table-roi-tag {
  position: absolute;
  top: 4px;
  left: 6px;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 9px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--violet);
  background: rgba(11, 10, 16, 0.82);
}

.roi-preview-box {
  position: absolute;
  border: 2px dashed var(--cyan);
  background: rgba(92, 225, 230, 0.12);
  border-radius: 6px;
  pointer-events: none;
  z-index: 20;
}

.seat-divider-lr {
  position: absolute;
  border-left: 1px dashed rgba(196, 181, 253, 0.28);
  pointer-events: none;
  z-index: 2;
}

.seat-divider-tb {
  position: absolute;
  border-top: 1px dashed rgba(196, 181, 253, 0.28);
  pointer-events: none;
  z-index: 2;
}

.table-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.layout-group {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  padding: 3px;
  border-radius: 10px;
  background: var(--bg);
  border: 1px solid var(--border-dim);
}

.layout-btn {
  padding: 4px 9px;
  font-size: 11px;
  border-radius: 7px;
  border-color: transparent;
  background: transparent;
  color: var(--muted);
}

.layout-btn:hover {
  color: var(--ink);
  background: var(--elevated);
  border-color: var(--border);
}

.layout-btn.is-active {
  color: var(--violet);
  background: var(--violet-soft);
  border-color: rgba(196, 181, 253, 0.45);
}

.suggestion-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 11px;
  border-radius: 9px;
  background: var(--violet-soft);
  border: 1px solid rgba(196, 181, 253, 0.32);
  font-size: 12px;
  color: var(--ink);
}

.is-hidden {
  display: none;
}

.table-card-img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  border-radius: 4px;
  pointer-events: none;
}

.table-card-label {
  position: absolute;
  left: 3px;
  right: 3px;
  bottom: 3px;
  padding: 2px 5px;
  border-radius: 4px;
  background: rgba(11, 10, 16, 0.86);
  color: var(--ink);
  font-size: 10px;
  font-weight: 600;
  line-height: 1.2;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  text-align: center;
  pointer-events: none;
}

.table-card-tile {
  padding: 4px;
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 2px;
  align-items: center;
  justify-content: center;
}

.table-card-tile-name {
  font-size: 11px;
  font-weight: 650;
  line-height: 1.15;
  color: var(--ink);
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.table-card-tile-id {
  font-size: 9px;
  color: var(--violet);
}

.table-card-badge {
  position: absolute;
  top: 3px;
  left: 3px;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  pointer-events: none;
  background: rgba(11, 10, 16, 0.88);
}

.badge-violet {
  color: var(--violet);
  border: 1px solid rgba(196, 181, 253, 0.5);
}

.badge-cyan {
  color: var(--cyan);
  border: 1px solid rgba(92, 225, 230, 0.55);
}

.badge-rose {
  color: var(--rose);
  border: 1px solid rgba(255, 107, 157, 0.55);
}

.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  font-size: 11px;
  color: var(--muted);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.swatch {
  width: 9px;
  height: 9px;
  border-radius: 3px;
}

.swatch-violet { background: var(--violet); }
.swatch-cyan { background: var(--cyan); }
.swatch-rose { background: var(--rose); }

.rail-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 520px;
  overflow-y: auto;
  padding-right: 2px;
}

.rail-empty {
  padding: 28px 14px;
  text-align: center;
  color: var(--subtle);
  font-size: 12px;
  border: 1px dashed var(--border-dim);
  border-radius: 10px;
}

.rail-item {
  display: grid;
  grid-template-columns: 48px minmax(0, 1fr);
  gap: 10px;
  padding: 9px;
  border-radius: 10px;
  background: var(--elevated);
  border: 1px solid var(--border-dim);
  align-items: start;
}

.rail-item.is-spotlight {
  border-color: rgba(196, 181, 253, 0.55);
  box-shadow: 0 0 18px rgba(196, 181, 253, 0.14);
}

.rail-item.is-suppressed {
  opacity: 0.6;
}

.rail-thumb {
  width: 48px;
  height: 64px;
  border-radius: 6px;
  background: var(--bg);
  border: 1px solid var(--border-dim);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  font-size: 9px;
  color: var(--violet);
  text-align: center;
  padding: 2px;
}

.rail-thumb img {
  width: 100%;
  height: 100%;
  object-fit: contain;
}

.rail-body {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.rail-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}

.rail-name {
  font-size: 13px;
  font-weight: 650;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.rail-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: center;
  font-size: 11px;
  color: var(--muted);
}

.ext-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.ext-chip {
  font-size: 10px;
  color: var(--muted);
  background: var(--bg);
  border: 1px solid var(--border-dim);
  border-radius: 5px;
  padding: 1px 5px;
}

.rail-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.controls-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
}

@media (max-width: 1080px) {
  .controls-grid {
    grid-template-columns: 1fr;
  }
}

.spot-preview {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px;
  border-radius: 10px;
  background: var(--bg);
  border: 1px solid var(--border-dim);
  min-height: 76px;
}

.spot-preview.is-live {
  border-color: rgba(196, 181, 253, 0.45);
}

.spot-preview-info {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
  flex: 1;
}

.row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.field-label {
  font-size: 11px;
  color: var(--muted);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.toggle {
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  user-select: none;
  font-size: 12px;
  font-weight: 600;
}

.toggle input {
  accent-color: var(--violet);
  width: 15px;
  height: 15px;
  cursor: pointer;
}

.cam-banner {
  font-size: 11px;
  color: var(--rose);
  min-height: 14px;
}

.cam-banner.is-active {
  color: var(--cyan);
}

.hidden-media {
  position: fixed;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  left: -9999px;
}

.table-stage.is-drag-over {
  border-color: var(--violet);
  border-style: dashed;
  box-shadow: inset 0 0 0 2px rgba(196, 181, 253, 0.35), 0 0 28px var(--violet-glow);
}

.clip-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 11px;
  border-radius: 9px;
  background: var(--bg);
  border: 1px solid rgba(92, 225, 230, 0.32);
}

.clip-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.clip-name {
  font-size: 12px;
  font-weight: 600;
  color: var(--cyan);
  max-width: 280px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chapters-preview {
  margin: 0;
  padding: 10px 12px;
  border-radius: 9px;
  background: var(--bg);
  border: 1px solid var(--border-dim);
  color: var(--ink);
  font-size: 12px;
  line-height: 1.5;
  max-height: 220px;
  overflow: auto;
  white-space: pre-wrap;
  word-break: break-word;
}

.chapters-preview.is-empty {
  color: var(--subtle);
}
"""

DESK_JS = """// SPDX-License-Identifier: Apache-2.0
(function () {
  "use strict";

  let state = null;
  let camStream = null;
  let camTimer = null;
  let camInFlight = false;
  let camStarting = false;
  let camSession = 0;
  let clipObjectUrl = null;
  let clipActive = false;
  let clipTimer = null;
  let clipInFlight = false;
  let clipSeekPushPending = false;
  let clipSession = 0;
  let clipLoadGen = 0;
  let cancelPendingClipLoad = null;
  let clipName = "";
  let photoGen = 0;
  let dragDepth = 0;
  let chaptersData = { schemaVersion: 1, game: "", count: 0, chaptersText: "", appearances: [] };
  let chaptersActiveFetches = 0;
  let chaptersGen = 0;
  let chaptersRefreshTimer = null;
  let lastChaptersSig = "";
  let lastSeq = 0;
  let reconnectTimer = null;
  let reconnectDelayMs = 1000;
  let closedByPage = false;
  let deckDirty = false;
  let excludeDirty = false;
  let roiDrawMode = false;
  let roiDragStart = null;
  let roiDragCurrent = null;
  let roiPreviewEl = null;

  const connDot = document.getElementById("conn-dot");
  const connLabel = document.getElementById("conn-label");
  const gamePill = document.getElementById("game-pill");
  const statsLabel = document.getElementById("stats-label");
  const obsUrlEl = document.getElementById("obs-url");
  const copyObsBtn = document.getElementById("copy-obs-btn");
  const camBtn = document.getElementById("cam-btn");
  const camRate = document.getElementById("cam-rate");
  const mediaFileBtn = document.getElementById("media-file-btn");
  const mediaFileInput = document.getElementById("media-file-input");
  const camStatus = document.getElementById("cam-status");
  const camVideo = document.getElementById("cam-video");
  const clipVideo = document.getElementById("clip-video");
  const camCanvas = document.getElementById("cam-canvas");

  const clipControls = document.getElementById("clip-controls");
  const clipNameEl = document.getElementById("clip-name");
  const clipTimeEl = document.getElementById("clip-time");
  const clipPlayBtn = document.getElementById("clip-play-btn");
  const clipLoopToggle = document.getElementById("clip-loop-toggle");
  const clipStopBtn = document.getElementById("clip-stop-btn");

  const chaptersCountEl = document.getElementById("chapters-count");
  const chaptersPreviewEl = document.getElementById("chapters-preview");
  const refreshChaptersBtn = document.getElementById("refresh-chapters-btn");
  const copyChaptersBtn = document.getElementById("copy-chapters-btn");
  const downloadChaptersBtn = document.getElementById("download-chapters-btn");
  const resetChaptersBtn = document.getElementById("reset-chapters-btn");

  const tableStage = document.getElementById("table-stage");
  const layoutButtons = Array.prototype.slice.call(document.querySelectorAll("[data-layout]"));
  const drawRoiBtn = document.getElementById("draw-roi-btn");
  const clearRoiBtn = document.getElementById("clear-roi-btn");
  const suggestionBar = document.getElementById("layout-suggestion-bar");
  const suggestionText = document.getElementById("layout-suggestion-text");
  const applySuggestionBtn = document.getElementById("apply-suggestion-btn");
  const railList = document.getElementById("rail-list");
  const railCount = document.getElementById("rail-count");
  const spotPreview = document.getElementById("spot-preview");
  const clearAirBtn = document.getElementById("clear-air-btn");
  const manualCardInput = document.getElementById("manual-card-id");
  const manualSpotBtn = document.getElementById("manual-spot-btn");

  const autoToggle = document.getElementById("auto-spotlight-toggle");
  const autoTtlInput = document.getElementById("auto-ttl-input");
  const autoCooldownInput = document.getElementById("auto-cooldown-input");
  const applyAutoBtn = document.getElementById("apply-auto-btn");

  const deckTextarea = document.getElementById("deck-prior-input");
  const boostInput = document.getElementById("boost-input");
  const applyDeckBtn = document.getElementById("apply-deck-btn");

  const excludeInput = document.getElementById("exclude-rects-input");
  const applyExcludeBtn = document.getElementById("apply-exclude-btn");
  const presetFacecamBtn = document.getElementById("preset-facecam-btn");

  const overlayUrl = window.location.origin + "/overlay";
  if (obsUrlEl) obsUrlEl.textContent = overlayUrl;

  function isSafeHttpsUrl(value) {
    if (typeof value !== "string" || !value.startsWith("https://")) return false;
    try {
      return new URL(value).protocol === "https:";
    } catch (_) {
      return false;
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function showBanner(msg, isActive) {
    if (!camStatus) return;
    camStatus.textContent = msg || "";
    camStatus.classList.toggle("is-active", Boolean(isActive));
  }

  async function postJson(path, payload) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json().catch(function () { return {}; });
    if (!res.ok) {
      const msg = (data && data.error && data.error.message) || ("HTTP " + res.status);
      throw new Error(msg);
    }
    if (data && data.schemaVersion === 1 && data.kind === "table.snapshot") {
      if (typeof data.seq === "number" && data.seq > lastSeq) {
        lastSeq = data.seq;
        applySnapshot(data.payload);
      }
    }
    return data;
  }

  function spotlightCard(cardId, name) {
    postJson("/v1/operator/spotlight", { cardId: cardId, name: name || undefined }).catch(function (err) {
      showBanner("Spotlight failed: " + err.message, false);
    });
  }

  const LAYOUT_LABELS = {
    "2p_lr": "2P Left / Right",
    "2p_lr_upright": "2P Left / Right (Upright)",
    "2p_tb": "2P Top / Bottom",
    solo: "Solo",
    unset: "Unset",
  };

  function setSuppressed(cardId, suppressed) {
    postJson("/v1/operator/suppress", { cardId: cardId, suppressed: suppressed }).catch(function (err) {
      showBanner("Suppress failed: " + err.message, false);
    });
  }

  function setInstanceSuppressed(instanceId, suppressed) {
    postJson("/v1/operator/suppress", { instanceId: instanceId, suppressed: suppressed }).catch(function (err) {
      showBanner("Instance suppress failed: " + err.message, false);
    });
  }

  function setLayout(layout) {
    postJson("/v1/operator/config", { layout: layout })
      .then(function () {
        showBanner("Table layout set to " + (LAYOUT_LABELS[layout] || layout) + ".", true);
      })
      .catch(function (err) {
        showBanner("Layout update failed: " + err.message, false);
      });
  }

  function setTableRoi(roi) {
    postJson("/v1/operator/config", { tableRoi: roi })
      .then(function () {
        showBanner(roi ? "Table ROI updated." : "Table ROI cleared.", true);
      })
      .catch(function (err) {
        showBanner("Table ROI update failed: " + err.message, false);
      });
  }

  function setRoiDrawMode(active) {
    roiDrawMode = Boolean(active);
    roiDragStart = null;
    roiDragCurrent = null;
    if (roiPreviewEl && roiPreviewEl.parentNode) {
      roiPreviewEl.parentNode.removeChild(roiPreviewEl);
    }
    roiPreviewEl = null;
    if (tableStage) tableStage.classList.toggle("is-drawing-roi", roiDrawMode);
    if (drawRoiBtn) {
      drawRoiBtn.textContent = roiDrawMode ? "Cancel ROI" : "Draw Table ROI";
      drawRoiBtn.classList.toggle("btn-cyan", roiDrawMode);
    }
    if (roiDrawMode) {
      showBanner("Drag one rectangle across the playmat on the preview below.", true);
    }
  }

  function rectFromPoints(a, b) {
    const x1 = Math.max(0, Math.min(1, Math.min(a.x, b.x)));
    const y1 = Math.max(0, Math.min(1, Math.min(a.y, b.y)));
    const x2 = Math.max(0, Math.min(1, Math.max(a.x, b.x)));
    const y2 = Math.max(0, Math.min(1, Math.max(a.y, b.y)));
    return [x1, y1, x2 - x1, y2 - y1];
  }

  function renderLayoutControls(snap) {
    const activeLayout = typeof snap.layout === "string" ? snap.layout : "2p_tb";
    for (let i = 0; i < layoutButtons.length; i += 1) {
      const btn = layoutButtons[i];
      const match = btn.getAttribute("data-layout") === activeLayout;
      btn.classList.toggle("is-active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    }
    if (clearRoiBtn) {
      clearRoiBtn.disabled = !Array.isArray(snap.tableRoi);
    }
    if (suggestionBar && suggestionText && applySuggestionBtn) {
      const sug = snap.layoutSuggestion;
      if (activeLayout === "unset" && sug && typeof sug.layout === "string") {
        const pct = Math.round(Number(sug.overallPurity || 0) * 100);
        const label = LAYOUT_LABELS[sug.layout] || sug.layout;
        suggestionText.textContent = "Suggested layout: " + label + " (" + pct + "% purity)";
        applySuggestionBtn.setAttribute("data-suggested-layout", sug.layout);
        suggestionBar.classList.remove("is-hidden");
      } else {
        applySuggestionBtn.removeAttribute("data-suggested-layout");
        suggestionBar.classList.add("is-hidden");
      }
    }
  }

  function renderTable(snap) {
    if (!tableStage) return;
    const nodes = [];
    const spotId = snap.spotlight ? snap.spotlight.cardId : null;
    const activeLayout = typeof snap.layout === "string" ? snap.layout : "2p_tb";
    const roi = Array.isArray(snap.tableRoi) && snap.tableRoi.length === 4 ? snap.tableRoi : null;

    if (roi) {
      const rx = roi[0];
      const ry = roi[1];
      const rw = roi[2];
      const rh = roi[3];
      const dimSpecs = [
        [0, 0, 1, ry],
        [0, ry + rh, 1, Math.max(0, 1 - (ry + rh))],
        [0, ry, rx, rh],
        [rx + rw, ry, Math.max(0, 1 - (rx + rw)), rh],
      ];
      for (let i = 0; i < dimSpecs.length; i += 1) {
        const d = dimSpecs[i];
        if (d[2] <= 0.0005 || d[3] <= 0.0005) continue;
        const shade = el("div", "roi-dim");
        shade.style.left = (d[0] * 100) + "%";
        shade.style.top = (d[1] * 100) + "%";
        shade.style.width = (d[2] * 100) + "%";
        shade.style.height = (d[3] * 100) + "%";
        nodes.push(shade);
      }
      const roiBox = el("div", "table-roi-box");
      roiBox.style.left = (rx * 100) + "%";
      roiBox.style.top = (ry * 100) + "%";
      roiBox.style.width = (rw * 100) + "%";
      roiBox.style.height = (rh * 100) + "%";
      roiBox.appendChild(el("div", "table-roi-tag", "Table ROI"));
      nodes.push(roiBox);
    }

    const baseRect = roi || [0, 0, 1, 1];
    if (activeLayout === "2p_lr" || activeLayout === "2p_lr_upright") {
      const div = el("div", "seat-divider-lr");
      div.style.left = ((baseRect[0] + baseRect[2] * 0.5) * 100) + "%";
      div.style.top = (baseRect[1] * 100) + "%";
      div.style.height = (baseRect[3] * 100) + "%";
      nodes.push(div);
    } else if (activeLayout === "2p_tb") {
      const div = el("div", "seat-divider-tb");
      div.style.left = (baseRect[0] * 100) + "%";
      div.style.top = ((baseRect[1] + baseRect[3] * 0.5) * 100) + "%";
      div.style.width = (baseRect[2] * 100) + "%";
      nodes.push(div);
    }

    const excludeRects = Array.isArray(snap.excludeRects) ? snap.excludeRects : [];
    for (let i = 0; i < excludeRects.length; i += 1) {
      const r = excludeRects[i];
      if (!Array.isArray(r) || r.length !== 4) continue;
      const box = el("div", "exclude-rect");
      box.style.left = (r[0] * 100) + "%";
      box.style.top = (r[1] * 100) + "%";
      box.style.width = (r[2] * 100) + "%";
      box.style.height = (r[3] * 100) + "%";
      box.appendChild(el("div", "exclude-tag", "Excluded"));
      nodes.push(box);
    }

    const hands = Array.isArray(snap.hands) ? snap.hands : [];
    for (let i = 0; i < hands.length; i += 1) {
      const h = hands[i];
      if (!h || !Array.isArray(h.box) || h.box.length !== 4) continue;
      const hb = el("div", "hand-box");
      hb.style.left = (h.box[0] * 100) + "%";
      hb.style.top = (h.box[1] * 100) + "%";
      hb.style.width = (h.box[2] * 100) + "%";
      hb.style.height = (h.box[3] * 100) + "%";
      nodes.push(hb);
    }

    const cards = Array.isArray(snap.cards) ? snap.cards : [];
    if (cards.length === 0) {
      const empty = el("div", "table-empty");
      empty.appendChild(el("div", "table-empty-title", "Waiting for cards on the table"));
      empty.appendChild(el("div", "", "Use --camera, --video, POST /v1/frame, or Start Browser Camera above."));
      nodes.push(empty);
    }

    for (let i = 0; i < cards.length; i += 1) {
      const c = cards[i];
      const box = Array.isArray(c.box) && c.box.length === 4 ? c.box : [0.05, 0.05, 0.14, 0.24];
      const tile = el("button", "table-card");
      tile.type = "button";
      if (c.held) tile.classList.add("is-held");
      else if (c.tapped) tile.classList.add("is-tapped");
      if (spotId && c.cardId === spotId) tile.classList.add("is-spotlight");
      if (c.suspectOverlay) tile.classList.add("is-suspect");
      if (c.suppressed) tile.classList.add("is-suppressed");

      tile.style.left = (box[0] * 100) + "%";
      tile.style.top = (box[1] * 100) + "%";
      tile.style.width = Math.max(box[2] * 100, 6) + "%";
      tile.style.height = Math.max(box[3] * 100, 9) + "%";

      const angle = Number(c.angleDeg || 0);
      const modTilt = ((((angle + 45) % 90) + 90) % 90) - 45;
      const tilt = Math.max(-22, Math.min(22, modTilt));
      tile.style.transform = "rotate(" + tilt.toFixed(1) + "deg)";
      tile.title = (c.name || c.cardId) + " (" + c.cardId + ") - click to spotlight";

      if (isSafeHttpsUrl(c.artUrl)) {
        const img = document.createElement("img");
        img.className = "table-card-img";
        img.alt = c.name || c.cardId;
        img.referrerPolicy = "no-referrer";
        img.addEventListener("error", function () {
          const fallback = el("div", "table-card-tile");
          fallback.appendChild(el("div", "table-card-tile-name", c.name || c.cardId));
          fallback.appendChild(el("div", "table-card-tile-id mono", c.cardId));
          img.replaceWith(fallback);
        }, { once: true });
        img.src = c.artUrl;
        tile.appendChild(img);
        tile.appendChild(el("div", "table-card-label", c.name || c.cardId));
      } else {
        const inner = el("div", "table-card-tile");
        inner.appendChild(el("div", "table-card-tile-name", c.name || c.cardId));
        inner.appendChild(el("div", "table-card-tile-id mono", c.cardId));
        tile.appendChild(inner);
      }

      if (spotId && c.cardId === spotId) {
        tile.appendChild(el("div", "table-card-badge badge-violet", "ON AIR"));
      } else if (c.suspectOverlay) {
        tile.appendChild(el("div", "table-card-badge badge-rose", "SUSPECT HUD"));
      } else if (c.held) {
        tile.appendChild(el("div", "table-card-badge badge-rose", "HELD"));
      } else if (c.tapped) {
        tile.appendChild(el("div", "table-card-badge badge-cyan", "TAPPED"));
      }

      tile.addEventListener("click", function () {
        if (roiDrawMode) return;
        spotlightCard(c.cardId, c.name);
      });
      nodes.push(tile);
    }

    if (roiPreviewEl) {
      nodes.push(roiPreviewEl);
    }
    tableStage.replaceChildren.apply(tableStage, nodes);
  }

  function renderRail(snap) {
    if (!railList) return;
    const cards = Array.isArray(snap.cards) ? snap.cards : [];
    const spotId = snap.spotlight ? snap.spotlight.cardId : null;
    const suppressedCards = Array.isArray(snap.suppressed) ? snap.suppressed : [];
    const suppressedInstances = Array.isArray(snap.suppressedInstances) ? snap.suppressedInstances : [];
    if (railCount) railCount.textContent = String(cards.length) + " live";

    if (cards.length === 0) {
      railList.replaceChildren(el("div", "rail-empty", "No confirmed cards currently on the table."));
      return;
    }

    const items = cards.map(function (c) {
      const row = el("div", "rail-item");
      if (spotId && c.cardId === spotId) row.classList.add("is-spotlight");
      if (c.suppressed) row.classList.add("is-suppressed");

      const thumb = el("div", "rail-thumb mono");
      if (isSafeHttpsUrl(c.artUrl)) {
        const img = document.createElement("img");
        img.alt = c.name || c.cardId;
        img.referrerPolicy = "no-referrer";
        img.addEventListener("error", function () {
          thumb.textContent = c.cardId;
        }, { once: true });
        img.src = c.artUrl;
        thumb.appendChild(img);
      } else {
        thumb.textContent = c.cardId;
      }
      row.appendChild(thumb);

      const body = el("div", "rail-body");
      const head = el("div", "rail-head");
      head.appendChild(el("div", "rail-name", c.name || c.cardId));
      head.appendChild(el("span", "mono panel-hint", Number(c.score || 0).toFixed(2)));
      body.appendChild(head);

      const meta = el("div", "rail-meta");
      meta.appendChild(el("span", "mono", c.cardId));
      meta.appendChild(el("span", "mono", String(Math.round(Number(c.angleDeg || 0))) + " deg"));
      if (spotId && c.cardId === spotId) {
        meta.appendChild(el("span", "pill pill-violet", "ON AIR"));
      }
      if (c.held) {
        meta.appendChild(el("span", "pill pill-rose", "HELD"));
      } else if (c.tapped) {
        meta.appendChild(el("span", "pill pill-cyan", "TAPPED"));
      } else {
        meta.appendChild(el("span", "pill pill-violet", "LOCKED"));
      }
      if (c.suspectOverlay) {
        meta.appendChild(el("span", "pill pill-rose", "SUSPECT HUD"));
      }
      const isCardSuppressed = suppressedCards.indexOf(c.cardId) !== -1;
      const isInstSuppressed = Boolean(c.instanceId) && suppressedInstances.indexOf(c.instanceId) !== -1;
      if (isCardSuppressed) {
        meta.appendChild(el("span", "pill pill-rose", "SUPPRESSED"));
      } else if (isInstSuppressed) {
        meta.appendChild(el("span", "pill pill-rose", "INST HIDDEN"));
      }
      body.appendChild(meta);

      if (c.externalIds && typeof c.externalIds === "object") {
        const keys = Object.keys(c.externalIds);
        if (keys.length > 0) {
          const chips = el("div", "ext-chips");
          for (let k = 0; k < keys.length; k += 1) {
            const key = keys[k];
            chips.appendChild(el("span", "ext-chip mono", key + "=" + String(c.externalIds[key])));
          }
          body.appendChild(chips);
        }
      }

      const actions = el("div", "rail-actions");
      const spotBtn = el("button", "btn-sm " + (spotId && c.cardId === spotId ? "btn-primary" : ""), spotId && c.cardId === spotId ? "On Air" : "Spotlight");
      spotBtn.type = "button";
      spotBtn.addEventListener("click", function () {
        spotlightCard(c.cardId, c.name);
      });
      actions.appendChild(spotBtn);

      const isCardSup = suppressedCards.indexOf(c.cardId) !== -1;
      const supBtn = el("button", "btn-sm " + (isCardSup ? "btn-cyan" : "btn-rose"), isCardSup ? "Restore" : "Suppress");
      supBtn.type = "button";
      supBtn.addEventListener("click", function () {
        setSuppressed(c.cardId, !isCardSup);
      });
      actions.appendChild(supBtn);

      if (c.instanceId) {
        const isInstSup = suppressedInstances.indexOf(c.instanceId) !== -1;
        const instBtn = el(
          "button",
          "btn-sm " + (isInstSup ? "btn-cyan" : "btn-rose"),
          isInstSup ? "Show instance" : "Hide instance"
        );
        instBtn.type = "button";
        instBtn.addEventListener("click", function () {
          setInstanceSuppressed(c.instanceId, !isInstSup);
        });
        actions.appendChild(instBtn);
      }

      body.appendChild(actions);
      row.appendChild(body);
      return row;
    });

    railList.replaceChildren.apply(railList, items);
  }

  function renderSpotlightPreview(snap) {
    if (!spotPreview) return;
    const spot = snap.spotlight;
    spotPreview.classList.toggle("is-live", Boolean(spot));
    if (!spot) {
      spotPreview.replaceChildren(el("div", "panel-hint", "Air is clear. Overlay is hidden."));
      return;
    }

    const children = [];
    const thumb = el("div", "rail-thumb mono");
    if (isSafeHttpsUrl(spot.artUrl)) {
      const img = document.createElement("img");
      img.alt = spot.name || spot.cardId;
      img.referrerPolicy = "no-referrer";
      img.addEventListener("error", function () {
        thumb.textContent = spot.cardId;
      }, { once: true });
      img.src = spot.artUrl;
      thumb.appendChild(img);
    } else {
      thumb.textContent = spot.cardId;
    }
    children.push(thumb);

    const info = el("div", "spot-preview-info");
    info.appendChild(el("div", "rail-name", spot.name || spot.cardId));
    const sub = el("div", "rail-meta");
    sub.appendChild(el("span", "pill pill-violet", spot.source === "auto" ? "AUTO ON AIR" : "PINNED"));
    sub.appendChild(el("span", "mono", spot.cardId));
    if (typeof spot.expiresAt === "number") {
      const left = Math.max(0, Math.round(spot.expiresAt - Date.now() / 1000));
      sub.appendChild(el("span", "mono panel-hint", left + "s left"));
    }
    info.appendChild(sub);
    children.push(info);

    spotPreview.replaceChildren.apply(spotPreview, children);
  }

  function applySnapshot(snap) {
    if (!snap) return;
    state = snap;
    if (gamePill) gamePill.textContent = snap.displayName || snap.game || "Game";
    if (statsLabel) {
      const fpsText = typeof snap.fps === "number" ? snap.fps.toFixed(1) : "0.0";
      statsLabel.textContent = (snap.captureSource || "http") + " · " + String(snap.frameCount || 0) + " frames · " + fpsText + " Hz";
    }
    if (autoToggle && document.activeElement !== autoToggle) {
      autoToggle.checked = Boolean(snap.autoSpotlight);
    }
    if (autoTtlInput && document.activeElement !== autoTtlInput && typeof snap.autoSpotlightTtlSec === "number") {
      autoTtlInput.value = String(snap.autoSpotlightTtlSec);
    }
    if (autoCooldownInput && document.activeElement !== autoCooldownInput && typeof snap.autoSpotlightCooldownSec === "number") {
      autoCooldownInput.value = String(snap.autoSpotlightCooldownSec);
    }
    if (boostInput && document.activeElement !== boostInput && typeof snap.allowlistBoost === "number") {
      boostInput.value = String(snap.allowlistBoost);
    }
    if (deckTextarea && !deckDirty && document.activeElement !== deckTextarea) {
      deckTextarea.value = (Array.isArray(snap.deckPrior) ? snap.deckPrior : []).join("\\n");
    }
    if (excludeInput && !excludeDirty && document.activeElement !== excludeInput) {
      const rects = Array.isArray(snap.excludeRects) ? snap.excludeRects : [];
      excludeInput.value = rects.map(function (r) { return r.join(", "); }).join("\\n");
    }

    renderLayoutControls(snap);
    renderTable(snap);
    renderRail(snap);
    renderSpotlightPreview(snap);

    const suppressedSig = JSON.stringify(Array.isArray(snap.suppressed) ? snap.suppressed : []);
    const nextSig = String(snap.frameCount || 0) + "|" + suppressedSig;
    if (nextSig !== lastChaptersSig) {
      lastChaptersSig = nextSig;
      scheduleChaptersRefresh();
    }
  }

  function parseExcludeText(raw) {
    const lines = raw.split(/\\r?\\n/).map(function (s) { return s.trim(); }).filter(Boolean);
    const rects = [];
    for (let i = 0; i < lines.length; i += 1) {
      const parts = lines[i].split(/[\\s,]+/).filter(Boolean).map(Number);
      if (parts.length !== 4 || parts.some(function (n) { return !Number.isFinite(n); })) {
        throw new Error("Line " + (i + 1) + " must be 4 numbers: x, y, w, h");
      }
      rects.push(parts);
    }
    return rects;
  }

  function formatClipClock(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const whole = Math.floor(sec);
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    const rem = whole % 60;
    const remStr = rem < 10 ? ("0" + rem) : String(rem);
    if (hours > 0) {
      const minStr = minutes < 10 ? ("0" + minutes) : String(minutes);
      return hours + ":" + minStr + ":" + remStr;
    }
    return minutes + ":" + remStr;
  }

  function currentPushHz() {
    return Math.min(2.0, Math.max(0.5, Number.parseFloat(camRate ? camRate.value : "1.5") || 1.5));
  }

  function updateClipControlsUi() {
    if (!clipControls) return;
    clipControls.classList.toggle("is-hidden", !clipActive);
    if (clipNameEl) clipNameEl.textContent = clipName || "Clip";
    if (clipTimeEl && clipVideo) {
      const cur = formatClipClock(clipVideo.currentTime || 0);
      const dur = Number.isFinite(clipVideo.duration) ? formatClipClock(clipVideo.duration) : "0:00";
      clipTimeEl.textContent = cur + " / " + dur;
    }
    if (clipPlayBtn && clipVideo) {
      clipPlayBtn.textContent = clipVideo.paused ? "Play" : "Pause";
    }
  }

  function renderChapters(doc) {
    if (!doc || typeof doc !== "object") return;
    chaptersData = {
      schemaVersion: typeof doc.schemaVersion === "number" ? doc.schemaVersion : 1,
      game: typeof doc.game === "string" ? doc.game : (state && state.game ? state.game : ""),
      count: typeof doc.count === "number" ? doc.count : 0,
      chaptersText: typeof doc.chaptersText === "string" ? doc.chaptersText : "",
      appearances: Array.isArray(doc.appearances) ? doc.appearances : [],
    };
    if (chaptersCountEl) {
      const n = chaptersData.count;
      chaptersCountEl.textContent = String(n) + (n === 1 ? " card" : " cards");
    }
    if (chaptersPreviewEl) {
      if (chaptersData.chaptersText) {
        chaptersPreviewEl.textContent = chaptersData.chaptersText;
        chaptersPreviewEl.classList.remove("is-empty");
      } else {
        chaptersPreviewEl.textContent = "No cards recorded yet.";
        chaptersPreviewEl.classList.add("is-empty");
      }
    }
  }

  async function refreshChapters(force) {
    if (chaptersActiveFetches > 0 && !force) return chaptersData;
    const gen = ++chaptersGen;
    chaptersActiveFetches += 1;
    try {
      const res = await fetch("/v1/chapters", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const doc = await res.json();
      if (gen === chaptersGen) {
        renderChapters(doc);
      }
      return doc;
    } catch (err) {
      showBanner("Chapters refresh failed: " + err.message, false);
      return null;
    } finally {
      chaptersActiveFetches = Math.max(0, chaptersActiveFetches - 1);
    }
  }

  function scheduleChaptersRefresh() {
    if (chaptersRefreshTimer !== null) return;
    chaptersRefreshTimer = window.setTimeout(function () {
      chaptersRefreshTimer = null;
      refreshChapters(false);
    }, 900);
  }

  function resetChaptersRequest() {
    const gen = ++chaptersGen;
    if (chaptersRefreshTimer !== null) {
      window.clearTimeout(chaptersRefreshTimer);
      chaptersRefreshTimer = null;
    }
    return postJson("/v1/operator/chapters/reset", {}).then(function (doc) {
      if (gen === chaptersGen) {
        renderChapters(doc);
      }
      return doc;
    });
  }

  function abortPendingClipLoad() {
    clipLoadGen += 1;
    if (typeof cancelPendingClipLoad === "function") {
      const cancel = cancelPendingClipLoad;
      cancelPendingClipLoad = null;
      cancel();
    }
  }

  function stopBrowserCamera() {
    camSession += 1;
    photoGen += 1;
    camStarting = false;
    if (camTimer !== null) {
      window.clearInterval(camTimer);
      camTimer = null;
    }
    if (camStream) {
      camStream.getTracks().forEach(function (t) { t.stop(); });
      camStream = null;
    }
    if (camVideo) camVideo.srcObject = null;
    camInFlight = false;
    if (camBtn) {
      camBtn.textContent = "Start Browser Camera";
      camBtn.classList.remove("btn-rose");
      camBtn.classList.add("btn-cyan");
    }
  }

  function stopLocalClip() {
    abortPendingClipLoad();
    clipSession += 1;
    photoGen += 1;
    clipActive = false;
    clipInFlight = false;
    clipSeekPushPending = false;
    clipName = "";
    if (clipTimer !== null) {
      window.clearInterval(clipTimer);
      clipTimer = null;
    }
    if (clipVideo) {
      try { clipVideo.pause(); } catch (_) {}
      clipVideo.removeAttribute("src");
      try { clipVideo.load(); } catch (_) {}
    }
    if (clipObjectUrl) {
      URL.revokeObjectURL(clipObjectUrl);
      clipObjectUrl = null;
    }
    updateClipControlsUi();
  }

  function drawToCanvasScaled(sourceEl, srcW, srcH) {
    if (!camCanvas || srcW <= 0 || srcH <= 0) return false;
    const maxW = 1280;
    const scale = srcW > maxW ? (maxW / srcW) : 1;
    const w = Math.max(2, Math.round(srcW * scale));
    const h = Math.max(2, Math.round(srcH * scale));
    if (camCanvas.width !== w || camCanvas.height !== h) {
      camCanvas.width = w;
      camCanvas.height = h;
    }
    const ctx = camCanvas.getContext("2d");
    if (!ctx) return false;
    ctx.drawImage(sourceEl, 0, 0, w, h);
    return true;
  }

  function postCanvasFrame(url, isCurrent, onError) {
    return new Promise(function (resolve) {
      if (!camCanvas) {
        resolve(false);
        return;
      }
      camCanvas.toBlob(function (blob) {
        if (!blob || !isCurrent()) {
          resolve(false);
          return;
        }
        fetch(url, {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: blob,
        })
          .then(function (res) {
            if (!res.ok) throw new Error("HTTP " + res.status);
            return res.json();
          })
          .then(function (ev) {
            if (!isCurrent()) {
              resolve(false);
              return;
            }
            if (ev && ev.schemaVersion === 1 && ev.kind === "table.snapshot") {
              if (typeof ev.seq === "number" && ev.seq > lastSeq) {
                lastSeq = ev.seq;
                applySnapshot(ev.payload);
              }
            }
            resolve(true);
          })
          .catch(function (err) {
            if (isCurrent() && typeof onError === "function") {
              onError(err);
            }
            resolve(false);
          });
      }, "image/jpeg", 0.85);
    });
  }

  function pushClipFrame(force) {
    if (!clipActive || !clipVideo || !camCanvas) return;
    if (!force && clipVideo.paused) return;
    if (clipInFlight) {
      if (force) clipSeekPushPending = true;
      return;
    }
    if (clipVideo.videoWidth === 0 || clipVideo.videoHeight === 0) return;
    if (!drawToCanvasScaled(clipVideo, clipVideo.videoWidth, clipVideo.videoHeight)) return;
    const session = clipSession;
    const clipTime = Math.max(0, Number.isFinite(clipVideo.currentTime) ? clipVideo.currentTime : 0);
    const url = "/v1/frame?tSec=" + encodeURIComponent(clipTime.toFixed(2));
    clipInFlight = true;
    clipSeekPushPending = false;
    updateClipControlsUi();
    postCanvasFrame(
      url,
      function () { return clipActive && session === clipSession; },
      function (err) { showBanner("Clip frame push error: " + err.message, false); }
    ).finally(function () {
      if (session !== clipSession) return;
      clipInFlight = false;
      if (clipSeekPushPending && clipActive) {
        clipSeekPushPending = false;
        pushClipFrame(true);
      }
    });
  }

  function isImageFile(file) {
    if (file.type && file.type.startsWith("image/")) return true;
    return /\\.(png|jpe?g|webp)$/i.test(file.name || "");
  }

  function isVideoFile(file) {
    if (file.type && file.type.startsWith("video/")) return true;
    return /\\.(mp4|webm|mov|m4v)$/i.test(file.name || "");
  }

  function loadPhotoFile(file) {
    stopBrowserCamera();
    stopLocalClip();
    const gen = ++photoGen;
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    let revoked = false;
    function releaseUrl() {
      if (!revoked) {
        revoked = true;
        URL.revokeObjectURL(objectUrl);
      }
    }
    img.onload = function () {
      releaseUrl();
      if (gen !== photoGen) return;
      if (!drawToCanvasScaled(img, img.naturalWidth, img.naturalHeight)) {
        showBanner("Failed to render photo " + file.name, false);
        return;
      }
      showBanner("Analyzing photo " + file.name + "...", true);
      postCanvasFrame(
        "/v1/frame",
        function () { return gen === photoGen; },
        function (err) { showBanner("Photo analysis failed: " + err.message, false); }
      ).then(function (ok) {
        if (ok && gen === photoGen) {
          showBanner("Analyzed photo " + file.name, true);
          refreshChapters(true);
        }
      });
    };
    img.onerror = function () {
      releaseUrl();
      if (gen === photoGen) {
        showBanner("Could not decode image " + file.name, false);
      }
    };
    img.src = objectUrl;
  }

  function waitForVideoLoad(videoEl, url) {
    return new Promise(function (resolve) {
      let settled = false;
      function finish(ok) {
        if (settled) return;
        settled = true;
        cleanup();
        if (cancelPendingClipLoad === abortWait) {
          cancelPendingClipLoad = null;
        }
        resolve(ok);
      }
      function onReady() {
        finish(true);
      }
      function onErr() {
        finish(false);
      }
      function abortWait() {
        try { videoEl.pause(); } catch (_) {}
        videoEl.removeAttribute("src");
        try { videoEl.load(); } catch (_) {}
        finish(false);
      }
      function cleanup() {
        videoEl.removeEventListener("loadeddata", onReady);
        videoEl.removeEventListener("error", onErr);
      }
      cancelPendingClipLoad = abortWait;
      videoEl.addEventListener("loadeddata", onReady, { once: true });
      videoEl.addEventListener("error", onErr, { once: true });
      videoEl.src = url;
      videoEl.load();
    });
  }

  async function loadVideoClip(file) {
    if (!clipVideo) return;
    abortPendingClipLoad();
    const loadGen = clipLoadGen;
    showBanner("Loading clip " + file.name + "...", true);

    // Probe decode off-DOM first so corrupt or unsupported clips never kill live capture or wipe chapters.
    const url = URL.createObjectURL(file);
    const probeVideo = document.createElement("video");
    probeVideo.muted = true;
    probeVideo.playsInline = true;
    const probeReady = await waitForVideoLoad(probeVideo, url);
    try { probeVideo.pause(); } catch (_) {}
    probeVideo.removeAttribute("src");
    try { probeVideo.load(); } catch (_) {}

    if (loadGen !== clipLoadGen) {
      URL.revokeObjectURL(url);
      return;
    }
    if (!probeReady) {
      URL.revokeObjectURL(url);
      showBanner("Could not decode video clip " + (file.name || ""), false);
      return;
    }

    stopBrowserCamera();
    stopLocalClip();
    const session = ++clipSession;
    clipObjectUrl = url;
    clipName = file.name || "clip";
    clipVideo.loop = Boolean(clipLoopToggle && clipLoopToggle.checked);

    const attached = await waitForVideoLoad(clipVideo, url);
    if (session !== clipSession) return;
    if (!attached) {
      stopLocalClip();
      showBanner("Could not decode video clip " + (file.name || ""), false);
      return;
    }

    try {
      await resetChaptersRequest();
    } catch (err) {
      if (session !== clipSession) return;
      showBanner("Chapters reset failed before clip load: " + err.message, false);
    }
    if (session !== clipSession) return;

    clipActive = true;
    const hz = currentPushHz();
    clipTimer = window.setInterval(function () { pushClipFrame(false); }, Math.round(1000 / hz));
    updateClipControlsUi();
    pushClipFrame(true);

    try {
      await clipVideo.play();
      if (session !== clipSession) return;
      updateClipControlsUi();
      showBanner("Rehearsing clip " + clipName + " at " + hz.toFixed(1) + " Hz", true);
    } catch (_) {
      if (session !== clipSession) return;
      updateClipControlsUi();
      showBanner("Loaded clip " + clipName + " (press Play to stream frames).", true);
    }
  }

  function handleLocalMediaFile(file) {
    if (!file) return;
    if (isVideoFile(file)) {
      loadVideoClip(file);
    } else if (isImageFile(file)) {
      loadPhotoFile(file);
    } else {
      showBanner("Unsupported file type. Load an MP4, WebM, MOV video or PNG, JPEG, WebP image.", false);
    }
  }

  function pushCameraFrame() {
    if (!camStream || !camVideo || !camCanvas || camInFlight) return;
    if (camVideo.videoWidth === 0 || camVideo.videoHeight === 0) return;
    const session = camSession;
    const maxW = 1280;
    const scale = camVideo.videoWidth > maxW ? (maxW / camVideo.videoWidth) : 1;
    const w = Math.max(2, Math.round(camVideo.videoWidth * scale));
    const h = Math.max(2, Math.round(camVideo.videoHeight * scale));
    if (camCanvas.width !== w || camCanvas.height !== h) {
      camCanvas.width = w;
      camCanvas.height = h;
    }
    const ctx = camCanvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(camVideo, 0, 0, w, h);
    camInFlight = true;
    camCanvas.toBlob(function (blob) {
      if (!blob || !camStream || session !== camSession) {
        if (session === camSession) camInFlight = false;
        return;
      }
      fetch("/v1/frame", {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      })
        .then(function (res) {
          if (!res.ok) throw new Error("HTTP " + res.status);
          return res.json();
        })
        .then(function (ev) {
          if (session !== camSession) return;
          if (ev && ev.schemaVersion === 1 && ev.kind === "table.snapshot") {
            if (typeof ev.seq === "number" && ev.seq > lastSeq) {
              lastSeq = ev.seq;
              applySnapshot(ev.payload);
            }
          }
        })
        .catch(function (err) {
          if (session === camSession) {
            showBanner("Camera frame push error: " + err.message, false);
          }
        })
        .finally(function () {
          if (session === camSession) camInFlight = false;
        });
    }, "image/jpeg", 0.85);
  }

  async function toggleBrowserCamera() {
    if (camStream || camStarting) {
      stopBrowserCamera();
      showBanner("Browser camera stopped.", false);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showBanner("Browser camera API unavailable on this origin.", false);
      return;
    }
    const session = ++camSession;
    camStarting = true;
    stopLocalClip();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      if (session !== camSession) {
        stream.getTracks().forEach(function (t) { t.stop(); });
        return;
      }
      camStream = stream;
      camVideo.srcObject = camStream;
      await camVideo.play();
      if (session !== camSession) {
        stopBrowserCamera();
        return;
      }
      camStarting = false;
      const hz = currentPushHz();
      camTimer = window.setInterval(pushCameraFrame, Math.round(1000 / hz));
      pushCameraFrame();
      if (camBtn) {
        camBtn.textContent = "Stop Camera";
        camBtn.classList.remove("btn-cyan");
        camBtn.classList.add("btn-rose");
      }
      showBanner("Streaming browser camera at " + hz.toFixed(1) + " Hz", true);
    } catch (err) {
      if (session === camSession) {
        stopBrowserCamera();
        showBanner("Camera permission denied or unavailable: " + err.message, false);
      }
    }
  }

  if (copyObsBtn) {
    copyObsBtn.addEventListener("click", function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(overlayUrl).then(function () {
          copyObsBtn.textContent = "Copied";
          copyObsBtn.classList.add("btn-cyan");
          window.setTimeout(function () {
            copyObsBtn.textContent = "Copy URL";
            copyObsBtn.classList.remove("btn-cyan");
          }, 1400);
        }).catch(function () {
          showBanner("Copy failed; select the URL manually.", false);
        });
      }
    });
  }

  if (camBtn) camBtn.addEventListener("click", toggleBrowserCamera);

  if (mediaFileBtn && mediaFileInput) {
    mediaFileBtn.addEventListener("click", function () {
      mediaFileInput.click();
    });
    mediaFileInput.addEventListener("change", function () {
      const file = mediaFileInput.files && mediaFileInput.files[0];
      mediaFileInput.value = "";
      if (file) handleLocalMediaFile(file);
    });
  }

  if (clipVideo) {
    clipVideo.addEventListener("timeupdate", updateClipControlsUi);
    clipVideo.addEventListener("play", updateClipControlsUi);
    clipVideo.addEventListener("pause", updateClipControlsUi);
    clipVideo.addEventListener("ended", updateClipControlsUi);
    clipVideo.addEventListener("seeked", function () {
      updateClipControlsUi();
      if (clipActive) pushClipFrame(true);
    });
  }
  if (clipPlayBtn && clipVideo) {
    clipPlayBtn.addEventListener("click", function () {
      if (!clipActive) return;
      if (clipVideo.paused) {
        if (clipVideo.ended) clipVideo.currentTime = 0;
        clipVideo.play().then(function () {
          updateClipControlsUi();
        }).catch(function (err) {
          showBanner("Clip play failed: " + err.message, false);
        });
      } else {
        clipVideo.pause();
        updateClipControlsUi();
      }
    });
  }
  if (clipLoopToggle && clipVideo) {
    clipLoopToggle.addEventListener("change", function () {
      clipVideo.loop = Boolean(clipLoopToggle.checked);
    });
  }
  if (clipStopBtn) {
    clipStopBtn.addEventListener("click", function () {
      stopLocalClip();
      showBanner("Clip stopped.", false);
    });
  }

  if (refreshChaptersBtn) {
    refreshChaptersBtn.addEventListener("click", function () {
      refreshChapters(true);
    });
  }
  if (copyChaptersBtn) {
    copyChaptersBtn.addEventListener("click", function () {
      if (!chaptersData.chaptersText) {
        showBanner("No chapters to copy yet.", false);
        return;
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(chaptersData.chaptersText).then(function () {
          copyChaptersBtn.textContent = "Copied";
          copyChaptersBtn.classList.add("btn-cyan");
          window.setTimeout(function () {
            copyChaptersBtn.textContent = "Copy YouTube Chapters";
            copyChaptersBtn.classList.remove("btn-cyan");
          }, 1400);
        }).catch(function () {
          showBanner("Copy failed; select the chapters text manually.", false);
        });
      } else {
        showBanner("Clipboard API unavailable; select the chapters text manually.", false);
      }
    });
  }
  if (downloadChaptersBtn) {
    downloadChaptersBtn.addEventListener("click", function () {
      refreshChapters(true).then(function (doc) {
        if (!doc) return;
        const safeGame = (doc.game || "session").replace(/[^a-z0-9_-]/gi, "-").toLowerCase() || "session";
        const blob = new Blob([JSON.stringify(doc, null, 2) + "\\n"], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "tabletopcv-chapters-" + safeGame + ".json";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      });
    });
  }
  if (resetChaptersBtn) {
    resetChaptersBtn.addEventListener("click", function () {
      resetChaptersRequest()
        .then(function () {
          showBanner("Session chapters reset.", true);
        })
        .catch(function (err) {
          showBanner("Chapters reset failed: " + err.message, false);
        });
    });
  }

  for (let i = 0; i < layoutButtons.length; i += 1) {
    (function (btn) {
      btn.addEventListener("click", function () {
        const layout = btn.getAttribute("data-layout");
        if (layout) setLayout(layout);
      });
    })(layoutButtons[i]);
  }
  if (drawRoiBtn) {
    drawRoiBtn.addEventListener("click", function () {
      setRoiDrawMode(!roiDrawMode);
    });
  }
  if (clearRoiBtn) {
    clearRoiBtn.addEventListener("click", function () {
      setRoiDrawMode(false);
      setTableRoi(null);
    });
  }
  if (applySuggestionBtn) {
    applySuggestionBtn.addEventListener("click", function () {
      const sugLayout = applySuggestionBtn.getAttribute("data-suggested-layout");
      if (sugLayout) setLayout(sugLayout);
    });
  }
  if (tableStage) {
    function stagePoint(ev) {
      const rect = tableStage.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width))),
        y: Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height))),
      };
    }
    tableStage.addEventListener("pointerdown", function (ev) {
      if (!roiDrawMode || ev.button !== 0) return;
      ev.preventDefault();
      roiDragStart = stagePoint(ev);
      roiDragCurrent = roiDragStart;
      if (tableStage.setPointerCapture) {
        try { tableStage.setPointerCapture(ev.pointerId); } catch (_) {}
      }
      if (!roiPreviewEl) {
        roiPreviewEl = el("div", "roi-preview-box");
        tableStage.appendChild(roiPreviewEl);
      }
      roiPreviewEl.style.left = (roiDragStart.x * 100) + "%";
      roiPreviewEl.style.top = (roiDragStart.y * 100) + "%";
      roiPreviewEl.style.width = "0%";
      roiPreviewEl.style.height = "0%";
    });
    tableStage.addEventListener("pointermove", function (ev) {
      if (!roiDrawMode || !roiDragStart || !roiPreviewEl) return;
      roiDragCurrent = stagePoint(ev);
      const r = rectFromPoints(roiDragStart, roiDragCurrent);
      roiPreviewEl.style.left = (r[0] * 100) + "%";
      roiPreviewEl.style.top = (r[1] * 100) + "%";
      roiPreviewEl.style.width = (r[2] * 100) + "%";
      roiPreviewEl.style.height = (r[3] * 100) + "%";
    });
    tableStage.addEventListener("pointerup", function (ev) {
      if (!roiDrawMode || !roiDragStart || ev.button !== 0) return;
      roiDragCurrent = stagePoint(ev);
      const r = rectFromPoints(roiDragStart, roiDragCurrent);
      setRoiDrawMode(false);
      if (r[2] < 0.05 || r[3] < 0.05) {
        showBanner("Table ROI selection cancelled (box too small).", false);
        return;
      }
      setTableRoi([
        Number(r[0].toFixed(4)),
        Number(r[1].toFixed(4)),
        Number(r[2].toFixed(4)),
        Number(r[3].toFixed(4)),
      ]);
    });
    tableStage.addEventListener("pointercancel", function () {
      if (roiDrawMode) {
        setRoiDrawMode(false);
        showBanner("Table ROI selection cancelled.", false);
      }
    });
    function hasDraggedFiles(ev) {
      return Boolean(
        ev.dataTransfer &&
        ev.dataTransfer.types &&
        Array.prototype.indexOf.call(ev.dataTransfer.types, "Files") !== -1
      );
    }
    tableStage.addEventListener("dragenter", function (ev) {
      if (!hasDraggedFiles(ev)) return;
      ev.preventDefault();
      dragDepth += 1;
      tableStage.classList.add("is-drag-over");
    });
    tableStage.addEventListener("dragover", function (ev) {
      if (!hasDraggedFiles(ev)) return;
      ev.preventDefault();
      if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
    });
    tableStage.addEventListener("dragleave", function (ev) {
      if (!hasDraggedFiles(ev)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) tableStage.classList.remove("is-drag-over");
    });
    tableStage.addEventListener("drop", function (ev) {
      if (!hasDraggedFiles(ev)) return;
      ev.preventDefault();
      dragDepth = 0;
      tableStage.classList.remove("is-drag-over");
      const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (file) handleLocalMediaFile(file);
    });
  }
  if (camRate) {
    camRate.addEventListener("change", function () {
      const hz = currentPushHz();
      if (camStream) {
        if (camTimer !== null) window.clearInterval(camTimer);
        camTimer = window.setInterval(pushCameraFrame, Math.round(1000 / hz));
        showBanner("Streaming browser camera at " + hz.toFixed(1) + " Hz", true);
      } else if (clipActive) {
        if (clipTimer !== null) window.clearInterval(clipTimer);
        clipTimer = window.setInterval(function () { pushClipFrame(false); }, Math.round(1000 / hz));
        showBanner("Rehearsing clip " + clipName + " at " + hz.toFixed(1) + " Hz", true);
      }
    });
  }

  if (clearAirBtn) {
    clearAirBtn.addEventListener("click", function () {
      postJson("/v1/operator/clear", {}).catch(function (err) {
        showBanner("Clear failed: " + err.message, false);
      });
    });
  }

  if (manualSpotBtn && manualCardInput) {
    manualSpotBtn.addEventListener("click", function () {
      const cid = manualCardInput.value.trim();
      if (!cid) return;
      spotlightCard(cid);
      manualCardInput.value = "";
    });
  }

  if (applyAutoBtn) {
    applyAutoBtn.addEventListener("click", function () {
      const payload = {
        autoSpotlight: Boolean(autoToggle && autoToggle.checked),
        autoSpotlightTtlSec: Number.parseFloat(autoTtlInput.value || "8"),
        autoSpotlightCooldownSec: Number.parseFloat(autoCooldownInput.value || "4"),
      };
      postJson("/v1/operator/config", payload)
        .then(function () { showBanner("Auto-spotlight settings updated.", true); })
        .catch(function (err) { showBanner("Config error: " + err.message, false); });
    });
  }

  if (deckTextarea) {
    deckTextarea.addEventListener("input", function () { deckDirty = true; });
  }
  if (applyDeckBtn && deckTextarea) {
    applyDeckBtn.addEventListener("click", function () {
      const lines = deckTextarea.value.split(/\\r?\\n/);
      const boost = Number.parseFloat(boostInput.value || "0.06");
      postJson("/v1/operator/config", { deckPrior: lines, allowlistBoost: boost })
        .then(function () {
          deckDirty = false;
          showBanner("Deck prior applied.", true);
        })
        .catch(function (err) { showBanner("Deck prior error: " + err.message, false); });
    });
  }

  if (excludeInput) {
    excludeInput.addEventListener("input", function () { excludeDirty = true; });
  }
  if (presetFacecamBtn && excludeInput) {
    presetFacecamBtn.addEventListener("click", function () {
      const line = "0.78, 0.0, 0.22, 0.28";
      const cur = excludeInput.value.trim();
      if (!cur.includes(line)) {
        excludeInput.value = cur ? (cur + "\\n" + line) : line;
        excludeDirty = true;
      }
    });
  }
  if (applyExcludeBtn && excludeInput) {
    applyExcludeBtn.addEventListener("click", function () {
      let rects;
      try {
        rects = parseExcludeText(excludeInput.value);
      } catch (err) {
        showBanner(err.message, false);
        return;
      }
      postJson("/v1/operator/config", { excludeRects: rects })
        .then(function () {
          excludeDirty = false;
          showBanner("Exclusion regions updated.", true);
        })
        .catch(function (err) { showBanner("Exclude error: " + err.message, false); });
    });
  }

  function scheduleReconnect() {
    if (closedByPage || reconnectTimer !== null) return;
    const delay = reconnectDelayMs;
    reconnectDelayMs = Math.min(10000, reconnectDelayMs * 2);
    reconnectTimer = window.setTimeout(function () {
      reconnectTimer = null;
      connect();
    }, delay);
  }

  let activeSource = null;

  function connect() {
    if (closedByPage) return;
    if (activeSource) activeSource.close();
    const source = new EventSource("/events");
    activeSource = source;
    source.addEventListener("open", function () {
      lastSeq = 0;
      reconnectDelayMs = 1000;
      if (connDot) connDot.classList.add("is-online");
      if (connLabel) connLabel.textContent = "Live SSE";
      refreshChapters(false);
    });
    source.addEventListener("table.snapshot", function (e) {
      try {
        const ev = JSON.parse(e.data);
        if (ev && ev.schemaVersion === 1 && ev.payload && typeof ev.seq === "number" && ev.seq > lastSeq) {
          lastSeq = ev.seq;
          applySnapshot(ev.payload);
        }
      } catch (_) {}
    });
    source.addEventListener("error", function () {
      if (connDot) connDot.classList.remove("is-online");
      if (connLabel) connLabel.textContent = "Reconnecting";
      if (source.readyState === EventSource.CLOSED) {
        scheduleReconnect();
      }
    });
  }

  window.addEventListener("pagehide", function () {
    closedByPage = true;
    if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
    if (chaptersRefreshTimer !== null) {
      window.clearTimeout(chaptersRefreshTimer);
      chaptersRefreshTimer = null;
    }
    stopBrowserCamera();
    stopLocalClip();
    if (activeSource) {
      activeSource.close();
      activeSource = null;
    }
  });

  // Tick TTL countdown cleanly once per second.
  window.setInterval(function () {
    if (state && state.spotlight && typeof state.spotlight.expiresAt === "number") {
      renderSpotlightPreview(state);
    }
  }, 1000);

  connect();
})();
"""


def render_overlay_html(display_name: str) -> str:
    """Return the transparent OBS Browser Source HTML shell for ``/overlay``."""
    safe_title = escape(f"{display_name} Overlay")
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{safe_title}</title>\n"
        '  <link rel="stylesheet" href="/assets/overlay.css">\n'
        "</head>\n"
        "<body>\n"
        '  <main id="stage" class="stage" data-corner="bl" aria-live="polite">\n'
        '    <div id="anchor" class="spotlight-anchor"></div>\n'
        "  </main>\n"
        '  <script src="/assets/overlay.js" defer></script>\n'
        "</body>\n"
        "</html>\n"
    )


def render_desk_html(display_name: str) -> str:
    """Return the Obsidian Palette #1 Producer Desk HTML shell for ``/desk``."""
    safe_name = escape(display_name)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{safe_name} Broadcast Desk</title>\n"
        '  <link rel="stylesheet" href="/assets/desk.css">\n'
        "</head>\n"
        "<body>\n"
        '  <div class="shell">\n'
        '    <header class="topbar">\n'
        '      <div class="brand">\n'
        '        <div class="brand-mark" aria-hidden="true">TC</div>\n'
        "        <div>\n"
        '          <h1 class="brand-title">TabletopCV Broadcast Desk</h1>\n'
        '          <div class="brand-sub">\n'
        '            <span id="conn-dot" class="status-dot"></span>\n'
        '            <span id="conn-label">Connecting</span>\n'
        f'            <span id="game-pill" class="pill pill-violet">{safe_name}</span>\n'
        '            <span id="stats-label" class="mono">http · 0 frames</span>\n'
        "          </div>\n"
        "        </div>\n"
        "      </div>\n"
        '      <div class="top-actions">\n'
        '        <div class="obs-url-box">\n'
        '          <span id="obs-url" class="obs-url mono">/overlay</span>\n'
        '          <button id="copy-obs-btn" class="btn-sm" type="button">Copy URL</button>\n'
        "        </div>\n"
        '        <a class="btn-link" href="/overlay" target="_blank" rel="noopener noreferrer">Open Overlay</a>\n'
        '        <select id="cam-rate" aria-label="Browser camera rate">\n'
        '          <option value="0.5">0.5 Hz</option>\n'
        '          <option value="1">1.0 Hz</option>\n'
        '          <option value="1.5" selected>1.5 Hz</option>\n'
        '          <option value="2">2.0 Hz</option>\n'
        "        </select>\n"
        '        <button id="cam-btn" class="btn-cyan" type="button">Start Browser Camera</button>\n'
        '        <input id="media-file-input" class="is-hidden" type="file" accept="video/*,image/*" aria-label="Load local video clip or photo">\n'
        '        <button id="media-file-btn" type="button">Load Clip / Photo</button>\n'
        "      </div>\n"
        "    </header>\n"
        '    <div id="cam-status" class="cam-banner" role="status" aria-live="polite"></div>\n'
        '    <main class="workspace">\n'
        '      <section class="panel" aria-label="Live Digital Table View">\n'
        '        <div class="panel-header">\n'
        '          <h2 class="panel-title">Live Digital Table View</h2>\n'
        '          <span class="panel-hint">Click any card to spotlight on /overlay</span>\n'
        "        </div>\n"
        '        <div class="table-toolbar">\n'
        '          <div class="layout-group" role="group" aria-label="Table layout">\n'
        '            <button class="layout-btn" type="button" data-layout="2p_lr" aria-pressed="false">2P Left / Right</button>\n'
        '            <button class="layout-btn" type="button" data-layout="2p_lr_upright" aria-pressed="false">2P L/R (Upright)</button>\n'
        '            <button class="layout-btn" type="button" data-layout="2p_tb" aria-pressed="false">2P Top / Bottom</button>\n'
        '            <button class="layout-btn" type="button" data-layout="solo" aria-pressed="false">Solo</button>\n'
        '            <button class="layout-btn" type="button" data-layout="unset" aria-pressed="false">Unset</button>\n'
        "          </div>\n"
        '          <div class="row">\n'
        '            <button id="draw-roi-btn" class="btn-sm" type="button">Draw Table ROI</button>\n'
        '            <button id="clear-roi-btn" class="btn-sm" type="button">Clear ROI</button>\n'
        "          </div>\n"
        "        </div>\n"
        '        <div id="layout-suggestion-bar" class="suggestion-bar is-hidden" role="status" aria-live="polite">\n'
        '          <span id="layout-suggestion-text"></span>\n'
        '          <button id="apply-suggestion-btn" class="btn-primary btn-sm" type="button">Apply suggested layout</button>\n'
        "        </div>\n"
        '        <div id="table-stage" class="table-stage"></div>\n'
        '        <div id="clip-controls" class="clip-bar is-hidden" role="group" aria-label="Clip playback controls">\n'
        '          <div class="clip-meta">\n'
        '            <span id="clip-name" class="clip-name">Clip</span>\n'
        '            <span id="clip-time" class="mono panel-hint">0:00 / 0:00</span>\n'
        "          </div>\n"
        '          <div class="row">\n'
        '            <button id="clip-play-btn" class="btn-sm" type="button">Pause</button>\n'
        '            <label class="toggle"><input id="clip-loop-toggle" type="checkbox"> Loop</label>\n'
        '            <button id="clip-stop-btn" class="btn-rose btn-sm" type="button">Stop Clip</button>\n'
        "          </div>\n"
        "        </div>\n"
        '        <div class="legend">\n'
        '          <span class="legend-item"><span class="swatch swatch-violet"></span>Locked / On Air</span>\n'
        '          <span class="legend-item"><span class="swatch swatch-cyan"></span>Tapped / Rotated</span>\n'
        '          <span class="legend-item"><span class="swatch swatch-rose"></span>Held / Suspect HUD</span>\n'
        "        </div>\n"
        "      </section>\n"
        '      <aside class="panel" aria-label="Live Cards Rail">\n'
        '        <div class="panel-header">\n'
        '          <h2 class="panel-title">Live Cards</h2>\n'
        '          <span id="rail-count" class="pill mono">0 live</span>\n'
        "        </div>\n"
        '        <div id="rail-list" class="rail-list"></div>\n'
        "      </aside>\n"
        "    </main>\n"
        '    <section class="controls-grid" aria-label="On-Air Control Bar">\n'
        '      <div class="panel">\n'
        '        <div class="panel-header">\n'
        '          <h2 class="panel-title">On Air</h2>\n'
        '          <button id="clear-air-btn" class="btn-rose btn-sm" type="button">Clear Air</button>\n'
        "        </div>\n"
        '        <div id="spot-preview" class="spot-preview"></div>\n'
        '        <div class="row">\n'
        '          <input id="manual-card-id" type="text" placeholder="Pin card ID" aria-label="Pin card ID">\n'
        '          <button id="manual-spot-btn" class="btn-sm" type="button">Spotlight</button>\n'
        "        </div>\n"
        '        <div class="row">\n'
        '          <label class="toggle"><input id="auto-spotlight-toggle" type="checkbox"> Auto-Spotlight</label>\n'
        '          <label class="field-label">TTL <input id="auto-ttl-input" type="number" min="1" max="3600" step="1" value="8"></label>\n'
        '          <label class="field-label">Cooldown <input id="auto-cooldown-input" type="number" min="0" max="600" step="1" value="4"></label>\n'
        '          <button id="apply-auto-btn" class="btn-sm" type="button">Apply</button>\n'
        "        </div>\n"
        "      </div>\n"
        '      <div class="panel">\n'
        '        <div class="panel-header">\n'
        '          <h2 class="panel-title">Decklist Prior</h2>\n'
        '          <label class="field-label">Boost <input id="boost-input" type="number" min="0" max="0.5" step="0.01" value="0.06"></label>\n'
        "        </div>\n"
        '        <textarea id="deck-prior-input" class="mono" placeholder="One card ID or name per line"></textarea>\n'
        '        <div class="row">\n'
        '          <button id="apply-deck-btn" class="btn-primary btn-sm" type="button">Apply Deck Prior</button>\n'
        "        </div>\n"
        "      </div>\n"
        '      <div class="panel">\n'
        '        <div class="panel-header">\n'
        '          <h2 class="panel-title">Exclude Regions</h2>\n'
        '          <button id="preset-facecam-btn" class="btn-sm" type="button">Add Top-Right Facecam</button>\n'
        "        </div>\n"
        '        <textarea id="exclude-rects-input" class="mono" placeholder="x, y, w, h per line (0..1)"></textarea>\n'
        '        <div class="row">\n'
        '          <button id="apply-exclude-btn" class="btn-sm" type="button">Apply Regions</button>\n'
        "        </div>\n"
        "      </div>\n"
        "    </section>\n"
        '    <section class="panel" aria-label="Session Chapters">\n'
        '      <div class="panel-header">\n'
        '        <div class="row">\n'
        '          <h2 class="panel-title">Session Chapters</h2>\n'
        '          <span id="chapters-count" class="pill mono">0 cards</span>\n'
        "        </div>\n"
        '        <div class="row">\n'
        '          <button id="refresh-chapters-btn" class="btn-sm" type="button">Refresh</button>\n'
        '          <button id="copy-chapters-btn" class="btn-primary btn-sm" type="button">Copy YouTube Chapters</button>\n'
        '          <button id="download-chapters-btn" class="btn-sm" type="button">Download JSON</button>\n'
        '          <button id="reset-chapters-btn" class="btn-rose btn-sm" type="button">Reset Chapters</button>\n'
        "        </div>\n"
        "      </div>\n"
        '      <pre id="chapters-preview" class="chapters-preview mono is-empty">No cards recorded yet.</pre>\n'
        "    </section>\n"
        "  </div>\n"
        '  <video id="cam-video" class="hidden-media" muted playsinline></video>\n'
        '  <video id="clip-video" class="hidden-media" muted playsinline preload="auto"></video>\n'
        '  <canvas id="cam-canvas" class="hidden-media"></canvas>\n'
        '  <script src="/assets/desk.js" defer></script>\n'
        "</body>\n"
        "</html>\n"
    )


STATIC_ASSETS: dict[str, tuple[str, bytes]] = {
    "overlay.css": ("text/css; charset=utf-8", OVERLAY_CSS.encode("utf-8")),
    "overlay.js": ("application/javascript; charset=utf-8", OVERLAY_JS.encode("utf-8")),
    "desk.css": ("text/css; charset=utf-8", DESK_CSS.encode("utf-8")),
    "desk.js": ("application/javascript; charset=utf-8", DESK_JS.encode("utf-8")),
}
