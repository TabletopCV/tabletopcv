// SPDX-License-Identifier: Apache-2.0
// TabletopCV Documentation (/docs/) interactions:
//  1. Instant client-side search over /docs/search-index.json (pure DOM APIs, zero innerHTML).
//  2. Responsive mobile navigation drawer (<dialog> modal with Escape/backdrop dismiss).
//  3. Right-rail "On this page" TOC scrollspy via IntersectionObserver.
//  4. CSP-pure Mermaid diagram lightbox (data-zoom attribute zoom, drag-to-pan, standalone themed SVG new-tab).

const SVG_NS = "http://www.w3.org/2000/svg";
const ZOOM_STEPS = ["fit", "100", "150", "200", "250", "300", "400"];
const STANDALONE_SVG_VARS = [
  "--bg",
  "--fg",
  "--muted",
  "--line",
  "--accent",
  "--surface",
  "--border",
  "--_text",
  "--_text-sec",
  "--_text-muted",
  "--_text-faint",
  "--_line",
  "--_arrow",
  "--_node-fill",
  "--_node-stroke",
  "--_group-fill",
  "--_group-hdr",
  "--_inner-stroke",
  "--_key-badge",
];

let searchIndexPromise = null;

function loadSearchIndex() {
  if (!searchIndexPromise) {
    searchIndexPromise = fetch("/docs/search-index.json")
      .then((res) => (res.ok ? res.json() : []))
      .catch(() => []);
  }
  return searchIndexPromise;
}

function scoreEntry(entry, terms, rawLower) {
  const titleLower = String(entry.title || "").toLowerCase();
  const headingLower = String(entry.heading || "").toLowerCase();
  const summaryLower = String(entry.summary || "").toLowerCase();
  const textLower = String(entry.text || "").toLowerCase();
  const headings = Array.isArray(entry.headings) ? entry.headings : [];

  let score = 0;
  let matchedHeading = null;

  if (titleLower === rawLower || headingLower === rawLower) score += 24;
  else if (titleLower.includes(rawLower)) score += 14;

  for (const term of terms) {
    let termScore = 0;
    if (titleLower.includes(term)) termScore += 10;
    else if (headingLower.includes(term)) termScore += 8;

    for (const h of headings) {
      const hLower = String(h.text || "").toLowerCase();
      if (hLower.includes(term)) {
        termScore += 6;
        if (!matchedHeading) matchedHeading = h;
        break;
      }
    }

    if (summaryLower.includes(term)) termScore += 3;
    if (textLower.includes(term)) termScore += 1;

    if (termScore === 0) return null;
    score += termScore;
  }

  return { entry, score, matchedHeading };
}

function wireSearchWidget(root) {
  const input = root.querySelector('input[type="search"]');
  const list = root.querySelector(".docs-search-results");
  const status = root.querySelector('[role="status"]');
  if (!(input instanceof HTMLInputElement) || !(list instanceof HTMLElement)) return;

  let activeIdx = -1;

  function closeList() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    activeIdx = -1;
  }

  function updateFocusedLink() {
    const links = Array.from(list.querySelectorAll("a"));
    links.forEach((a, i) => a.classList.toggle("is-focused", i === activeIdx));
  }

  async function renderResults() {
    const raw = input.value.trim();
    if (!raw) {
      list.replaceChildren();
      closeList();
      if (status) status.textContent = "";
      return;
    }

    const index = await loadSearchIndex();
    const rawLower = raw.toLowerCase();
    const terms = rawLower.split(/\s+/).filter(Boolean);
    const hits = [];
    for (const entry of index) {
      const scored = scoreEntry(entry, terms, rawLower);
      if (scored) hits.push(scored);
    }
    hits.sort((a, b) => b.score - a.score || a.entry.title.localeCompare(b.entry.title));
    const top = hits.slice(0, 8);

    list.replaceChildren();
    activeIdx = -1;

    if (top.length === 0) {
      const li = document.createElement("li");
      li.className = "docs-search-empty";
      li.textContent = `No matches for "${raw}".`;
      list.append(li);
      if (status) status.textContent = "No documentation matches found.";
    } else {
      for (const hit of top) {
        const li = document.createElement("li");
        const a = document.createElement("a");
        const href = hit.matchedHeading ? `${hit.entry.url}#${hit.matchedHeading.id}` : hit.entry.url;
        a.href = href;

        const title = document.createElement("span");
        title.className = "docs-search-title";
        title.textContent = hit.matchedHeading
          ? `${hit.entry.title}: ${hit.matchedHeading.text}`
          : hit.entry.title;

        const meta = document.createElement("span");
        meta.className = "docs-search-meta";
        meta.textContent = hit.entry.section || "Docs";

        const snippet = document.createElement("span");
        snippet.className = "docs-search-snippet";
        snippet.textContent = hit.entry.summary || "";

        a.append(title, meta, snippet);
        li.append(a);
        list.append(li);
      }
      if (status) status.textContent = `${top.length} documentation ${top.length === 1 ? "match" : "matches"} shown.`;
    }

    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
  }

  input.addEventListener("focus", () => {
    void loadSearchIndex();
    if (input.value.trim()) void renderResults();
  });
  input.addEventListener("input", () => {
    void renderResults();
  });
  input.addEventListener("keydown", (event) => {
    const links = Array.from(list.querySelectorAll("a"));
    if (event.key === "Escape") {
      closeList();
      input.blur();
      return;
    }
    if (list.hidden || links.length === 0) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      activeIdx = (activeIdx + 1) % links.length;
      updateFocusedLink();
      links[activeIdx]?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      activeIdx = (activeIdx - 1 + links.length) % links.length;
      updateFocusedLink();
      links[activeIdx]?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter" && activeIdx >= 0) {
      event.preventDefault();
      links[activeIdx]?.click();
    }
  });

  document.addEventListener("click", (event) => {
    if (event.target instanceof Node && !root.contains(event.target)) {
      closeList();
    }
  });
}

function initDocsSearch() {
  for (const root of document.querySelectorAll("[data-docs-search]")) {
    wireSearchWidget(root);
  }

  document.addEventListener("keydown", (event) => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
    const active = document.activeElement;
    if (
      active instanceof HTMLInputElement ||
      active instanceof HTMLTextAreaElement ||
      (active instanceof HTMLElement && active.isContentEditable)
    ) {
      return;
    }
    const desktopInput = document.getElementById("docs-search-input");
    if (desktopInput instanceof HTMLInputElement && desktopInput.offsetParent !== null) {
      event.preventDefault();
      desktopInput.focus();
      desktopInput.select();
    }
  });
}

function initDocsDrawer() {
  const drawer = document.getElementById("docs-drawer");
  const openBtn = document.getElementById("docs-drawer-open");
  const closeBtn = document.getElementById("docs-drawer-close");
  const drawerBody = document.getElementById("docs-drawer-body");
  const sidebar = document.getElementById("docs-sidebar");
  if (!(drawer instanceof HTMLDialogElement) || !openBtn || !closeBtn || !drawerBody || !sidebar) return;

  let populated = false;

  function ensureDrawerContent() {
    if (populated) return;
    populated = true;
    const searchClone = sidebar.querySelector("[data-docs-search]")?.cloneNode(true);
    const navClone = sidebar.querySelector(".docs-nav")?.cloneNode(true);
    if (searchClone instanceof HTMLElement) {
      const input = searchClone.querySelector('input[type="search"]');
      const label = searchClone.querySelector("label");
      const list = searchClone.querySelector(".docs-search-results");
      const status = searchClone.querySelector('[role="status"]');
      if (input) {
        input.id = "docs-drawer-search-input";
        input.setAttribute("aria-controls", "docs-drawer-search-results");
      }
      if (label) label.setAttribute("for", "docs-drawer-search-input");
      if (list) list.id = "docs-drawer-search-results";
      if (status) status.id = "docs-drawer-search-status";
      drawerBody.append(searchClone);
      wireSearchWidget(searchClone);
    }
    if (navClone instanceof HTMLElement) {
      drawerBody.append(navClone);
    }
  }

  function openDrawer() {
    ensureDrawerContent();
    drawer.showModal();
    openBtn.setAttribute("aria-expanded", "true");
  }

  function closeDrawer() {
    if (drawer.open) drawer.close();
  }

  openBtn.addEventListener("click", openDrawer);
  closeBtn.addEventListener("click", closeDrawer);
  drawer.addEventListener("close", () => {
    openBtn.setAttribute("aria-expanded", "false");
    openBtn.focus();
  });
  drawer.addEventListener("click", (event) => {
    const sheet = drawer.querySelector(".docs-drawer-sheet");
    if (event.target === drawer && sheet && !sheet.contains(event.target)) {
      closeDrawer();
      return;
    }
    if (event.target instanceof Element && event.target.closest("a[href]")) {
      closeDrawer();
    }
  });
}

function initTocScrollspy() {
  const tocLinks = Array.from(document.querySelectorAll(".docs-toc a[href^='#']"));
  if (tocLinks.length === 0 || typeof IntersectionObserver !== "function") return;

  const byId = new Map();
  const headings = [];
  for (const link of tocLinks) {
    const id = link.getAttribute("href")?.slice(1);
    if (!id) continue;
    const el = document.getElementById(id);
    if (el) {
      byId.set(id, link);
      headings.push(el);
    }
  }
  if (headings.length === 0) return;

  function setActive(id) {
    for (const [key, link] of byId) {
      const active = key === id;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (visible.length > 0 && visible[0].target.id) {
        setActive(visible[0].target.id);
      }
    },
    { rootMargin: "-80px 0px -65% 0px", threshold: 0 },
  );

  for (const heading of headings) observer.observe(heading);
  setActive(headings[0].id);
}

function resolveCssVar(computed, name, depth = 0) {
  if (depth > 6) return "";
  const raw = computed.getPropertyValue(name).trim();
  if (!raw) return "";
  return raw.replace(/var\((--[A-Za-z0-9_-]+)(?:\s*,\s*([^)]+))?\)/g, (_m, inner, fallback) => {
    const resolved = resolveCssVar(computed, inner, depth + 1);
    return resolved || (fallback ? fallback.trim() : "");
  });
}

function buildStandaloneThemedSvg(sourceSvg) {
  const computed = getComputedStyle(sourceSvg);
  const resolvedVars = new Map();
  for (const name of STANDALONE_SVG_VARS) {
    const val = resolveCssVar(computed, name);
    if (val) resolvedVars.set(name, val);
  }
  const bg = resolvedVars.get("--bg") || getComputedStyle(document.body).backgroundColor || "#fcf9fe";

  const clone = sourceSvg.cloneNode(true);
  clone.setAttribute("xmlns", SVG_NS);
  clone.setAttribute("font-family", "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif");

  const vb = (clone.getAttribute("viewBox") || "").trim().split(/\s+/);
  if (vb.length === 4) {
    const bgRect = document.createElementNS(SVG_NS, "rect");
    bgRect.setAttribute("x", vb[0]);
    bgRect.setAttribute("y", vb[1]);
    bgRect.setAttribute("width", vb[2]);
    bgRect.setAttribute("height", vb[3]);
    bgRect.setAttribute("fill", bg);
    clone.insertBefore(bgRect, clone.firstChild);
  }

  let xml = new XMLSerializer().serializeToString(clone);
  xml = xml.replace(/var\((--[A-Za-z0-9_-]+)\)/g, (match, varName) => {
    const val = resolvedVars.get(varName) || resolveCssVar(computed, varName);
    return val || match;
  });
  return xml;
}

function openSvgInNewTab(sourceSvg) {
  const xml = buildStandaloneThemedSvg(sourceSvg);
  const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
  const blobUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = blobUrl;
  link.target = "_blank";
  link.rel = "noopener";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 60_000);
}

function initDiagramLightbox() {
  const lightbox = document.getElementById("docs-lightbox");
  const titleEl = document.getElementById("docs-lightbox-title");
  const stage = document.getElementById("docs-lightbox-stage");
  const zoomOutBtn = document.getElementById("docs-lightbox-zoom-out");
  const zoomInBtn = document.getElementById("docs-lightbox-zoom-in");
  const zoomPill = document.getElementById("docs-lightbox-zoom-pill");
  const fitBtn = document.getElementById("docs-lightbox-fit");
  const newTabBtn = document.getElementById("docs-lightbox-newtab");
  const closeBtn = document.getElementById("docs-lightbox-close");
  if (
    !(lightbox instanceof HTMLDialogElement) ||
    !titleEl ||
    !stage ||
    !(zoomOutBtn instanceof HTMLButtonElement) ||
    !(zoomInBtn instanceof HTMLButtonElement) ||
    !zoomPill ||
    !(fitBtn instanceof HTMLButtonElement) ||
    !(newTabBtn instanceof HTMLButtonElement) ||
    !(closeBtn instanceof HTMLButtonElement)
  ) {
    return;
  }

  let zoomIdx = 0;
  let activeSourceSvg = null;

  function applyZoom(nextIdx) {
    zoomIdx = Math.max(0, Math.min(ZOOM_STEPS.length - 1, nextIdx));
    const step = ZOOM_STEPS[zoomIdx];
    stage.setAttribute("data-zoom", step);
    zoomPill.textContent = step === "fit" ? "Fit" : `${step}%`;
    zoomOutBtn.disabled = zoomIdx === 0;
    zoomInBtn.disabled = zoomIdx === ZOOM_STEPS.length - 1;
    fitBtn.disabled = zoomIdx === 0;
  }

  function openLightbox(figure) {
    const sourceSvg = figure.querySelector("svg.mmd-svg");
    if (!(sourceSvg instanceof SVGSVGElement)) return;
    activeSourceSvg = sourceSvg;
    const label = figure.getAttribute("data-diagram-label") || "Diagram";
    titleEl.textContent = label;
    const clone = sourceSvg.cloneNode(true);
    stage.replaceChildren(clone);
    applyZoom(0);
    stage.scrollLeft = 0;
    stage.scrollTop = 0;
    lightbox.showModal();
  }

  // Wire inline figure toolbar buttons and click-to-expand on the diagram canvas.
  for (const figure of document.querySelectorAll("figure.docs-mermaid")) {
    const expandBtn = figure.querySelector("[data-diagram-expand]");
    const figNewTabBtn = figure.querySelector("[data-diagram-newtab]");
    const scrollBox = figure.querySelector(".docs-mermaid-scroll");

    if (expandBtn instanceof HTMLButtonElement) {
      expandBtn.addEventListener("click", () => openLightbox(figure));
    }
    if (figNewTabBtn instanceof HTMLButtonElement) {
      figNewTabBtn.addEventListener("click", () => {
        const svg = figure.querySelector("svg.mmd-svg");
        if (svg instanceof SVGSVGElement) openSvgInNewTab(svg);
      });
    }
    if (scrollBox instanceof HTMLElement) {
      let downX = 0;
      let downY = 0;
      scrollBox.addEventListener("pointerdown", (e) => {
        downX = e.clientX;
        downY = e.clientY;
      });
      scrollBox.addEventListener("click", (e) => {
        const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
        const selection = window.getSelection()?.toString() ?? "";
        if (moved < 6 && selection.length === 0) {
          openLightbox(figure);
        }
      });
    }
  }

  zoomOutBtn.addEventListener("click", () => applyZoom(zoomIdx - 1));
  zoomInBtn.addEventListener("click", () => applyZoom(zoomIdx + 1));
  fitBtn.addEventListener("click", () => {
    applyZoom(0);
    stage.scrollLeft = 0;
    stage.scrollTop = 0;
  });
  newTabBtn.addEventListener("click", () => {
    const liveSvg = stage.querySelector("svg.mmd-svg") || activeSourceSvg;
    if (liveSvg instanceof SVGSVGElement) openSvgInNewTab(liveSvg);
  });
  closeBtn.addEventListener("click", () => {
    if (lightbox.open) lightbox.close();
  });

  lightbox.addEventListener("close", () => {
    lightbox.returnValue = "";
    stage.replaceChildren();
    activeSourceSvg = null;
  });

  // Keyboard shortcuts while lightbox is open: +, =, -, 0 (Esc handled natively by showModal).
  lightbox.addEventListener("keydown", (event) => {
    if (event.altKey) return;
    if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      applyZoom(zoomIdx + 1);
    } else if (event.key === "-" || event.key === "_") {
      event.preventDefault();
      applyZoom(zoomIdx - 1);
    } else if (event.key === "0") {
      event.preventDefault();
      applyZoom(0);
      stage.scrollLeft = 0;
      stage.scrollTop = 0;
    }
  });

  // Ctrl/Meta + wheel zooms smoothly without mutating inline styles.
  stage.addEventListener(
    "wheel",
    (event) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      applyZoom(zoomIdx + (event.deltaY < 0 ? 1 : -1));
    },
    { passive: false },
  );

  // Pointer drag-to-scroll inside the lightbox stage.
  let panning = false;
  let panStartX = 0;
  let panStartY = 0;
  let panScrollLeft = 0;
  let panScrollTop = 0;

  stage.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    panning = true;
    panStartX = event.clientX;
    panStartY = event.clientY;
    panScrollLeft = stage.scrollLeft;
    panScrollTop = stage.scrollTop;
    stage.classList.add("is-panning");
    if (typeof stage.setPointerCapture === "function") {
      stage.setPointerCapture(event.pointerId);
    }
  });

  stage.addEventListener("pointermove", (event) => {
    if (!panning) return;
    stage.scrollLeft = panScrollLeft - (event.clientX - panStartX);
    stage.scrollTop = panScrollTop - (event.clientY - panStartY);
  });

  function stopPanning(event) {
    if (!panning) return;
    panning = false;
    stage.classList.remove("is-panning");
    if (typeof stage.releasePointerCapture === "function" && stage.hasPointerCapture?.(event.pointerId)) {
      stage.releasePointerCapture(event.pointerId);
    }
  }
  stage.addEventListener("pointerup", stopPanning);
  stage.addEventListener("pointercancel", stopPanning);

  // Safari fallback for closedby="any": require BOTH pointerdown and pointerup outside the dialog
  // so pan-dragging inside the diagram and releasing over the backdrop never dismisses accidentally.
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dlg) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    lightbox.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, lightbox);
    });
    lightbox.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, lightbox)) lightbox.close();
      pressedOutside = false;
    });
  }
}

initDocsSearch();
initDocsDrawer();
initTocScrollspy();
initDiagramLightbox();
