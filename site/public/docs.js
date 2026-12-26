// SPDX-License-Identifier: Apache-2.0
// TabletopCV Documentation (/docs/) interactions:
//  1. Instant client-side search over /docs/search-index.json (pure DOM APIs, zero innerHTML).
//  2. Responsive mobile navigation drawer (<dialog> modal with Escape/backdrop dismiss & focus restore).
//  3. Right-rail "On this page" TOC scrollspy via IntersectionObserver.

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

initDocsSearch();
initDocsDrawer();
initTocScrollspy();
