// SPDX-License-Identifier: Apache-2.0
// TabletopCV landing page interactions:
//  1. Color-scheme toggle (system default + explicit light/dark override synced across tabs).
//  2. Interactive tabletop hero stage (both deploy-time real frames from /media/manifest.json
//     and open-source placeholder fallback, plus optional 0:36 reel toggle).
//  3. Opt-in community showcase rendering (populated once authors opt in).
//  4. Accessible tabs (selection follows focus, arrow/Home/End fallback where focusgroup is
//     unsupported, and beforematch sync for hidden="until-found").
//  5. Copy buttons via Invoker Commands (`command="--copy"`) with click fallback & VoiceOver repeat.

const SVG_NS = "http://www.w3.org/2000/svg";
const SAFE_MEDIA_PATH = /^\/media\/[A-Za-z0-9._/-]+$/;
const THEME_STORE = "color-scheme";

// Opt-in community projects built on TabletopCV.
// Add one entry after receiving explicit permission from the author:
// { name: "Project", game: "Game", blurb: "One-line summary", url: "https://...", author: "@handle" }
const COMMUNITY_PROJECTS = [
  {
    name: "Scryframe",
    game: "Magic: The Gathering",
    blurb: "MTG hover extension with Scryfall previews",
    url: "https://chromewebstore.google.com/detail/scryframe/mlmogdcgfhbhanmnhimogapcipponohj",
    author: "Yureeh",
  },
];

const FALLBACK_GAMES = {
  riftbound: {
    label: "Riftbound",
    cards: {
      locked: { name: "Jinx, Loose Cannon", id: "OGN-251", state: "locked", meta: "Riftbound · Locked" },
      held: { name: "Darius, Trifarian", id: "OGN-027", state: "held", meta: "Riftbound · Held under hand" },
      rotated: { name: "Ahri, Nine-Tailed Fox", id: "OGN-255", state: "rotated", meta: "Riftbound · Rotated" },
    },
  },
  onepiece: {
    label: "One Piece",
    cards: {
      locked: { name: "Roronoa Zoro", id: "OP01-025", state: "locked", meta: "One Piece · Locked" },
      held: { name: "Monkey.D.Luffy", id: "ST01-012", state: "held", meta: "One Piece · Held under hand" },
      rotated: { name: "Nami", id: "OP01-016", state: "rotated", meta: "One Piece · Rotated" },
    },
  },
  yugioh: {
    label: "Yu-Gi-Oh!",
    cards: {
      locked: { name: "Dark Magician", id: "LOB-005", state: "locked", meta: "Yu-Gi-Oh! · Locked" },
      held: { name: "Blue-Eyes White Dragon", id: "LOB-001", state: "held", meta: "Yu-Gi-Oh! · Held under hand" },
      rotated: { name: "Ash Blossom & Joyous Spring", id: "MACR-036", state: "rotated", meta: "Yu-Gi-Oh! · Defense" },
    },
  },
  pokemon: {
    label: "Pokémon",
    cards: {
      locked: { name: "Pikachu ex", id: "PAL-063", state: "locked", meta: "Pokémon · Zero-shot lock (0% trained)" },
      held: { name: "Charizard ex", id: "OBF-125", state: "held", meta: "Pokémon · Held under hand" },
      rotated: { name: "Mew ex", id: "MEW-151", state: "rotated", meta: "Pokémon · Rotated" },
    },
  },
  vanguard: {
    label: "Vanguard",
    cards: {
      locked: { name: "Valgrowth of Expansive Summer", id: "DZ-BT12-038EN", state: "locked", meta: "Vanguard · Zero-shot lock" },
      held: { name: "Varga Dragres", id: "DZ-BT01-001", state: "held", meta: "Vanguard · Held under hand" },
      rotated: { name: "Blaze Maiden, Parama", id: "D-BT01-040", state: "rotated", meta: "Vanguard · Rested" },
    },
  },
};

function safeMediaUrl(rel) {
  if (typeof rel !== "string") return null;
  const normalized = rel.startsWith("/media/") ? rel : `/media/${rel.replace(/^\/+/, "")}`;
  if (!SAFE_MEDIA_PATH.test(normalized) || normalized.includes("..")) return null;
  return normalized;
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    el.setAttribute(key, String(value));
  }
  return el;
}

function updatePopout({ name, cardId, state, meta, thumbUrl, landscape }) {
  const popout = document.getElementById("stage-popout");
  const nameEl = document.getElementById("r-name");
  const idEl = document.getElementById("r-id");
  const metaEl = document.getElementById("r-meta");
  const thumbWrap = document.getElementById("popout-thumb");
  const fallback = document.getElementById("popout-thumb-fallback");

  if (popout) popout.dataset.state = state || "locked";
  if (nameEl) nameEl.textContent = name;
  if (idEl) idEl.textContent = cardId;
  if (metaEl) metaEl.textContent = meta;

  if (thumbWrap) {
    const existing = thumbWrap.querySelector("img.thumb-img");
    const safeThumb = safeMediaUrl(thumbUrl);
    const hintedLandscape = Boolean(landscape);
    if (safeThumb) {
      const img = existing instanceof HTMLImageElement ? existing : document.createElement("img");
      img.className = "thumb-img";
      img.alt = `${name} (${cardId})`;
      thumbWrap.dataset.activeThumb = safeThumb;
      thumbWrap.classList.toggle("thumb--landscape", hintedLandscape);

      const syncAspect = () => {
        if (thumbWrap.dataset.activeThumb !== safeThumb) return;
        const naturalLandscape =
          img.naturalWidth > 0 && img.naturalHeight > 0 && img.naturalWidth > img.naturalHeight;
        thumbWrap.classList.toggle("thumb--landscape", hintedLandscape || naturalLandscape);
      };
      img.onload = syncAspect;

      if (img.getAttribute("src") !== safeThumb) {
        img.src = safeThumb;
      }
      if (img.complete && img.naturalWidth > 0) {
        syncAspect();
      }
      if (!existing) thumbWrap.prepend(img);
      if (fallback) fallback.hidden = true;
    } else {
      delete thumbWrap.dataset.activeThumb;
      thumbWrap.classList.remove("thumb--landscape");
      if (existing) existing.remove();
      if (fallback) fallback.hidden = false;
    }
  }
}

function stateClass(state) {
  if (state === "held") return "hold";
  if (state === "rotated") return "rot";
  return "lock";
}

function tagTextForCard(card) {
  const idx = `#${card.index}`;
  if (card.state === "held") return `${idx} HELD · HAND`;
  if (card.state === "rotated") {
    if (typeof card.angleDeg === "number" && Math.abs(card.angleDeg) >= 1) {
      return `${idx} ROTATED · ↻ ${Math.round(Math.abs(card.angleDeg))}°`;
    }
    return `${idx} ROTATED`;
  }
  return `${idx} LOCKED`;
}

function initFallbackStage() {
  const switchEl = document.getElementById("game-switch");
  const hitsEl = document.getElementById("stage-hits");
  const fallbackGroup = document.getElementById("stage-fallback");
  if (!switchEl || !hitsEl || !fallbackGroup) return;

  const gameTabs = Array.from(switchEl.querySelectorAll('[role="tab"]'));
  const hitBtns = Array.from(hitsEl.querySelectorAll(".hit-card"));
  const cardGroups = Array.from(fallbackGroup.querySelectorAll(".ph-selectable"));

  let currentGame = "riftbound";
  let currentSlot = "locked";

  function sync() {
    const game = FALLBACK_GAMES[currentGame] || FALLBACK_GAMES.riftbound;
    const card = game.cards[currentSlot] || game.cards.locked;

    for (const tab of gameTabs) {
      const isSelected = tab.getAttribute("data-game") === currentGame;
      tab.setAttribute("aria-selected", String(isSelected));
      if (isSelected && typeof tab.scrollIntoView === "function") {
        tab.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }
    for (const btn of hitBtns) {
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-ph-card") === currentSlot));
    }
    for (const group of cardGroups) {
      const active = group.getAttribute("data-ph-card") === currentSlot;
      group.classList.toggle("is-selected", active);
      const ring = group.querySelector(".ring");
      if (ring) {
        if (active) ring.removeAttribute("hidden");
        else ring.setAttribute("hidden", "");
      }
    }

    updatePopout({
      name: card.name,
      cardId: card.id,
      state: card.state,
      meta: card.meta,
      thumbUrl: null,
    });
  }

  for (const tab of gameTabs) {
    tab.addEventListener("click", () => {
      const next = tab.getAttribute("data-game");
      if (next && next in FALLBACK_GAMES) {
        currentGame = next;
        currentSlot = "locked";
        sync();
      }
    });
  }

  for (const btn of hitBtns) {
    const slot = btn.getAttribute("data-ph-card");
    if (!slot) continue;
    btn.addEventListener("pointerenter", () => {
      currentSlot = slot;
      sync();
    });
    btn.addEventListener("focus", () => {
      currentSlot = slot;
      sync();
    });
    btn.addEventListener("click", () => {
      currentSlot = slot;
      sync();
    });
  }

  wireArrowNavigation(switchEl, gameTabs, (tab) => tab.click());
  sync();
}

function initRealMediaStage(manifest) {
  const games = Array.isArray(manifest?.games) ? manifest.games : [];
  if (games.length === 0) {
    initFallbackStage();
    return;
  }

  const switchEl = document.getElementById("game-switch");
  const frameEl = document.getElementById("stage-frame");
  const overlaySvg = document.getElementById("stage-overlay");
  const fallbackGroup = document.getElementById("stage-fallback");
  const dynamicGroup = document.getElementById("stage-dynamic");
  const hitsEl = document.getElementById("stage-hits");
  const slotEl = document.getElementById("stage-slot");
  const reelToggle = document.getElementById("reel-toggle");
  const reelLayer = document.getElementById("reel-layer");
  const reelClose = document.getElementById("reel-close");
  const videoEl = document.getElementById("hero-video");

  if (!switchEl || !frameEl || !overlaySvg || !dynamicGroup || !hitsEl) {
    initFallbackStage();
    return;
  }

  fallbackGroup?.remove();
  frameEl.dataset.hasMedia = "true";
  if (slotEl) slotEl.textContent = "Real tabletop frame · hover or select any card";

  // Wire optional deploy-time Hero Reel toggle (keep strictly hidden when absent).
  const reelUrl = safeMediaUrl(manifest.reel);
  const posterUrl = safeMediaUrl(manifest.reelPoster);
  if (reelToggle) reelToggle.hidden = !reelUrl;
  if (reelUrl && reelToggle && reelLayer && videoEl instanceof HTMLVideoElement) {
    reelToggle.hidden = false;
    if (posterUrl) videoEl.poster = posterUrl;
    reelToggle.addEventListener("click", () => {
      if (!videoEl.getAttribute("src")) {
        videoEl.setAttribute("src", reelUrl);
      }
      reelLayer.hidden = false;
      void videoEl.play().catch(() => {});
      reelClose?.focus();
    });
    reelClose?.addEventListener("click", () => {
      videoEl.pause();
      reelLayer.hidden = true;
      reelToggle.focus();
    });
  }

  // Build game switcher tabs from manifest.
  switchEl.replaceChildren();
  const gameTabs = games.map((game) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("role", "tab");
    btn.setAttribute("data-game", String(game.id));
    btn.textContent = String(game.label);
    switchEl.append(btn);
    return btn;
  });

  // Ensure a real <img> sits beneath the SVG overlay.
  let stillImg = frameEl.querySelector("img.stage-still");
  if (!(stillImg instanceof HTMLImageElement)) {
    stillImg = document.createElement("img");
    stillImg.className = "stage-still";
    stillImg.id = "stage-still";
    stillImg.decoding = "async";
    stillImg.setAttribute("fetchpriority", "high");
    frameEl.insertBefore(stillImg, overlaySvg);
  }

  let activeGameIdx = Math.max(0, games.findIndex((g) => g.id === manifest.defaultGame));
  let activeCardIdx = 0;
  let renderSeq = 0;

  // Preload all game stills and default card thumbnails in the background so game switching is
  // instant and detection quads never appear ahead of a freshly loaded still image.
  const preloadedImages = new Map();
  const decodedUrls = new Set();

  function preloadImage(url) {
    if (!url || preloadedImages.has(url)) return preloadedImages.get(url) ?? null;
    const img = new Image();
    img.decoding = "async";
    img.src = url;
    preloadedImages.set(url, img);
    if (typeof img.decode === "function") {
      void img.decode().then(() => decodedUrls.add(url)).catch(() => {});
    }
    return img;
  }

  function ensureImageDecoded(url) {
    if (!url) return Promise.resolve();
    if (decodedUrls.has(url)) return Promise.resolve();
    if (stillImg instanceof HTMLImageElement && stillImg.getAttribute("src") === url && stillImg.complete && stillImg.naturalWidth > 0) {
      decodedUrls.add(url);
      return Promise.resolve();
    }
    const img = preloadImage(url);
    if (!img) return Promise.resolve();
    if (img.complete && img.naturalWidth > 0) {
      decodedUrls.add(url);
      return Promise.resolve();
    }
    if (typeof img.decode === "function") {
      return img.decode().then(() => { decodedUrls.add(url); }).catch(() => {});
    }
    return new Promise((resolve) => {
      const done = () => {
        if (img.naturalWidth > 0) decodedUrls.add(url);
        resolve();
      };
      img.addEventListener("load", done, { once: true });
      img.addEventListener("error", done, { once: true });
    });
  }

  for (const g of games) {
    const u = safeMediaUrl(g.still);
    if (u) preloadImage(u);
    const gCards = Array.isArray(g.cards) ? g.cards : [];
    const defCard = gCards[typeof g.defaultCard === "number" && gCards[g.defaultCard] ? g.defaultCard : 0];
    const defThumb = defCard ? safeMediaUrl(defCard.thumb) : null;
    if (defThumb) preloadImage(defThumb);
  }

  async function renderGame(gameIdx) {
    const seq = ++renderSeq;
    activeGameIdx = gameIdx;
    const game = games[gameIdx];
    if (!game) return;
    const rawCards = Array.isArray(game.cards) ? game.cards : [];
    // Drop any degenerate off-frame quads whose projected vertices explode far outside the frame.
    const cards = rawCards.filter(
      (c) =>
        Array.isArray(c?.quad) &&
        c.quad.length === 4 &&
        c.quad.every(([nx, ny]) => Number.isFinite(nx) && Number.isFinite(ny) && nx >= -0.25 && nx <= 1.25 && ny >= -0.25 && ny <= 1.25),
    );
    activeCardIdx = typeof game.defaultCard === "number" && cards[game.defaultCard] ? game.defaultCard : 0;

    for (let i = 0; i < gameTabs.length; i += 1) {
      const isSelected = i === gameIdx;
      gameTabs[i].setAttribute("aria-selected", String(isSelected));
      if (isSelected && typeof gameTabs[i].scrollIntoView === "function") {
        gameTabs[i].scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }

    const stillUrl = safeMediaUrl(game.still);
    if (stillUrl) {
      await ensureImageDecoded(stillUrl);
      if (seq !== renderSeq) return;
    }

    // Swap the decoded still and its matching detection quads in the same turn so they stay synced.
    if (stillUrl && stillImg instanceof HTMLImageElement) {
      stillImg.src = stillUrl;
      stillImg.alt = `${game.label} real tabletop gameplay frame with detected cards`;
    }

    const W = 1600;
    const H = 900;
    overlaySvg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    overlaySvg.setAttribute("aria-label", `${game.label} tabletop frame with ${cards.length} detected cards`);
    dynamicGroup.replaceChildren();
    hitsEl.replaceChildren();

    // 1. Hand occlusion polygons with rose hatch + dashed rose border.
    const hands = Array.isArray(game.hands) ? game.hands : [];
    for (const hand of hands) {
      if (!Array.isArray(hand?.quad) || hand.quad.length < 3) continue;
      const pts = hand.quad.map(([nx, ny]) => `${(nx * W).toFixed(1)},${(ny * H).toFixed(1)}`).join(" ");
      dynamicGroup.append(svgEl("polygon", { class: "hand", points: pts }));
    }

    // 2. Detected card quads (2.2x dark casing, semantic state stroke, 2.2x top edge, 4 corner dots, white outer selection ring).
    // Tag pills are collected into a top `<g class="stage-tags">` layer appended after all card
    // polygons so later card borders never overlap earlier card tag pills.
    const cardRings = [];
    const hitButtons = [];
    const tagsLayer = svgEl("g", { class: "stage-tags" });
    const pendingTagFits = [];

    cards.forEach((card, idx) => {
      if (!Array.isArray(card?.quad) || card.quad.length !== 4) return;
      const pts = card.quad.map(([nx, ny]) => [nx * W, ny * H]);
      const polyStr = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
      const cls = stateClass(card.state);

      const g = svgEl("g", { class: cls });
      g.append(svgEl("polygon", { class: "casing", points: polyStr }));
      g.append(svgEl("polygon", { class: "sig", points: polyStr }));
      // 2.2x heavy card-top edge (corner 0 -> corner 1)
      g.append(
        svgEl("line", {
          class: "top",
          x1: pts[0][0].toFixed(1),
          y1: pts[0][1].toFixed(1),
          x2: pts[1][0].toFixed(1),
          y2: pts[1][1].toFixed(1),
        }),
      );
      for (const [qx, qy] of pts) {
        g.append(svgEl("circle", { class: "dot", cx: qx.toFixed(1), cy: qy.toFixed(1), r: 8 }));
      }

      // Outer white selection ring (expanded radially by 12px so it never touches/recolors state stroke)
      const cx = pts.reduce((acc, p) => acc + p[0], 0) / 4;
      const cy = pts.reduce((acc, p) => acc + p[1], 0) / 4;
      const ringPts = pts
        .map(([qx, qy]) => {
          const dx = qx - cx;
          const dy = qy - cy;
          const len = Math.hypot(dx, dy) || 1;
          return `${(qx + (dx / len) * 14).toFixed(1)},${(qy + (dy / len) * 14).toFixed(1)}`;
        })
        .join(" ");
      const ring = svgEl("polygon", { class: "ring", points: ringPts });
      if (idx !== activeCardIdx) ring.setAttribute("hidden", "");
      g.append(ring);
      cardRings.push(ring);

      if (card.showTag) {
        const minX = Math.min(...pts.map((p) => p[0]));
        const minY = Math.min(...pts.map((p) => p[1]));
        const label = tagTextForCard(card);
        const tagW = Math.max(156, label.length * 14.8 + 34);
        const tx = Math.max(16, Math.min(minX, W - tagW - 16));
        const ty = Math.max(60, minY - 50);
        const tag = svgEl("g", { class: `tag ${cls}`, transform: `translate(${tx.toFixed(1)} ${ty.toFixed(1)})` });
        const inner = svgEl("g");
        const rect = svgEl("rect", { width: tagW.toFixed(0), height: 40, rx: 8 });
        const text = svgEl("text", { x: 14, y: 27 });
        text.textContent = label;
        inner.append(rect, text);
        tag.append(inner);
        tagsLayer.append(tag);
        pendingTagFits.push({ tag, rect, text, minX, ty, labelLen: label.length });
      }

      dynamicGroup.append(g);

      // Accessible bounding hit button over this card (clamp both ends to [0, 1] first).
      const xs = card.quad.map((p) => p[0]);
      const ys = card.quad.map((p) => p[1]);
      const minX = Math.max(0, Math.min(1, Math.min(...xs)));
      const maxX = Math.max(0, Math.min(1, Math.max(...xs)));
      const minY = Math.max(0, Math.min(1, Math.min(...ys)));
      const maxY = Math.max(0, Math.min(1, Math.max(...ys)));
      const left = minX * 100;
      const top = minY * 100;
      const width = Math.max(0, maxX - minX) * 100;
      const height = Math.max(0, maxY - minY) * 100;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hit-card";
      btn.style.left = `${left.toFixed(2)}%`;
      btn.style.top = `${top.toFixed(2)}%`;
      btn.style.width = `${width.toFixed(2)}%`;
      btn.style.height = `${height.toFixed(2)}%`;
      btn.setAttribute("aria-pressed", String(idx === activeCardIdx));
      btn.setAttribute("aria-label", `Inspect card ${card.index}: ${card.name}`);
      btn.addEventListener("pointerenter", () => selectRealCard(idx));
      btn.addEventListener("focus", () => selectRealCard(idx));
      btn.addEventListener("click", () => selectRealCard(idx));
      hitsEl.append(btn);
      hitButtons.push(btn);
    });

    // Append tag layer last so every #N pill stays above every card polygon and corner dot.
    dynamicGroup.append(tagsLayer);

    // Fit tag pill widths to measured glyph length (and keep safe Martian Mono floor pre-font-load).
    const fitAllTags = () => {
      for (const tagInfo of pendingTagFits) {
        if (typeof tagInfo.text.getComputedTextLength !== "function") continue;
        const measured = tagInfo.text.getComputedTextLength();
        if (measured > 0) {
          const exactW = Math.max(Math.ceil(measured + 28), Math.ceil(tagInfo.labelLen * 14.8 + 34));
          tagInfo.rect.setAttribute("width", String(exactW));
          const exactTx = Math.max(16, Math.min(tagInfo.minX, W - exactW - 16));
          tagInfo.tag.setAttribute("transform", `translate(${exactTx.toFixed(1)} ${tagInfo.ty.toFixed(1)})`);
        }
      }
    };
    fitAllTags();
    if (document.fonts && typeof document.fonts.ready?.then === "function") {
      void document.fonts.ready.then(fitAllTags);
    }

    function selectRealCard(idx) {
      const card = cards[idx];
      if (!card) return;
      activeCardIdx = idx;
      cardRings.forEach((ring, i) => {
        if (i === idx) ring.removeAttribute("hidden");
        else ring.setAttribute("hidden", "");
      });
      hitButtons.forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === idx)));
      const rawState = String(card.stateLabel || "Locked").trim();
      const prefix = `${game.label} · `;
      const meta = rawState.startsWith(prefix) ? rawState : `${prefix}${rawState}`;
      updatePopout({
        name: String(card.name || "Recognized card"),
        cardId: String(card.cardId || ""),
        state: card.state || "locked",
        meta,
        thumbUrl: card.thumb || null,
        landscape: Boolean(card.landscape),
      });
    }

    if (cards.length > 0) selectRealCard(activeCardIdx);
  }

  gameTabs.forEach((tab, idx) => tab.addEventListener("click", () => { void renderGame(idx); }));
  wireArrowNavigation(switchEl, gameTabs, (tab) => tab.click());
  void renderGame(activeGameIdx);
}

function wireArrowNavigation(container, items, onActivate) {
  container.addEventListener("keydown", (event) => {
    const current = document.activeElement;
    const index = items.indexOf(current);
    if (index < 0) return;

    let next = -1;
    if (event.key === "ArrowRight") next = (index + 1) % items.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + items.length) % items.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = items.length - 1;
    else return;

    event.preventDefault();
    items[next]?.focus();
    onActivate(items[next]);
  });
}

async function initHeroStage() {
  const mediaMeta = document.querySelector('meta[name="tabletopcv-media"]');
  if (mediaMeta?.getAttribute("content") === "/media/manifest.json") {
    try {
      const res = await fetch("/media/manifest.json");
      if (res.ok) {
        const manifest = await res.json();
        initRealMediaStage(manifest);
        return;
      }
    } catch {
      // Fall back cleanly to vector stage if manifest is unreachable.
    }
  }
  initFallbackStage();
}

function initPathTabs() {
  const tablist = document.querySelector('.tabs [role="tablist"]');
  if (!tablist) return;
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const panels = tabs
    .map((tab) => document.querySelector(`[role="tabpanel"][aria-labelledby="${tab.id}"]`))
    .filter((panel) => panel instanceof HTMLElement);

  if (tabs.length === 0 || panels.length !== tabs.length) return;

  function activate(selected, moveFocus = false) {
    for (let i = 0; i < tabs.length; i += 1) {
      const isSelected = tabs[i] === selected;
      tabs[i].setAttribute("aria-selected", String(isSelected));
      tabs[i].toggleAttribute("focusgroupstart", isSelected);
      tabs[i].tabIndex = isSelected ? 0 : -1;
      if (isSelected) {
        panels[i].removeAttribute("hidden");
      } else {
        panels[i].setAttribute("hidden", "until-found");
      }
    }
    if (moveFocus) selected.focus();
  }

  for (const tab of tabs) {
    tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("focus", () => activate(tab));
  }

  for (let i = 0; i < panels.length; i += 1) {
    panels[i].addEventListener("beforematch", () => activate(tabs[i]));
  }

  // Deep-link hash support (#try, #watch alias, #create, #build) so links open the tab directly.
  const activateFromHash = () => {
    const rawSlug = location.hash.replace(/^#/, "").toLowerCase();
    const slug = rawSlug === "watch" ? "try" : rawSlug;
    if (!slug) return;
    const match = tabs.find((tab) => tab.id === `tab-${slug}`);
    if (!match) return;
    activate(match);
    const section = document.getElementById("start");
    if (section && typeof section.scrollIntoView === "function") {
      section.scrollIntoView({ block: "start" });
    }
  };
  activateFromHash();
  window.addEventListener("hashchange", activateFromHash);

  wireArrowNavigation(tablist, tabs, (tab) => activate(tab, true));
}

function initCopyButtons() {
  const timers = new WeakMap();
  let flip = false;

  async function runCopy(source, button) {
    const tip = button.parentElement?.querySelector(".copy-tip");
    clearTimeout(timers.get(button));
    delete button.dataset.copied;
    delete button.dataset.failed;

    try {
      await navigator.clipboard.writeText(source.textContent ?? "");
      button.dataset.copied = "";
      flip = !flip;
      if (tip) tip.textContent = flip ? "Copied" : "Copied\u00A0";
      timers.set(
        button,
        window.setTimeout(() => {
          delete button.dataset.copied;
          if (tip) tip.textContent = "";
        }, 2000),
      );
    } catch {
      button.dataset.failed = "";
      if (tip) tip.textContent = "Couldn't copy";
      timers.set(
        button,
        window.setTimeout(() => {
          delete button.dataset.failed;
          if (tip) tip.textContent = "";
        }, 2500),
      );
    }
  }

  const supportsInvoker = "CommandEvent" in window;
  if (supportsInvoker) {
    // Native `command` events do not bubble: listen in the capture phase on document.
    document.addEventListener("command", (event) => {
      if (event.command !== "--copy") return;
      const source = event.target;
      const button = event.source;
      if (source instanceof HTMLElement && button instanceof HTMLElement) {
        void runCopy(source, button);
      }
    }, true);
  } else {
    document.addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof Element)) return;
      const button = target.closest('button[command="--copy"]');
      if (!(button instanceof HTMLElement)) return;
      const targetId = button.getAttribute("commandfor");
      const source = targetId ? document.getElementById(targetId) : null;
      if (source instanceof HTMLElement) {
        void runCopy(source, button);
      }
    });
  }
}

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

function initThemeToggle() {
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
          // Storage blocked; still apply theme for current session.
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
}

function initCommunityShowcase() {
  const row = document.getElementById("community-projects-row");
  const list = document.getElementById("community-projects");
  if (!row || !list || COMMUNITY_PROJECTS.length === 0) return;

  list.replaceChildren();
  for (const project of COMMUNITY_PROJECTS) {
    if (!project || typeof project.name !== "string" || typeof project.url !== "string") continue;
    let parsedUrl;
    try {
      parsedUrl = new URL(project.url);
    } catch {
      continue;
    }
    if (parsedUrl.protocol !== "https:") continue;

    const li = document.createElement("li");
    const link = document.createElement("a");
    link.href = parsedUrl.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = project.name;
    li.append(link);

    if (typeof project.game === "string" && project.game.trim()) {
      const tag = document.createElement("span");
      tag.className = "built-tag";
      tag.textContent = `(${project.game.trim()})`;
      li.append(tag);
    }
    if (typeof project.blurb === "string" && project.blurb.trim()) {
      const desc = document.createElement("span");
      const by = typeof project.author === "string" && project.author.trim() ? ` · by ${project.author.trim()}` : "";
      desc.textContent = `${project.blurb.trim()}${by}`;
      li.append(desc);
    }
    list.append(li);
  }
  if (list.childElementCount > 0) row.hidden = false;
}

function initWalkthroughVideos() {
  for (const shell of document.querySelectorAll(".tcv-video-shell")) {
    if (shell.dataset.videoWired === "1") continue;
    shell.dataset.videoWired = "1";
    const video = shell.querySelector("video");
    const playBtn = shell.querySelector(".tcv-video-play");
    if (!(video instanceof HTMLVideoElement)) continue;

    const sync = () => {
      shell.classList.toggle("is-playing", !video.paused && !video.ended);
    };
    const toggle = () => {
      if (video.paused || video.ended) void video.play().catch(() => {});
      else video.pause();
    };

    playBtn?.addEventListener("click", (event) => {
      event.stopPropagation();
      toggle();
    });
    video.addEventListener("click", (event) => {
      // Avoid fighting the native bottom control bar (~54px tall).
      const rect = video.getBoundingClientRect();
      if (event.clientY >= rect.bottom - 54) return;
      event.preventDefault();
      toggle();
    });
    video.addEventListener("play", sync);
    video.addEventListener("pause", sync);
    video.addEventListener("ended", sync);
    sync();
  }
}

// Centralized Community Packs directory (pinned to immutable Hugging Face commit SHAs).
const TABLETOPCV_EXTENSION_ID = "";
const EXT_ID_RE = /^[a-p]{32}$/;
const HF_PACKS_BASE = "https://huggingface.co/ryangdev/tabletopcv-demo-v024/resolve/de6086b95bb3ae8a9694f13c9f06a671f8488b65";

const PACK_DIRECTORY = {
  toy: {
    id: "toy-game",
    name: "Toy Card Game",
    cards: 20,
    index: "Vector index",
    art: "Names only",
    url: "https://tabletop.cv/packs/toy/tabletopcv-pack.json",
  },
  mtg: {
    id: "mtg",
    name: "Magic: The Gathering",
    cards: 54091,
    index: "Vector index",
    art: "Scryfall",
    url: `${HF_PACKS_BASE}/mtg-pack.json`,
  },
  pokemon: {
    id: "pokemon",
    name: "Pokémon TCG",
    cards: 19800,
    index: "Vector index",
    art: "TCGdex",
    url: `${HF_PACKS_BASE}/pokemon-pack.json`,
  },
  yugioh: {
    id: "yugioh",
    name: "Yu-Gi-Oh!",
    cards: 14639,
    index: "Vector index",
    art: "Names only",
    url: `${HF_PACKS_BASE}/yugioh-pack.json`,
  },
  onepiece: {
    id: "onepiece",
    name: "One Piece",
    cards: 5316,
    index: "Vector index + spatial",
    art: "Names only",
    url: `${HF_PACKS_BASE}/onepiece-pack.json`,
  },
  lorcana: {
    id: "lorcana",
    name: "Disney Lorcana",
    cards: 3515,
    index: "Vector index",
    art: "Lorcast",
    url: `${HF_PACKS_BASE}/lorcana-pack.json`,
  },
  riftbound: {
    id: "riftbound",
    name: "Riftbound",
    cards: 1534,
    index: "Vector index + spatial",
    art: "RiftSight",
    url: `${HF_PACKS_BASE}/riftbound-pack.json`,
  },
};

function resolveExtensionId() {
  if (EXT_ID_RE.test(TABLETOPCV_EXTENSION_ID)) return TABLETOPCV_EXTENSION_ID;
  // Local unpacked QA override only: in-memory, never persisted, localhost/127.0.0.1 only.
  try {
    const host = window.location.hostname;
    if (host !== "localhost" && host !== "127.0.0.1") return "";
    const params = new URLSearchParams(window.location.search);
    const paramId = params.get("extId")?.trim() ?? "";
    return EXT_ID_RE.test(paramId) ? paramId : "";
  } catch {
    return "";
  }
}

function sendInstallPackMessage(extId, url) {
  return new Promise((resolve) => {
    const runtime = globalThis.chrome?.runtime;
    if (!extId || !runtime || typeof runtime.sendMessage !== "function") {
      resolve({ ok: false, reason: "missing" });
      return;
    }
    try {
      runtime.sendMessage(extId, { type: "install-pack", url }, (response) => {
        const lastError = runtime.lastError;
        if (lastError) {
          resolve({ ok: false, reason: lastError.message || "unavailable" });
          return;
        }
        if (response?.ok === true) {
          resolve({ ok: true, response });
          return;
        }
        resolve({ ok: false, reason: "rejected" });
      });
    } catch {
      resolve({ ok: false, reason: "exception" });
    }
  });
}

function initPackDirectory() {
  const buttons = document.querySelectorAll(".pack-install-btn[data-pack-key]");
  if (buttons.length === 0) return;

  for (const btn of buttons) {
    const key = btn.getAttribute("data-pack-key");
    if (!key || !Object.hasOwn(PACK_DIRECTORY, key)) continue;
    const entry = PACK_DIRECTORY[key];

    btn.addEventListener("click", async () => {
      const card = btn.closest(".pack-card");
      const status = card?.querySelector(".pack-status");
      const extId = resolveExtensionId();

      if (extId) {
        const res = await sendInstallPackMessage(extId, entry.url);
        if (res.ok) {
          if (status instanceof HTMLElement) {
            status.textContent = `Sent ${entry.name} to TabletopCV. Confirm the origin prompt in the extension.`;
            status.dataset.tone = "ready";
            status.hidden = false;
          }
          return;
        }
      }

      let copied = false;
      try {
        await navigator.clipboard.writeText(entry.url);
        copied = true;
      } catch {
        copied = false;
      }

      if (status instanceof HTMLElement) {
        status.textContent = copied
          ? `Copied ${entry.name} pack URL. Paste it into any TabletopCV-compatible tool or local server.`
          : `Pack URL: ${entry.url}`;
        status.dataset.tone = copied ? "info" : "warn";
        status.hidden = false;
      }
    });
  }
}

initThemeToggle();
initCommunityShowcase();
initPackDirectory();
void initHeroStage();
initPathTabs();
initCopyButtons();
initWalkthroughVideos();
