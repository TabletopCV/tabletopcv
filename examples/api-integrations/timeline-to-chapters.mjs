// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Node 20+ ESM client for `POST /v1/timeline`.
//
// Usage:
//   node timeline-to-chapters.mjs <video.mp4> [--url http://127.0.0.1:8787]
//     [--game NAME] [--deck deck.txt] [--every 0.5] [--allowlist-mode boost|filter]
//     [--allowlist-boost FLOAT] [--confirm-frames N] [--no-board-graph]
//     [--csv out.csv] [--json out.json]

import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";

const DEFAULT_URL = "http://127.0.0.1:8787";
const CSV_HEADERS = [
  "quantity",
  "name",
  "card_id",
  "scryfall_id",
  "tcgdex_path",
  "lorcast_id",
  "first_seen_sec",
  "sightings",
];
const VIDEO_CONTENT_TYPES = {
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".mov": "video/quicktime",
  ".mkv": "video/x-matroska",
  ".avi": "video/x-msvideo",
  ".ts": "video/mp2t",
  ".flv": "video/x-flv",
};

function printUsage(stream = process.stderr) {
  stream.write(
    [
      "Usage: node timeline-to-chapters.mjs <video.mp4> [options]",
      "",
      "Options:",
      `  --url URL                Base URL of tabletopcv serve (default: ${DEFAULT_URL})`,
      "  --game NAME              Game slug (required when multiple games are loaded)",
      "  --deck FILE              Optional decklist text file (one cardId/name per line)",
      "  --every SEC              Frame sampling interval in seconds (default: 0.5)",
      "  --allowlist-mode MODE    boost or filter when --deck is set (default: boost)",
      "  --allowlist-boost FLOAT  Soft cosine boost in boost mode (0.0 to 0.5)",
      "  --confirm-frames N       Override BoardGraph/scanner confirmation frames",
      "  --no-board-graph         Disable boardGraph multi-frame consensus pooling",
      "  --csv FILE               Write Decklog/spreadsheet-ready CSV to FILE",
      "  --json FILE              Write full JSON response to FILE",
      "  --help                   Show this help text",
      "",
    ].join("\n"),
  );
}

function validateBaseUrl(rawUrl) {
  const cleaned = rawUrl.trim().replace(/\/+$/, "");
  let parsed;
  try {
    parsed = new URL(cleaned);
  } catch {
    throw new Error(`invalid --url ${JSON.stringify(rawUrl)}: expected http(s)://host[:port]`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`invalid --url ${JSON.stringify(rawUrl)}: protocol must be http: or https:`);
  }
  if (parsed.username || parsed.password) {
    throw new Error(`invalid --url ${JSON.stringify(rawUrl)}: credentials in URL are not allowed`);
  }
  return cleaned;
}

function readDeckPrior(filePath) {
  const text = readFileSync(filePath, "utf8");
  const seen = new Set();
  const items = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }
    const cleaned = trimmed.replace(/^\d+[xX]?\s+/, "").trim();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      items.push(cleaned);
    }
  }
  return items;
}

function formatTimestamp(seconds) {
  const whole = Math.max(0, Math.round(Number(seconds) || 0));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const secs = whole % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatChapters(appearances, fallbackChapters) {
  if (!Array.isArray(appearances) || appearances.length === 0) {
    return typeof fallbackChapters === "string" ? fallbackChapters : "";
  }
  const sorted = [...appearances].sort((a, b) => {
    const dt = (Number(a.tFirstSec) || 0) - (Number(b.tFirstSec) || 0);
    if (dt !== 0) return dt;
    return String(a.cardId ?? "").localeCompare(String(b.cardId ?? ""));
  });
  return sorted
    .map((app) => `${formatTimestamp(app.tFirstSec)} ${app.name || app.cardId}`)
    .join("\n");
}

function csvCell(value) {
  let text = value === null || value === undefined ? "" : String(value);
  // Neutralize spreadsheet formula triggers even when preceded by ASCII whitespace.
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(text)) {
    text = `'${text}`;
  }
  if (/[",\r\n]/.test(text) || /^\s|\s$/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function buildDecklistCsv(appearances) {
  const byCard = new Map();
  for (const app of appearances || []) {
    const cardId = String(app.cardId ?? "");
    if (!cardId) continue;
    const ext = app.externalIds && typeof app.externalIds === "object" ? app.externalIds : {};
    const firstSec = Number(app.tFirstSec) || 0;
    const sightings = Number(app.sightings) || 0;
    const existing = byCard.get(cardId);
    if (existing) {
      existing.firstSeenSec = Math.min(existing.firstSeenSec, firstSec);
      existing.sightings += sightings;
      if (!existing.name && app.name) existing.name = String(app.name);
      if (!existing.scryfallId && ext.scryfallId) existing.scryfallId = String(ext.scryfallId);
      if (!existing.tcgdexPath && ext.tcgdexPath) existing.tcgdexPath = String(ext.tcgdexPath);
      if (!existing.lorcastId && ext.lorcastId) existing.lorcastId = String(ext.lorcastId);
    } else {
      byCard.set(cardId, {
        quantity: 1,
        name: app.name ? String(app.name) : cardId,
        cardId,
        scryfallId: ext.scryfallId ? String(ext.scryfallId) : "",
        tcgdexPath: ext.tcgdexPath ? String(ext.tcgdexPath) : "",
        lorcastId: ext.lorcastId ? String(ext.lorcastId) : "",
        firstSeenSec: firstSec,
        sightings,
      });
    }
  }
  const rows = [...byCard.values()].sort((a, b) => {
    const dt = a.firstSeenSec - b.firstSeenSec;
    if (dt !== 0) return dt;
    return a.cardId.localeCompare(b.cardId);
  });
  const lines = [CSV_HEADERS.join(",")];
  for (const row of rows) {
    lines.push(
      [
        row.quantity,
        row.name,
        row.cardId,
        row.scryfallId,
        row.tcgdexPath,
        row.lorcastId,
        row.firstSeenSec.toFixed(3),
        row.sightings,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

async function main() {
  let parsed;
  try {
    parsed = parseArgs({
      allowPositionals: true,
      options: {
        url: { type: "string", default: DEFAULT_URL },
        game: { type: "string" },
        deck: { type: "string" },
        every: { type: "string", default: "0.5" },
        "allowlist-mode": { type: "string", default: "boost" },
        "allowlist-boost": { type: "string" },
        "confirm-frames": { type: "string" },
        "no-board-graph": { type: "boolean", default: false },
        csv: { type: "string" },
        json: { type: "string" },
        help: { type: "boolean", default: false },
      },
    });
  } catch (err) {
    process.stderr.write(`timeline-to-chapters: ${err.message}\n`);
    printUsage();
    process.exit(1);
  }

  const { values, positionals } = parsed;
  if (values.help) {
    printUsage(process.stdout);
    process.exit(0);
  }
  if (positionals.length !== 1) {
    process.stderr.write("timeline-to-chapters: expected exactly one <video> path\n");
    printUsage();
    process.exit(1);
  }

  const videoPath = positionals[0];
  let baseUrl;
  let videoBytes;
  let deckPrior = null;
  let every;
  let allowlistBoost;
  let confirmFrames;
  const allowlistMode = values["allowlist-mode"];
  const boardGraph = !values["no-board-graph"];

  try {
    baseUrl = validateBaseUrl(values.url);
    every = Number(values.every);
    if (!Number.isFinite(every) || every <= 0) {
      throw new Error(`--every must be a positive number, got ${JSON.stringify(values.every)}`);
    }
    if (allowlistMode !== "boost" && allowlistMode !== "filter") {
      throw new Error(`--allowlist-mode must be 'boost' or 'filter', got ${JSON.stringify(allowlistMode)}`);
    }
    if (values["allowlist-boost"] !== undefined) {
      allowlistBoost = Number(values["allowlist-boost"]);
      if (!Number.isFinite(allowlistBoost) || allowlistBoost < 0 || allowlistBoost > 0.5) {
        throw new Error("--allowlist-boost must be between 0.0 and 0.5");
      }
    }
    if (values["confirm-frames"] !== undefined) {
      confirmFrames = Number(values["confirm-frames"]);
      if (!Number.isInteger(confirmFrames) || confirmFrames < 1) {
        throw new Error(`--confirm-frames must be an integer >= 1, got ${JSON.stringify(values["confirm-frames"])}`);
      }
    }
    videoBytes = readFileSync(videoPath);
    if (values.deck !== undefined) {
      deckPrior = readDeckPrior(values.deck);
    }
  } catch (err) {
    process.stderr.write(`timeline-to-chapters: ${err.message}\n`);
    process.exit(1);
  }

  const ext = path.extname(videoPath).toLowerCase();
  const fileName = path.basename(videoPath);
  let reqUrl;
  let reqHeaders;
  let reqBody;

  if (deckPrior !== null) {
    const payload = {
      videoBase64: videoBytes.toString("base64"),
      filename: fileName,
      every,
      boardGraph,
      deckPrior,
      allowlistMode,
    };
    if (values.game !== undefined) payload.game = values.game;
    if (allowlistBoost !== undefined) payload.allowlistBoost = allowlistBoost;
    if (confirmFrames !== undefined) payload.confirmFrames = confirmFrames;
    reqUrl = `${baseUrl}/v1/timeline`;
    reqHeaders = { "Content-Type": "application/json" };
    reqBody = JSON.stringify(payload);
  } else {
    const params = new URLSearchParams({
      every: String(every),
      boardGraph: boardGraph ? "true" : "false",
      filename: fileName,
    });
    if (values.game !== undefined) params.set("game", values.game);
    if (allowlistBoost !== undefined) params.set("allowlistBoost", String(allowlistBoost));
    if (confirmFrames !== undefined) params.set("confirmFrames", String(confirmFrames));
    reqUrl = `${baseUrl}/v1/timeline?${params.toString()}`;
    reqHeaders = { "Content-Type": VIDEO_CONTENT_TYPES[ext] || "video/mp4" };
    reqBody = videoBytes;
  }

  let response;
  let rawText;
  try {
    response = await fetch(reqUrl, {
      method: "POST",
      headers: reqHeaders,
      body: reqBody,
    });
    rawText = await response.text();
  } catch (err) {
    process.stderr.write(`timeline-to-chapters: cannot reach ${baseUrl}: ${err.message}\n`);
    process.exit(1);
  }

  if (!response.ok) {
    let detail = rawText.trim();
    try {
      const errDoc = JSON.parse(rawText);
      if (errDoc?.error) {
        detail = `${errDoc.error.code || "HTTP_ERROR"}: ${errDoc.error.message || detail}`;
      }
    } catch {
      // Keep plain-text body as error detail.
    }
    process.stderr.write(`timeline-to-chapters: server returned HTTP ${response.status}: ${detail}\n`);
    process.exit(1);
  }

  let data;
  try {
    data = JSON.parse(rawText);
  } catch (err) {
    process.stderr.write(`timeline-to-chapters: invalid JSON response: ${err.message}\n`);
    process.exit(1);
  }

  const appearances = Array.isArray(data.appearances) ? data.appearances : [];
  const chapters = formatChapters(appearances, data.chapters);
  if (chapters) {
    process.stdout.write(`${chapters}\n`);
  } else {
    process.stderr.write("timeline-to-chapters: no cards confirmed\n");
  }

  if (values.csv !== undefined) {
    const csvText = buildDecklistCsv(appearances);
    writeFileSync(values.csv, csvText, "utf8");
    process.stderr.write(`Wrote CSV to ${values.csv}\n`);
  }
  if (values.json !== undefined) {
    writeFileSync(values.json, `${JSON.stringify(data, null, 2)}\n`, "utf8");
    process.stderr.write(`Wrote JSON to ${values.json}\n`);
  }
  process.stderr.write(
    `game=${data.game} duration=${data.durationSec}s appearances=${appearances.length} boardGraph=${boardGraph}\n`,
  );
}

await main();
