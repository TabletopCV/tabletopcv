// SPDX-License-Identifier: Apache-2.0
// Tests for Chrome Mode A store-release metadata, permission surface parity, changelog body,
// and direct Node 24 store tool runner.

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { buildReleaseVendorMeta, readOrtVersion, readToolkitVersion } from "../scripts/write-release-meta.mjs";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = resolve(extRoot, "..");

function sortedUnique(items: unknown): string[] {
  if (!Array.isArray(items)) return [];
  return [...new Set(items.filter((x): x is string => typeof x === "string"))].sort();
}

function extractDatedChangelogBody(changelog: string, version: string): string | null {
  const escaped = version.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const heading = new RegExp(`^##[ \\t]+\\[?v?${escaped}\\]?([ \\t].*\\b\\d{4}-\\d{2}-\\d{2}\\b.*)$`, "gm");
  for (const found of changelog.matchAll(heading)) {
    const rest = changelog.slice(found.index + found[0].length);
    const next = /^## /m.exec(rest);
    const body = (next ? rest.slice(0, next.index) : rest).trim();
    if (body !== "") return body;
  }
  return null;
}

describe("store release metadata", () => {
  it("builds a version-1 vendor manifest matching pyproject.toml and browser/package.json", () => {
    const commit = "0123456789abcdef0123456789abcdef01234567";
    const meta = buildReleaseVendorMeta({ commit, rootDir: repoRoot });
    expect(meta).toEqual({
      schemaVersion: 1,
      toolkit: {
        version: readToolkitVersion(repoRoot),
        commit,
      },
      ort: {
        version: readOrtVersion(repoRoot),
      },
    });
    expect(meta.toolkit.version).toMatch(/^\d+\.\d+\.\d+/);
    expect(meta.ort.version).toMatch(/^\d+\.\d+\.\d+/);
  });

  it("scopes pyproject.toml version lookup strictly to the [project] table and rejects missing fields", () => {
    const dir = mkdtempSync(join(tmpdir(), "tabletopcv-meta-test-"));
    try {
      mkdirSync(join(dir, "browser"), { recursive: true });
      writeFileSync(
        join(dir, "pyproject.toml"),
        `[tool.example]\nversion = "9.9.9"\n\n[project]\nname = "tabletopcv"\nversion = "1.2.3" # inline comment\n`,
      );
      writeFileSync(join(dir, "browser", "package.json"), JSON.stringify({ dependencies: { "onnxruntime-web": "^1.29.0" } }));

      expect(readToolkitVersion(dir)).toBe("1.2.3");
      expect(readOrtVersion(dir)).toBe("1.29.0");

      writeFileSync(join(dir, "pyproject.toml"), `[tool.example]\nversion = "9.9.9"\n\n[project]\nname = "tabletopcv"\n`);
      expect(() => readToolkitVersion(dir)).toThrow(/\[project\] version/);

      writeFileSync(join(dir, "browser", "package.json"), JSON.stringify({ dependencies: {} }));
      expect(() => readOrtVersion(dir)).toThrow(/onnxruntime-web/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("refuses malformed commit SHAs", () => {
    expect(() => buildReleaseVendorMeta({ commit: "not-a-sha", rootDir: repoRoot })).toThrow(/40-character/);
    expect(() => buildReleaseVendorMeta({ commit: "0123456789ABCDEF0123456789ABCDEF01234567", rootDir: repoRoot })).toThrow(
      /40-character/,
    );
  });

  it("keeps extension/store/permissions.json aligned with manifest.template.json", () => {
    const manifest = JSON.parse(readFileSync(resolve(extRoot, "manifest.template.json"), "utf-8"));
    const perms = JSON.parse(readFileSync(resolve(extRoot, "store", "permissions.json"), "utf-8"));
    expect(perms).toEqual({
      chrome: {
        permissions: sortedUnique(manifest.permissions),
        optional_permissions: sortedUnique(manifest.optional_permissions),
        host_permissions: sortedUnique(manifest.host_permissions),
        optional_host_permissions: sortedUnique(manifest.optional_host_permissions),
        content_script_matches: sortedUnique(
          (manifest.content_scripts ?? []).flatMap((c: { matches?: unknown }) => c.matches ?? []),
        ),
        web_accessible_matches: sortedUnique(
          (manifest.web_accessible_resources ?? []).flatMap((w: { matches?: unknown }) => w.matches ?? []),
        ),
        externally_connectable: sortedUnique(manifest.externally_connectable?.matches),
        data_collection: [],
      },
    });
  });

  it("aligns extension/package.json, manifest.template.json, store release file, and non-empty CHANGELOG.md section", () => {
    const pkg = JSON.parse(readFileSync(resolve(extRoot, "package.json"), "utf-8"));
    const manifest = JSON.parse(readFileSync(resolve(extRoot, "manifest.template.json"), "utf-8"));
    const release = JSON.parse(readFileSync(resolve(extRoot, "store", "releases", `${pkg.version}.json`), "utf-8"));
    const changelog = readFileSync(resolve(extRoot, "CHANGELOG.md"), "utf-8");

    expect(manifest.version).toBe(pkg.version);
    expect(release.version).toBe(pkg.version);
    expect(release.chrome?.submit === "auto" || release.chrome?.submit === "upload-only").toBe(true);
    expect(release.chrome?.publish === "default" || release.chrome?.publish === "staged").toBe(true);
    const body = extractDatedChangelogBody(changelog, pkg.version);
    expect(body).not.toBeNull();
    expect(body!.length).toBeGreaterThan(20);
  });

  it("executes checked-in store-upload.ts and release-decide.ts directly via run-store-tool.mjs", () => {
    const runner = resolve(extRoot, "scripts", "run-store-tool.mjs");
    const uploadHelp = execFileSync(process.execPath, [runner, "store-upload", "--help"], { encoding: "utf-8" });
    expect(uploadHelp).toContain("node store-upload.mjs check");
    expect(uploadHelp).toContain("node store-upload.mjs upload");

    const decideHelp = execFileSync(process.execPath, [runner, "release-decide", "--help"], { encoding: "utf-8" });
    expect(decideHelp).toContain("node release-decide.mjs --package-json");

    expect(() =>
      execFileSync(process.execPath, [runner, "unknown-tool"], { encoding: "utf-8", stdio: "pipe" }),
    ).toThrow();
  });
});
