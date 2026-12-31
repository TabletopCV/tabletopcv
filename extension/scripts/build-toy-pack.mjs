// SPDX-License-Identifier: Apache-2.0
// Build the gitignored bundled weights metadata (`dist/weights/models.json`) and offline Toy Game
// pack (`dist/toy/`) for the Chrome Mode A extension.
//
// Two modes:
//   - real weights (`--weights-dir DIR`, default in `--store` builds): copies and verifies the
//     three pinned v0.25.0 universal ONNX models, inspects their exact tensor names & shapes,
//     and runs Python `tests/toy_game.py` + `cardvision` to produce a genuine v0.25.0 Toy Game
//     pack (`tabletopcv-pack.json`, `catalog.json`, `bank.bin`, optional `spatial.bin`).
//   - stand-in mode (`--standin`, offline CI/dev): generates tiny deterministic valid synthetic
//     Toy Game Pack v1 (`catalog.json`, `bank.bin`, `tabletopcv-pack.json`) plus placeholder
//     metadata so CI can build, lint, test, and load the extension without a 33 MB download.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { verifyPinnedWeightsDir, WEIGHT_PINS } from "./fetch-weights.mjs";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = resolve(extRoot, "..");

function sha256Buf(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function findPython() {
  const candidates = [
    process.env.PYTHON,
    join(repoRoot, ".venv", "bin", "python"),
    resolve(repoRoot, "../..", ".venv", "bin", "python"),
    "python3",
  ].filter(Boolean);
  for (const bin of candidates) {
    if (bin === "python3" || existsSync(bin)) {
      try {
        execFileSync(bin, ["-c", "import cardvision"], { cwd: repoRoot, stdio: "ignore" });
        return bin;
      } catch {
        // try next candidate
      }
    }
  }
  return null;
}

/** Encode a single IEEE 754 float16 value (little-endian 2 bytes) for deterministic stand-in vectors. */
function float32ToFp16Bits(val) {
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >> 16) & 0x8000;
  const exp = ((x >> 23) & 0xff) - 127 + 15;
  const frac = (x >> 13) & 0x03ff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | frac;
}

/** Deterministic Toy Game catalog matching tests/toy_game.py (20 synthetic cards, 0 publisher IP). */
export const TOY_CARDS = [
  ["TOY-001", "Amber Circle", "unit", null],
  ["TOY-002", "Azure Square", "unit", null],
  ["TOY-003", "Coral Triangle", "unit", null],
  ["TOY-004", "Jade Diamond", "unit", null],
  ["TOY-005", "Plum Stripes", "unit", null],
  ["TOY-006", "Slate Ring", "unit", null],
  ["TOY-007", "Azure Circle", "unit", null],
  ["TOY-008", "Coral Square", "unit", null],
  ["TOY-009", "Jade Triangle", "unit", null],
  ["TOY-010", "Plum Diamond", "unit", null],
  ["TOY-011", "Slate Stripes", "unit", null],
  ["TOY-012", "Amber Ring", "unit", null],
  ["TOY-013", "Coral Circle", "spell", null],
  ["TOY-014", "Jade Square", "spell", null],
  ["TOY-015", "Plum Triangle", "spell", null],
  ["TOY-016", "Slate Diamond", "spell", null],
  ["TOY-017", "Amber Stripes", "site", null],
  ["TOY-018", "Azure Ring", "site", null],
  ["TOY-003A", "Coral Triangle", "unit", "TOY-003"],
  ["TOY-P01", "Plum Diamond", "unit", "TOY-010"],
];

function buildStandinBankBin(cardIds, dim, modelName) {
  const headerObj = {
    kind: "embedding-bank",
    version: 1,
    model: modelName,
    dim,
    preprocessing: "dinov2_224",
    dtype: "fp16",
    entryCount: cardIds.length,
    cardIds,
  };
  const headerBytes = Buffer.from(JSON.stringify(headerObj), "utf-8");
  const magic = Buffer.from([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32LE(headerBytes.byteLength, 0);
  const payload = Buffer.alloc(cardIds.length * dim * 2);
  for (let i = 0; i < cardIds.length; i += 1) {
    // Deterministic unit-ish orthogonal basis row per toy card.
    const axis = i % dim;
    const fp16 = float32ToFp16Bits(1.0);
    payload.writeUInt16LE(fp16, (i * dim + axis) * 2);
  }
  return Buffer.concat([magic, lenBuf, headerBytes, payload]);
}

/** Write offline stand-in Toy Game pack + stand-in models.json into `distDir`. */
export function buildStandinAssets(distDir) {
  const weightsOut = join(distDir, "weights");
  const toyOut = join(distDir, "toy");
  mkdirSync(weightsOut, { recursive: true });
  mkdirSync(toyOut, { recursive: true });

  const recognizerId = "universal-dinov2-s-spatial";
  const dim = 256;
  const catalogDoc = {
    game: "toy-game",
    locale: "en",
    cards: TOY_CARDS.map(([id, name, kind, printingOf]) => ({
      id,
      name,
      kind,
      printingOf,
      art: null,
    })),
  };
  const catalogBuf = Buffer.from(`${JSON.stringify(catalogDoc, null, 2)}\n`, "utf-8");
  const bankBuf = buildStandinBankBin(
    TOY_CARDS.map(([id]) => id),
    dim,
    recognizerId,
  );

  writeFileSync(join(toyOut, "catalog.json"), catalogBuf);
  writeFileSync(join(toyOut, "bank.bin"), bankBuf);

  const packManifest = {
    schemaVersion: 1,
    packId: "toy-game",
    displayName: "Toy Card Game (Built-in Demo)",
    shortName: "Toy Game",
    version: "0.1.0+standin",
    cardFormat: "standard",
    languages: ["en"],
    catalog: {
      path: "catalog.json",
      sha256: sha256Buf(catalogBuf),
      bytes: catalogBuf.byteLength,
      cardCount: TOY_CARDS.length,
    },
    banks: [
      {
        modelProfile: "universal-v0.24",
        recognizerId,
        dim,
        path: "bank.bin",
        sha256: sha256Buf(bankBuf),
        bytes: bankBuf.byteLength,
        acceptTau: 0.56,
        acceptDelta: 0.05,
        rotationRetry: true,
      },
    ],
    art: { mode: "namesOnly" },
    streamMatchers: {
      twitchCategories: [],
      youtubeTitlePatterns: [],
    },
    homepage: "https://tabletop.cv",
    license: "Apache-2.0",
  };
  writeFileSync(join(toyOut, "tabletopcv-pack.json"), `${JSON.stringify(packManifest, null, 2)}\n`);

  const modelsMeta = {
    schemaVersion: 1,
    standin: true,
    modelProfile: "universal-v0.24",
    ortWeb: "1.29.0",
    recognizer: {
      path: "weights/universal_dinov2_s_spatial.onnx",
      version: recognizerId,
      weights: "int8w",
      sha256: WEIGHT_PINS[0].sha256,
      bytes: WEIGHT_PINS[0].bytes,
      dim,
      inputName: "image",
      outputName: "embedding",
      preprocessing: "dinov2_224",
    },
    detectors: {
      webgpu: {
        tier: "quad-s",
        path: "weights/yolox_s_quad_v33_960x544-int8w.onnx",
        version: "yolox-s-quad-v33",
        weights: "int8w",
        sha256: WEIGHT_PINS[1].sha256,
        bytes: WEIGHT_PINS[1].bytes,
        inputWidth: 960,
        inputHeight: 544,
        inputName: "images",
        outputName: "output",
        classes: ["face", "back", "hand"],
        quadOutput: true,
      },
      wasm: {
        tier: "quad-nano",
        path: "weights/yolox_nano_quad_v3_640x384-fp16w.onnx",
        version: "yolox-nano-quad-v3",
        weights: "fp16w",
        sha256: WEIGHT_PINS[2].sha256,
        bytes: WEIGHT_PINS[2].bytes,
        inputWidth: 640,
        inputHeight: 384,
        inputName: "images",
        outputName: "output",
        classes: ["face", "back", "hand"],
        quadOutput: true,
      },
    },
  };
  writeFileSync(join(weightsOut, "models.json"), `${JSON.stringify(modelsMeta, null, 2)}\n`);
  return { standin: true, toyCards: TOY_CARDS.length };
}

/** Copy verified pinned v0.25.0 weights, inspect ONNX metadata, and build a genuine Toy Game pack. */
export function buildRealWeightsAndToyPack(distDir, weightsDir) {
  const errors = verifyPinnedWeightsDir(weightsDir);
  if (errors.length > 0) {
    throw new Error(`Pinned v0.25.0 weights check failed:\n  - ${errors.join("\n  - ")}\nRun 'npm run fetch-weights' first.`);
  }
  const python = findPython();
  if (!python) {
    throw new Error("Python environment with `cardvision` installed is required to inspect ONNX tensors and build the real Toy Game pack.");
  }

  const weightsOut = join(distDir, "weights");
  const toyOut = join(distDir, "toy");
  mkdirSync(weightsOut, { recursive: true });
  mkdirSync(toyOut, { recursive: true });

  for (const pin of WEIGHT_PINS) {
    copyFileSync(join(weightsDir, pin.name), join(weightsOut, pin.name));
  }

  // Inspect exact tensor contracts & build the genuine v0.25.0 Toy Game pack in a temp dir outside git.
  const work = mkdtempSync(join(tmpdir(), "tabletopcv-ext-toy-"));
  try {
    const pyScript = `
import json, pathlib, sys
from cardvision.bank.release import inspect_model
from cardvision.pack.build import build_pack
import subprocess

work = pathlib.Path(sys.argv[1])
weights_dir = pathlib.Path(sys.argv[2])
toy_out = pathlib.Path(sys.argv[3])
repo_root = pathlib.Path(sys.argv[4])

rec_path = weights_dir / "universal_dinov2_s_spatial.onnx"
det_s_path = weights_dir / "yolox_s_quad_v33_960x544-int8w.onnx"
det_n_path = weights_dir / "yolox_nano_quad_v3_640x384-fp16w.onnx"

rec_info = inspect_model(rec_path.read_bytes())
det_s_info = inspect_model(det_s_path.read_bytes())
det_n_info = inspect_model(det_n_path.read_bytes())

def det_classes(info):
    cols = info.output_shape[-1]
    if cols is not None and cols >= 15:
        n_cls = cols - 13
        base = ["face", "back", "hand"]
        return base[:n_cls], True
    return ["face", "back"], False

s_classes, s_quad = det_classes(det_s_info)
n_classes, n_quad = det_classes(det_n_info)

# Generate synthetic Toy Game images & catalog in temp work dir (never in repo).
sys.path.insert(0, str(repo_root / "tests"))
import toy_game
catalog_path, art_dir = toy_game.write_toy_game(work / "toy-src", style="tcg")

bank_json = work / "bank.json"
subprocess.run([sys.executable, "-m", "cardvision", "build-bank",
    "--catalog", str(catalog_path), "--art", str(art_dir),
    "--recognizer", str(rec_path), "--contract", "dinov2_224",
    "--out", str(bank_json)], check=True)

raw_rel = work / "raw-release"
raw_rel.mkdir(parents=True, exist_ok=True)
import shutil
shutil.copyfile(det_s_path, raw_rel / det_s_path.name)
shutil.copyfile(rec_path, raw_rel / rec_path.name)
shutil.copyfile(catalog_path, raw_rel / "catalog.json")
shutil.copyfile(bank_json, raw_rel / "bank.json")
shutil.copyfile(work / "bank.identity-groups.json", raw_rel / "bank.identity-groups.json")
accept_json = raw_rel / "accept.json"
accept_json.write_text(json.dumps({"tau": 0.56, "delta": 0.05, "rotationRetry": True}), encoding="utf-8")
settings_json = work / "settings.json"
settings_json.write_text(json.dumps({"detector": {"weights": "int8w"}, "recognizer": {"weights": "int8w"}}), encoding="utf-8")

subprocess.run([sys.executable, "-m", "cardvision", "build-release",
    "--detector", str(raw_rel / det_s_path.name),
    "--recognizer", str(raw_rel / rec_path.name),
    "--bank", str(raw_rel / "bank.json"),
    "--catalog", str(raw_rel / "catalog.json"),
    "--accept", str(accept_json),
    "--settings", str(settings_json),
    "--out", str(raw_rel / "release.json")], check=True)

conv_rel = work / "release"
subprocess.run([sys.executable, "-m", "cardvision", "convert-release",
    str(raw_rel / "release.json"), "--out", str(conv_rel)], check=True)

spatial_bin = conv_rel / "spatial.bin"
spatial_json = conv_rel / "spatial.json"
subprocess.run([sys.executable, "-m", "cardvision", "build-spatial",
    "--recognizer", str(conv_rel / rec_path.name),
    "--catalog", str(conv_rel / "catalog.json"),
    "--art", str(art_dir),
    "--bank", str(conv_rel / "bank.bin"),
    "--preset", "dinov2",
    "--out", str(spatial_bin),
    "--write-settings", str(spatial_json)], check=True)

built = build_pack(
    conv_rel,
    toy_out,
    pack_id="toy-game",
    display_name="Toy Card Game (Built-in Demo)",
    short_name="Toy Game",
    homepage="https://tabletop.cv",
    license_id="Apache-2.0",
    overwrite=True,
)
rel_doc = json.loads((conv_rel / "release.json").read_text(encoding="utf-8"))

meta = {
    "schemaVersion": 1,
    "standin": False,
    "modelProfile": "universal-v0.24",
    "ortWeb": rel_doc["runtime"]["ortWeb"],
    "recognizer": {
        "path": f"weights/{rec_path.name}",
        "version": rel_doc["recognizer"]["version"],
        "weights": "int8w",
        "sha256": rel_doc["recognizer"]["sha256"],
        "bytes": rel_doc["recognizer"]["bytes"],
        "dim": int(rec_info.output_shape[-1]),
        "inputName": rec_info.input_name,
        "outputName": rec_info.output_name,
        "preprocessing": "dinov2_224",
    },
    "detectors": {
        "webgpu": {
            "tier": "quad-s",
            "path": f"weights/{det_s_path.name}",
            "version": rel_doc["detector"]["version"],
            "weights": "int8w",
            "sha256": rel_doc["detector"]["sha256"],
            "bytes": rel_doc["detector"]["bytes"],
            "inputWidth": int(det_s_info.input_shape[3]),
            "inputHeight": int(det_s_info.input_shape[2]),
            "inputName": det_s_info.input_name,
            "outputName": det_s_info.output_name,
            "classes": s_classes,
            "quadOutput": s_quad,
        },
        "wasm": {
            "tier": "quad-nano",
            "path": f"weights/{det_n_path.name}",
            "version": "yolox-nano-quad-v3",
            "weights": "fp16w",
            "sha256": next(p for p in json.loads(sys.argv[5]) if p["role"] == "detector-nano")["sha256"],
            "bytes": det_n_path.stat().st_size,
            "inputWidth": int(det_n_info.input_shape[3]),
            "inputHeight": int(det_n_info.input_shape[2]),
            "inputName": det_n_info.input_name,
            "outputName": det_n_info.output_name,
            "classes": n_classes,
            "quadOutput": n_quad,
        },
    },
}
print(json.dumps(meta))
`;
    const stdout = execFileSync(
      python,
      ["-c", pyScript, work, weightsDir, toyOut, repoRoot, JSON.stringify(WEIGHT_PINS)],
      { cwd: repoRoot, encoding: "utf-8", stdio: ["ignore", "pipe", "inherit"] },
    );
    const meta = JSON.parse(stdout.trim().split("\n").at(-1));
    writeFileSync(join(weightsOut, "models.json"), `${JSON.stringify(meta, null, 2)}\n`);
    return { standin: false, toyCards: TOY_CARDS.length, spatial: existsSync(join(toyOut, "spatial.bin")) };
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}
