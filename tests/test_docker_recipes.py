# SPDX-License-Identifier: Apache-2.0
"""Validation tests for Docker artifacts and zero-dependency API integration recipes."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from PIL import Image

from cardvision.core.catalog import parse_catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.infer.pipeline import FrameResult
from cardvision.recognize.recognizer import Candidate, Recognition
from cardvision.serve import GameSlot, ServeRegistry, create_server

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = ROOT / "examples" / "api-integrations"
RECOGNIZE_SCRIPT = RECIPES_DIR / "recognize-frame.py"
TIMELINE_SCRIPT = RECIPES_DIR / "timeline-to-chapters.mjs"
SPDX_HASH = "# SPDX-License-Identifier: Apache-2.0"
SPDX_SLASH = "// SPDX-License-Identifier: Apache-2.0"
SPDX_MD = "<!-- SPDX-License-Identifier: Apache-2.0 -->"


def _png_bytes(width: int = 32, height: int = 32) -> bytes:
    buf = io.BytesIO()
    rgb = np.full((height, width, 3), 120, dtype=np.uint8)
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


class _StubExternalIdPipeline:
    """Minimal pipeline stub returning one accepted card with externalIds."""

    def __init__(self) -> None:
        self.last_allowlist: list[str] | None = None
        self.last_mode: str | None = None
        self.last_top_k: int | None = None

        class _Rule:
            def to_json(self) -> dict[str, Any]:
                return {"tau": 0.56, "delta": 0.05, "rotationRetry": True}

        class _Rec:
            rule = _Rule()

        self.recognizer = _Rec()

    def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        h, w = rgb.shape[:2]
        self.last_allowlist = kwargs.get("allowlist")
        self.last_mode = kwargs.get("allowlist_mode")
        self.last_top_k = kwargs.get("top_k")
        rec = Recognition(
            name="Sol Ring",
            card_id="C-001",
            top_id="C-001",
            top_name="Sol Ring",
            similarity=0.92,
            margin=0.28,
            look=1,
            retried=True,
            tau_passed=True,
            accepted=True,
            top_k=(
                Candidate(card_id="C-001", name="Sol Ring", similarity=0.92, margin=0.28),
            ),
        )
        card = DetectedCard(
            index=0,
            box=(4.0, 6.0, 20.0, 24.0),
            score=0.97,
            cls=DETECTOR_FACE_CLASS,
            recognition=rec,
            quad=((4.0, 6.0), (24.0, 6.0), (24.0, 30.0), (4.0, 30.0)),
        )
        return FrameResult(
            name="request",
            source="http",
            t=0.0,
            frame_width=w,
            frame_height=h,
            analysis_width=w,
            analysis_height=h,
            cards=(card,),
            ms=3.1,
        )


def _start_recognize_stub() -> tuple[ThreadingHTTPServer, str, _StubExternalIdPipeline]:
    catalog = parse_catalog(
        {
            "game": "mtg",
            "locale": "en",
            "cards": [
                {
                    "id": "C-001",
                    "name": "Sol Ring",
                    "art": None,
                    "externalIds": {
                        "scryfallId": "11111111-2222-3333-4444-555555555555",
                        "tcgdexPath": "swsh/swsh3/136",
                        "tcgdexId": "swsh3-136",
                        "lorcastId": "crd_abc123",
                        "customKey": "val1",
                    },
                },
            ],
        }
    )
    pipe = _StubExternalIdPipeline()
    slot = GameSlot(
        game="mtg",
        display_name="MTG",
        source_kind="pack",
        catalog=catalog,
        pipeline=pipe,  # type: ignore[arg-type]
        lock=threading.Lock(),
        detector_name="stub-det.onnx",
        recognizer_name="stub-rec.onnx",
        has_spatial=False,
        metadata={"packId": "mtg", "version": "1.0.0"},
    )
    registry = ServeRegistry([slot])
    server, _app = create_server(registry, host="127.0.0.1", port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}", pipe


def _start_timeline_stub() -> tuple[ThreadingHTTPServer, str, list[dict[str, Any]]]:
    captured: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            query = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
            captured.append(
                {
                    "path": parsed.path,
                    "query": query,
                    "contentType": ctype,
                    "body": raw,
                }
            )
            if query.get("game") == "missing":
                err = json.dumps({"error": {"code": "UNKNOWN_GAME", "message": "unknown game"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            payload = {
                "game": query.get("game", "mtg"),
                "durationSec": 42.5,
                "appearances": [
                    {
                        "cardId": "C-001",
                        "name": "Sol Ring",
                        "tFirstSec": 2.0,
                        "tLastSec": 8.0,
                        "sightings": 4,
                        "bestScore": 0.91,
                        "box": [0.1, 0.2, 0.2, 0.3],
                        "boxes": [],
                        "active": False,
                        "externalIds": {
                            "scryfallId": "11111111-2222-3333-4444-555555555555",
                            "tcgdexPath": "swsh/swsh3/136",
                            "lorcastId": "crd_abc123",
                        },
                    },
                    {
                        "cardId": "C-001",
                        "name": "Sol Ring",
                        "tFirstSec": 18.0,
                        "tLastSec": 22.0,
                        "sightings": 3,
                        "bestScore": 0.88,
                        "box": [0.1, 0.2, 0.2, 0.3],
                        "boxes": [],
                        "active": False,
                        "externalIds": {
                            "scryfallId": "11111111-2222-3333-4444-555555555555",
                        },
                    },
                    {
                        "cardId": "C-002",
                        "name": "=CMD|' /C calc'!A0",
                        "tFirstSec": 65.0,
                        "tLastSec": 69.0,
                        "sightings": 2,
                        "bestScore": 0.84,
                        "box": [0.4, 0.2, 0.2, 0.3],
                        "boxes": [],
                        "active": False,
                    },
                    {"cardId": "C-003", "name": "+SUM(1,1)", "tFirstSec": 70.0, "tLastSec": 71.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                    {"cardId": "C-004", "name": "-1+2", "tFirstSec": 72.0, "tLastSec": 73.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                    {"cardId": "C-005", "name": "@mention", "tFirstSec": 74.0, "tLastSec": 75.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                    {"cardId": "C-006", "name": "\tTab", "tFirstSec": 76.0, "tLastSec": 77.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                    {"cardId": "C-007", "name": "\rCR", "tFirstSec": 78.0, "tLastSec": 79.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                    {"cardId": "C-008", "name": "  =1+1", "tFirstSec": 80.0, "tLastSec": 81.0, "sightings": 1, "bestScore": 0.8, "box": [0.1, 0.1, 0.1, 0.1], "boxes": [], "active": False},
                ],
                "chapters": "0:02 Sol Ring\n0:18 Sol Ring\n1:05 =CMD|' /C calc'!A0",
            }
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}", captured


def test_dockerfile_security_and_defaults():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    lines = dockerfile.splitlines()
    assert lines[0] == SPDX_HASH
    assert "FROM python:3.12-slim" in dockerfile
    assert 'pip install --no-cache-dir ".[video]"' in dockerfile
    assert "USER tabletopcv" in dockerfile
    assert "EXPOSE 8787" in dockerfile
    assert "HEALTHCHECK" in dockerfile and "http://127.0.0.1:8787/v1/health" in dockerfile
    assert 'ENTRYPOINT ["tabletopcv"]' in dockerfile
    assert 'CMD ["serve", "--host", "0.0.0.0", "--port", "8787", "--weights", "/data/weights", "--pack", "/data/pack"]' in dockerfile


def test_dockerignore_excludes_heavy_and_private_paths():
    ignore_path = ROOT / ".dockerignore"
    text = ignore_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    assert lines[0] == SPDX_HASH
    for expected in (
        ".git",
        ".venv*",
        "browser/",
        "site/",
        "extension/",
        "tests/",
        "experiments/",
        "*.onnx",
        "*.mp4",
        "*.png",
        "*.webp",
        "**/__pycache__/",
    ):
        assert expected in lines, f"missing {expected!r} in .dockerignore"


def test_docker_compose_loopback_and_profiles():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == SPDX_HASH
    assert "serve:" in text
    assert "bridge:" in text
    assert "- bridge" in text
    assert "- --enforce-loopback-host" in text
    assert ":/data/weights:ro" in text
    assert ":/data/pack:ro" in text
    assert '"127.0.0.1:8787:8787"' in text
    assert '"127.0.0.1:8788:8788"' in text
    assert "/tmp:size=512m,noexec,nosuid,nodev" in text
    assert "/tmp:size=64m,noexec,nosuid,nodev" in text
    assert "read_only: true" in text
    assert "no-new-privileges:true" in text
    assert "cap_drop:" in text and "- ALL" in text


def test_recipe_files_carry_spdx_headers():
    assert RECOGNIZE_SCRIPT.read_text(encoding="utf-8").splitlines()[0] == SPDX_HASH
    assert TIMELINE_SCRIPT.read_text(encoding="utf-8").splitlines()[0] == SPDX_SLASH
    assert (RECIPES_DIR / "README.md").read_text(encoding="utf-8").splitlines()[0] == SPDX_MD


def test_recognize_frame_script_raw_deck_json_and_errors(tmp_path: Path):
    img = tmp_path / "sample.png"
    img.write_bytes(_png_bytes())
    deck = tmp_path / "deck.txt"
    deck.write_text("# sample deck\n\n4 Sol Ring\nJace, the Mind Sculptor\nC-002\n", encoding="utf-8")

    server, base_url, pipe = _start_recognize_stub()
    try:
        raw_run = subprocess.run(
            [sys.executable, str(RECOGNIZE_SCRIPT), str(img), "--url", base_url, "--top-k", "2"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert raw_run.returncode == 0, raw_run.stderr
        assert "Sol Ring (C-001)" in raw_run.stdout
        assert "angle=90.0deg" in raw_run.stdout
        assert "quad: [(4.0, 6.0), (24.0, 6.0), (24.0, 30.0), (4.0, 30.0)]" in raw_run.stdout
        assert "https://api.scryfall.com/cards/11111111-2222-3333-4444-555555555555" in raw_run.stdout
        assert "https://assets.tcgdex.net/en/swsh/swsh3/136/high.webp" in raw_run.stdout
        assert "https://api.tcgdex.net/v2/en/cards/swsh3-136" in raw_run.stdout
        assert "https://api.lorcast.com/v0/cards/crd_abc123" in raw_run.stdout
        assert pipe.last_top_k == 2
        assert pipe.last_allowlist is None

        deck_run = subprocess.run(
            [
                sys.executable,
                str(RECOGNIZE_SCRIPT),
                str(img),
                "--url",
                base_url,
                "--deck",
                str(deck),
                "--allowlist-mode",
                "filter",
                "--json",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert deck_run.returncode == 0, deck_run.stderr
        doc = json.loads(deck_run.stdout)
        assert doc["game"] == "mtg"
        assert doc["cards"][0]["cardId"] == "C-001"
        assert pipe.last_allowlist == ["Sol Ring", "Jace, the Mind Sculptor", "C-002"]
        assert pipe.last_mode == "filter"

        err_run = subprocess.run(
            [sys.executable, str(RECOGNIZE_SCRIPT), str(img), "--url", base_url, "--game", "unknown"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert err_run.returncode != 0
        assert "UNKNOWN_GAME" in err_run.stderr

        for bad_url in (
            "file:///etc/passwd",
            "http://user:pass@127.0.0.1:8787",
            "http://127.0.0.1:8787?foo=1",
            "http://127.0.0.1:8787#frag",
        ):
            bad_run = subprocess.run(
                [sys.executable, str(RECOGNIZE_SCRIPT), str(img), "--url", bad_url],
                check=False,
                capture_output=True,
                text=True,
            )
            assert bad_run.returncode != 0, bad_url
            assert "invalid --url" in bad_run.stderr
    finally:
        server.shutdown()
        server.server_close()


def test_recognize_frame_rejects_dot_segment_ids_and_strips_control_chars():
    import importlib.util

    spec = importlib.util.spec_from_file_location("recognize_frame_mod", RECOGNIZE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    links = mod.format_external_links(
        "C-999",
        {
            "scryfallId": "..",
            "tcgdexId": ".",
            "tcgdexPath": "swsh/../bad",
            "lorcastId": "crd\n123",
            "note\x1bkey": "ok\x07val\nline2",
        },
    )
    assert not any("scryfall.com" in item for item in links)
    assert not any("tcgdex" in item for item in links)
    assert not any("lorcast.com" in item for item in links)
    assert links == ["notekey=okvalline2"]
    assert mod.format_external_links("C-999", {"scryfallId": ".."}) == ["C-999"]


def test_timeline_to_chapters_script_chapters_csv_and_sanitization(tmp_path: Path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-mp4-bytes")
    deck = tmp_path / "deck.txt"
    deck.write_text("# comment\n3x Sol Ring\nJace, the Mind Sculptor\nC-002\n", encoding="utf-8")
    csv_out = tmp_path / "out.csv"
    json_out = tmp_path / "out.json"

    server, base_url, captured = _start_timeline_stub()
    try:
        raw_run = subprocess.run(
            [
                node,
                str(TIMELINE_SCRIPT),
                str(video),
                "--url",
                base_url,
                "--game",
                "mtg",
                "--every",
                "0.5",
                "--csv",
                str(csv_out),
                "--json",
                str(json_out),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert raw_run.returncode == 0, raw_run.stderr
        assert "00:02 Sol Ring" in raw_run.stdout
        assert "01:05 =CMD|' /C calc'!A0" in raw_run.stdout
        assert captured[0]["path"] == "/v1/timeline"
        assert captured[0]["query"]["boardGraph"] == "true"
        assert captured[0]["query"]["every"] == "0.5"
        assert captured[0]["query"]["game"] == "mtg"
        assert captured[0]["contentType"] == "video/mp4"
        assert captured[0]["body"] == b"fake-mp4-bytes"

        with csv_out.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == [
            "quantity",
            "name",
            "card_id",
            "scryfall_id",
            "tcgdex_path",
            "lorcast_id",
            "first_seen_sec",
            "sightings",
        ]
        assert rows[1] == [
            "1",
            "Sol Ring",
            "C-001",
            "11111111-2222-3333-4444-555555555555",
            "swsh/swsh3/136",
            "crd_abc123",
            "2.000",
            "7",
        ]
        # Formula triggers must be neutralized with a leading apostrophe.
        assert rows[2][1] == "'=CMD|' /C calc'!A0"
        assert rows[2][2] == "C-002"
        assert rows[2][7] == "2"
        assert rows[3][1] == "'+SUM(1,1)"
        assert rows[4][1] == "'-1+2"
        assert rows[5][1] == "'@mention"
        assert rows[6][1] == "'\tTab"
        assert rows[7][1] == "'\rCR"
        assert rows[8][1] == "'  =1+1"

        saved_json = json.loads(json_out.read_text(encoding="utf-8"))
        assert saved_json["durationSec"] == 42.5

        deck_run = subprocess.run(
            [
                node,
                str(TIMELINE_SCRIPT),
                str(video),
                "--url",
                base_url,
                "--deck",
                str(deck),
                "--no-board-graph",
                "--confirm-frames",
                "2",
                "--timeout",
                "30",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert deck_run.returncode == 0, deck_run.stderr
        assert captured[1]["contentType"] == "application/json"
        body_doc = json.loads(captured[1]["body"].decode("utf-8"))
        assert body_doc["boardGraph"] is False
        assert body_doc["confirmFrames"] == 2
        assert body_doc["deckPrior"] == ["Sol Ring", "Jace, the Mind Sculptor", "C-002"]

        err_run = subprocess.run(
            [node, str(TIMELINE_SCRIPT), str(video), "--url", base_url, "--game", "missing"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert err_run.returncode != 0
        assert "UNKNOWN_GAME" in err_run.stderr

        for bad_url in (
            "file:///etc/passwd",
            "http://user:pass@127.0.0.1:8787",
            "http://127.0.0.1:8787?foo=1",
            "http://127.0.0.1:8787#frag",
        ):
            bad_url_run = subprocess.run(
                [node, str(TIMELINE_SCRIPT), str(video), "--url", bad_url],
                check=False,
                capture_output=True,
                text=True,
            )
            assert bad_url_run.returncode != 0, bad_url
            assert "invalid --url" in bad_url_run.stderr

        blank_every_run = subprocess.run(
            [node, str(TIMELINE_SCRIPT), str(video), "--url", base_url, "--every", "   "],
            check=False,
            capture_output=True,
            text=True,
        )
        assert blank_every_run.returncode != 0
        assert "--every" in blank_every_run.stderr
    finally:
        server.shutdown()
        server.server_close()
