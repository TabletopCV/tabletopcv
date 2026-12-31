# SPDX-License-Identifier: Apache-2.0
"""Tests for ``tabletopcv serve`` (loader, OpenAPI 3.1 schema, HTTP endpoints, caps, and timeline)."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import cardvision
from cardvision import cli
from cardvision.core.catalog import parse_catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.infer.pipeline import FrameResult
from cardvision.pack.build import build_pack
from cardvision.recognize.recognizer import Candidate, Recognition
from cardvision.serve import (
    GameSlot,
    ServeApp,
    ServeLoadError,
    ServeRegistry,
    build_openapi_spec,
    create_server,
    format_chapters,
    load_registry,
    parse_game_target,
)
from cardvision.serve.server import _card_angle_deg


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(base_url + path, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        err_headers = {k.lower(): v for k, v in exc.headers.items()}
        exc.close()
        return exc.code, err_headers, err_body


class _StubPipeline:
    """Minimal pipeline stub emitting one accepted card, one rejected face, and one hand."""

    def __init__(self, card_id: str = "C-001", card_name: str = "Amber Kite") -> None:
        self.card_id = card_id
        self.card_name = card_name

        class _Rule:
            def to_json(self) -> dict[str, Any]:
                return {"tau": 0.56, "delta": 0.05, "rotationRetry": True}

        class _Rec:
            rule = _Rule()

        self.recognizer = _Rec()

    def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        h, w = rgb.shape[:2]
        allowlist = kwargs.get("allowlist")
        mode = kwargs.get("allowlist_mode", "filter")
        accepted = not (allowlist is not None and mode == "filter" and self.card_id not in allowlist)
        rec_ok = Recognition(
            name=self.card_name if accepted else None,
            card_id=self.card_id if accepted else None,
            top_id=self.card_id,
            top_name=self.card_name,
            similarity=0.91 if accepted else 0.1,
            margin=0.25 if accepted else 0.0,
            look=1,
            retried=True,
            tau_passed=accepted,
            accepted=accepted,
            top_k=(
                Candidate(card_id=self.card_id, name=self.card_name, similarity=0.91, margin=0.25),
                Candidate(card_id="C-002", name="Coral Ring", similarity=0.66, margin=0.0),
            ),
        )
        rec_rej = Recognition(
            name=None,
            card_id=None,
            top_id="C-002",
            top_name="Coral Ring",
            similarity=0.41,
            margin=0.01,
            look=0,
            retried=True,
            tau_passed=False,
            accepted=False,
        )
        cards = (
            DetectedCard(
                index=0,
                box=(10.0, 20.0, 100.0, 140.0),
                score=0.95,
                cls=DETECTOR_FACE_CLASS,
                recognition=rec_ok,
                quad=((10.0, 20.0), (110.0, 20.0), (110.0, 160.0), (10.0, 160.0)),
            ),
            DetectedCard(
                index=1,
                box=(200.0, 20.0, 90.0, 120.0),
                score=0.82,
                cls=DETECTOR_FACE_CLASS,
                recognition=rec_rej,
            ),
            DetectedCard(
                index=2,
                box=(30.0, 100.0, 60.0, 60.0),
                score=0.77,
                cls=DETECTOR_HAND_CLASS,
                label="hand",
            ),
        )
        return FrameResult(
            name="req",
            source="http",
            t=0.0,
            frame_width=w,
            frame_height=h,
            analysis_width=w,
            analysis_height=h,
            cards=cards,
            ms=4.2,
        )


def _stub_registry(*games: str) -> ServeRegistry:
    cat = parse_catalog(
        {
            "game": "stub",
            "locale": "en",
            "cards": [
                {
                    "id": "C-001",
                    "name": "Amber Kite",
                    "art": None,
                    "externalIds": {"scryfallId": "uuid-amber", "tcgplayerId": "42"},
                },
                {"id": "C-002", "name": "Coral Ring", "art": None},
            ],
        }
    )
    slots = [
        GameSlot(
            game=g,
            display_name=g.title(),
            source_kind="pack",
            catalog=cat,
            pipeline=_StubPipeline(),  # type: ignore[arg-type]
            lock=threading.Lock(),
            detector_name="stub-det.onnx",
            recognizer_name="stub-rec.onnx",
            has_spatial=True,
            metadata={"packId": g, "version": "1.0.0"},
        )
        for g in (games or ("demo",))
    ]
    return ServeRegistry(slots)


def test_parse_game_target_and_cli_validation(capsys) -> None:
    assert parse_game_target("riftbound=/tmp/my-pack") == ("riftbound", Path("/tmp/my-pack"))
    assert parse_game_target("/tmp/my-pack") == (None, Path("/tmp/my-pack"))
    with pytest.raises(ServeLoadError):
        parse_game_target("bad slug=/tmp/pack")
    with pytest.raises(ServeLoadError):
        load_registry(packs=(), releases=())
    with pytest.raises(ServeLoadError, match="--weights"):
        load_registry(packs=["/tmp/nonexistent"], weights_dir=None)

    assert cli.main(["serve", "--port", "70000"]) == 1
    assert "--port" in capsys.readouterr().err


def test_openapi_spec_is_valid_31_and_covers_all_endpoints() -> None:
    spec = build_openapi_spec(cardvision.__version__, ["riftbound", "onepiece"])
    assert spec["openapi"] == "3.1.0"
    assert spec["info"]["version"] == cardvision.__version__
    assert set(spec["paths"]) == {"/v1/health", "/v1/games", "/openapi.json", "/v1/recognize", "/v1/timeline"}
    assert spec["paths"]["/v1/recognize"]["post"]["parameters"][0]["schema"]["enum"] == ["riftbound", "onepiece"]


def test_http_server_endpoints_external_ids_cors_and_body_caps() -> None:
    reg = _stub_registry("alpha", "beta")
    server, _app = create_server(
        reg,
        host="127.0.0.1",
        port=0,
        cors_origin="http://localhost:3000",
        max_image_bytes=8192,
        max_video_bytes=16384,
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        # 1. GET /v1/health
        status, headers, raw = _http_request(base, "/v1/health")
        assert status == 200
        assert headers["access-control-allow-origin"] == "http://localhost:3000"
        assert headers["vary"] == "Origin"
        assert headers["x-content-type-options"] == "nosniff"
        health = json.loads(raw)
        assert health["status"] == "ok"
        assert health["version"] == cardvision.__version__
        assert health["games"] == ["alpha", "beta"]

        # 2. GET /v1/games
        status, _, raw = _http_request(base, "/v1/games")
        assert status == 200
        games_doc = json.loads(raw)
        assert [g["game"] for g in games_doc["games"]] == ["alpha", "beta"]
        assert games_doc["games"][0]["hasExternalIds"] is True
        assert games_doc["games"][0]["cardCount"] == 2

        # 3. GET /openapi.json
        status, _, raw = _http_request(base, "/openapi.json")
        assert status == 200
        assert json.loads(raw)["openapi"] == "3.1.0"

        # 4. OPTIONS preflight
        status, opt_headers, _ = _http_request(base, "/v1/recognize", method="OPTIONS")
        assert status == 204
        assert "POST" in opt_headers["access-control-allow-methods"]

        # 5. POST /v1/recognize (JSON with data URL + externalIds + hands + rejectedCount)
        img_bytes = _png_bytes(np.full((180, 320, 3), 120, dtype=np.uint8))
        data_prefix = "data:" + "image/png;base64,"
        payload = json.dumps(
            {
                "game": "alpha",
                "imageBase64": data_prefix + base64.b64encode(img_bytes).decode("ascii"),
                "topK": 2,
            }
        ).encode("utf-8")
        status, _, raw = _http_request(
            base,
            "/v1/recognize",
            method="POST",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        res = json.loads(raw)
        assert res["game"] == "alpha"
        assert res["width"] == 320 and res["height"] == 180
        assert res["rejectedCount"] == 1
        assert len(res["hands"]) == 1
        assert len(res["cards"]) == 1
        card = res["cards"][0]
        assert card["cardId"] == "C-001"
        assert card["name"] == "Amber Kite"
        assert card["externalIds"] == {"scryfallId": "uuid-amber", "tcgplayerId": "42"}
        assert len(card["quad"]) == 4
        assert card["angleDeg"] == 90.0
        assert len(card["topK"]) == 2
        assert card["topK"][0]["externalIds"] == {"scryfallId": "uuid-amber", "tcgplayerId": "42"}
        assert "externalIds" not in card["topK"][1]

        # 6. POST /v1/recognize raw image/png + filter allowlist excluding C-001
        status, _, raw = _http_request(
            base,
            "/v1/recognize?game=beta&allowlistMode=filter&deckPrior=C-002",
            method="POST",
            body=img_bytes,
            headers={"Content-Type": "image/png"},
        )
        assert status == 200
        filtered = json.loads(raw)
        assert filtered["game"] == "beta"
        assert filtered["cards"] == []
        assert filtered["rejectedCount"] == 2

        # 7. Multi-game missing game -> 400 GAME_REQUIRED; unknown game -> 400 UNKNOWN_GAME
        status, _, raw = _http_request(
            base,
            "/v1/recognize",
            method="POST",
            body=img_bytes,
            headers={"Content-Type": "image/png"},
        )
        assert status == 400 and json.loads(raw)["error"]["code"] == "GAME_REQUIRED"

        status, _, raw = _http_request(
            base,
            "/v1/recognize?game=nope",
            method="POST",
            body=img_bytes,
            headers={"Content-Type": "image/png"},
        )
        assert status == 400 and json.loads(raw)["error"]["code"] == "UNKNOWN_GAME"

        # 8. Oversized body -> 413 PAYLOAD_TOO_LARGE
        status, _, raw = _http_request(
            base,
            "/v1/recognize?game=alpha",
            method="POST",
            body=b"x" * 9000,
            headers={"Content-Type": "image/png"},
        )
        assert status == 413 and json.loads(raw)["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # 9. Invalid image / unsupported media type / 404 / 405
        status, _, raw = _http_request(
            base,
            "/v1/recognize?game=alpha",
            method="POST",
            body=b"not an image",
            headers={"Content-Type": "image/jpeg"},
        )
        assert status == 400 and json.loads(raw)["error"]["code"] == "INVALID_IMAGE"

        status, _, raw = _http_request(
            base,
            "/v1/recognize?game=alpha",
            method="POST",
            body=b"hello",
            headers={"Content-Type": "text/plain"},
        )
        assert status == 415 and json.loads(raw)["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

        status, _, raw = _http_request(base, "/v1/does-not-exist")
        assert status == 404 and json.loads(raw)["error"]["code"] == "NOT_FOUND"

        status, _, raw = _http_request(base, "/v1/health", method="POST", body=b"{}")
        assert status == 405 and json.loads(raw)["error"]["code"] == "METHOD_NOT_ALLOWED"
    finally:
        server.shutdown()
        server.server_close()


def test_timeline_endpoint_with_synthetic_video_and_missing_opencv_501(tmp_path: Path, monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    reg = _stub_registry("demo")
    app = ServeApp(reg)

    # Synthesize a tiny 2-second 4 fps MP4 video (8 frames).
    vid_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120))
    assert writer.isOpened()
    for idx in range(8):
        frame = np.full((120, 160, 3), 20 + idx * 25, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    video_bytes = vid_path.read_bytes()

    # 1. Raw video/mp4 upload
    resp = app.dispatch(
        "POST",
        "/v1/timeline?every=0.5&confirmFrames=2",
        {"Content-Type": "video/mp4"},
        video_bytes,
    )
    assert resp.status == 200, resp.body
    doc = json.loads(resp.body)
    assert doc["game"] == "demo"
    assert doc["durationSec"] > 0.0
    assert len(doc["appearances"]) == 1
    assert doc["appearances"][0]["cardId"] == "C-001"
    assert doc["appearances"][0]["externalIds"] == {"scryfallId": "uuid-amber", "tcgplayerId": "42"}
    assert "0:00 Amber Kite" in doc["chapters"]

    # 2. JSON videoBase64 upload
    b64_payload = json.dumps(
        {
            "videoBase64": base64.b64encode(video_bytes).decode("ascii"),
            "filename": "../../evil;rm -rf /.mp4",
            "every": 0.5,
            "confirmFrames": 2,
        }
    ).encode("utf-8")
    resp_json = app.dispatch("POST", "/v1/timeline", {"Content-Type": "application/json"}, b64_payload)
    assert resp_json.status == 200, resp_json.body
    assert json.loads(resp_json.body)["appearances"][0]["cardId"] == "C-001"

    # 3. Missing OpenCV returns clean 501 JSON error
    from cardvision.infer.frames import VideoSupportMissing
    from cardvision.serve import server as serve_mod

    def _missing(*_a: Any, **_kw: Any) -> Any:
        raise VideoSupportMissing("OpenCV not installed")

    monkeypatch.setattr(serve_mod, "read_video", _missing)
    resp_501 = app.dispatch("POST", "/v1/timeline", {"Content-Type": "video/mp4"}, video_bytes)
    assert resp_501.status == 501
    assert json.loads(resp_501.body)["error"]["code"] == "VIDEO_SUPPORT_MISSING"


def test_load_registry_with_pack_and_release_end_to_end(tmp_path: Path, capsys) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnx")
    import test_browser_fixtures

    demo_dir = tmp_path / "demo"
    test_browser_fixtures.write_demo(demo_dir)
    capsys.readouterr()

    release_dir = demo_dir / "release"
    pack_dir = tmp_path / "toy-pack"
    build_pack(release_dir, pack_dir, pack_id="toy-pack", display_name="Toy Pack")

    # Shared weights folder holding detector.onnx + recognizer.onnx from the demo release.
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    for fname in ("detector.onnx", "recognizer.onnx"):
        (weights_dir / fname).write_bytes((release_dir / fname).read_bytes())

    # Load BOTH the pack (via shared --weights) AND the release (under a second game slug).
    reg = load_registry(
        packs=[f"packgame={pack_dir}"],
        releases=[f"relgame={release_dir}"],
        weights_dir=weights_dir,
    )
    assert reg.game_names == ("packgame", "relgame")

    app = ServeApp(reg)
    frame_bytes = (demo_dir / "table.png").read_bytes()
    for g in ("packgame", "relgame"):
        resp = app.dispatch("POST", f"/v1/recognize?game={g}", {"Content-Type": "image/png"}, frame_bytes)
        assert resp.status == 200, resp.body
        body = json.loads(resp.body)
        assert body["game"] == g
        assert body["width"] > 0 and body["height"] > 0
        assert len(body["cards"]) >= 1


def test_angle_and_chapter_formatting_helpers() -> None:
    from cardvision.infer.scanner import CardAppearance

    # quad=None keeps AABB quarter-turn fallback.
    card = DetectedCard(index=0, box=(0.0, 0.0, 100.0, 140.0), score=0.9, cls=0)
    assert _card_angle_deg(card, 0) == 0.0
    assert _card_angle_deg(card, 1) == 90.0
    assert _card_angle_deg(card, 2) == 180.0
    assert _card_angle_deg(card, 3) == -90.0

    # Quad-bearing portrait and landscape cards resolve printed top-edge angle via card_up_angle_deg.
    portrait = DetectedCard(
        index=0,
        box=(10.0, 10.0, 63.0, 88.0),
        score=0.9,
        cls=0,
        quad=((10.0, 10.0), (73.0, 10.0), (73.0, 98.0), (10.0, 98.0)),
    )
    assert [_card_angle_deg(portrait, k) for k in range(4)] == [0.0, 90.0, 180.0, -90.0]

    landscape = DetectedCard(
        index=1,
        box=(100.0, 10.0, 88.0, 63.0),
        score=0.9,
        cls=0,
        quad=((100.0, 10.0), (188.0, 10.0), (188.0, 73.0), (100.0, 73.0)),
    )
    # canonicalize_quad starts on the east short edge, so look=3 places printed top north (0 deg).
    assert _card_angle_deg(landscape, 3) == 0.0
    assert _card_angle_deg(landscape, 0) == 90.0
    assert _card_angle_deg(landscape, 1) == 180.0
    assert _card_angle_deg(landscape, 2) == -90.0

    apps = [
        CardAppearance("A", "First Card", 5.2, 10.0, 3, 0.9, (0, 0, 0.2, 0.3)),
        CardAppearance("B", "Hour Card", 3665.0, 3670.0, 2, 0.85, (0, 0, 0.2, 0.3)),
    ]
    assert format_chapters(apps) == "0:05 First Card\n1:01:05 Hour Card"


def _raw_http(host: str, port: int, payload: bytes) -> tuple[int, dict[str, Any]]:
    import socket

    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    status = int(status_line.split()[1])
    return status, json.loads(body.decode("utf-8"))


def test_http_framing_rejects_transfer_encoding_duplicate_and_non_digit_content_length() -> None:
    reg = _stub_registry("demo")
    server, _app = create_server(reg, host="127.0.0.1", port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        # 1. Transfer-Encoding + Content-Length smuggling attempt
        st, body = _raw_http(
            host,
            port,
            b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}",
        )
        assert st == 400 and body["error"]["code"] == "INVALID_FRAMING"

        # 2. Transfer-Encoding alone (chunked)
        st, body = _raw_http(
            host,
            port,
            b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        )
        assert st == 501 and body["error"]["code"] == "TRANSFER_ENCODING_NOT_SUPPORTED"

        # 3. Duplicate Content-Length headers
        st, body = _raw_http(
            host,
            port,
            b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        )
        assert st == 400 and body["error"]["code"] == "INVALID_CONTENT_LENGTH"

        # 4. Comma-separated Content-Length header
        st, body = _raw_http(
            host,
            port,
            b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2, 2\r\n\r\n{}",
        )
        assert st == 400 and body["error"]["code"] == "INVALID_CONTENT_LENGTH"

        # 5. Python-accepted non-ASCII-digit Content-Length ("1_0", "+2")
        for bad_cl in (b"1_0", b"+2"):
            st, body = _raw_http(
                host,
                port,
                b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + bad_cl + b"\r\n\r\n{}",
            )
            assert st == 400 and body["error"]["code"] == "INVALID_CONTENT_LENGTH", (bad_cl, st, body)
    finally:
        server.shutdown()
        server.server_close()


def test_timeline_sanitizes_temp_path_checks_cv2_early_and_cleans_on_write_error(monkeypatch) -> None:
    import tempfile

    from cardvision.infer.frames import VideoSupportMissing
    from cardvision.serve import server as serve_mod

    reg = _stub_registry("demo")
    app = ServeApp(reg)

    # 1. Corrupt video ValueError must NOT leak host temp path in HTTP JSON response.
    resp_bad = app.dispatch("POST", "/v1/timeline", {"Content-Type": "video/mp4"}, b"not a valid video file")
    assert resp_bad.status in (400, 501)
    if resp_bad.status == 400:
        msg = json.loads(resp_bad.body)["error"]["message"]
        assert "tabletopcv-serve-" not in msg
        assert "/tmp" not in msg and "/var" not in msg and "/private" not in msg

    # 2. Disk-full OSError during handle.write must still unlink the created temp file.
    created_paths: list[Path] = []
    real_ntf = tempfile.NamedTemporaryFile

    class _FailingWriteFile:
        def __init__(self, real_f: Any) -> None:
            self._real = real_f
            self.name = real_f.name
            created_paths.append(Path(real_f.name))

        def write(self, _data: bytes) -> int:
            raise OSError("No space left on device")

        def __enter__(self) -> _FailingWriteFile:
            self._real.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._real.__exit__(*args)

    monkeypatch.setattr(
        serve_mod.tempfile,
        "NamedTemporaryFile",
        lambda *a, **kw: _FailingWriteFile(real_ntf(*a, **kw)),
    )
    resp_oom = app.dispatch("POST", "/v1/timeline", {"Content-Type": "video/mp4"}, b"abcdef")
    assert resp_oom.status in (500, 501)
    if created_paths:
        assert not created_paths[-1].exists(), "temp file leaked after write OSError"

    # 3. Missing OpenCV check must happen BEFORE creating any temp file.
    created_before = len(created_paths)
    monkeypatch.setattr(serve_mod, "_import_cv2", lambda: (_ for _ in ()).throw(VideoSupportMissing("no cv2")), raising=False)
    resp_501 = app.dispatch("POST", "/v1/timeline", {"Content-Type": "video/mp4"}, b"abcdef")
    assert resp_501.status == 501
    assert len(created_paths) == created_before, "temp file was created despite missing OpenCV"


def test_serve_minor_hardenings_cors_image_format_bounds_and_ambiguous_bank(capsys) -> None:
    from cardvision.serve import validate_cors_origin
    from cardvision.serve.loader import _select_bank_for_session

    # 1. CORS origin validation
    assert validate_cors_origin("*") == "*"
    assert validate_cors_origin("http://localhost:3000") == "http://localhost:3000"
    assert validate_cors_origin("https://app.example.com") == "https://app.example.com"
    for bad in ("http://localhost\r\nX-Inject: 1", "https://example.com/path", "javascript:alert(1)", " * "):
        with pytest.raises(ValueError):
            validate_cors_origin(bad)
    assert cli.main(["serve", "--cors-origin", "http://bad\nheader"]) == 1
    assert "--cors-origin" in capsys.readouterr().err

    # 2. BMP rejected by explicit formats=("JPEG", "PNG", "WEBP")
    reg = _stub_registry("demo")
    app = ServeApp(reg)
    bmp_buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(bmp_buf, format="BMP")
    resp_bmp = app.dispatch("POST", "/v1/recognize", {"Content-Type": "image/png"}, bmp_buf.getvalue())
    assert resp_bmp.status == 400 and json.loads(resp_bmp.body)["error"]["code"] == "INVALID_IMAGE"

    # 3. allowlistBoost upper bound (0.5) and deckPrior max items (512)
    img_b64 = base64.b64encode(_png_bytes(np.zeros((16, 16, 3), dtype=np.uint8))).decode("ascii")
    resp_boost = app.dispatch(
        "POST",
        "/v1/recognize",
        {"Content-Type": "application/json"},
        json.dumps({"imageBase64": img_b64, "allowlistBoost": 0.9}).encode("utf-8"),
    )
    assert resp_boost.status == 400 and json.loads(resp_boost.body)["error"]["code"] == "INVALID_REQUEST"

    resp_prior = app.dispatch(
        "POST",
        "/v1/recognize",
        {"Content-Type": "application/json"},
        json.dumps({"imageBase64": img_b64, "deckPrior": [f"C-{i}" for i in range(600)]}).encode("utf-8"),
    )
    assert resp_prior.status == 400 and json.loads(resp_prior.body)["error"]["code"] == "INVALID_REQUEST"

    # 4. Ambiguous non-universal banks fail loudly instead of silently selecting banks[0]
    with pytest.raises(ServeLoadError, match="multiple banks"):
        _select_bank_for_session(
            {
                "packId": "ambig",
                "banks": [
                    {"modelProfile": "custom-a", "dim": 256},
                    {"modelProfile": "custom-b", "dim": 256},
                ],
            },
            256,
        )

    # 5. Multi-bank packs select the exact universal profile matching the loaded recognizer hash;
    #    cross-profile pinned universal mismatches fail loudly instead of silently mixing spaces.
    from cardvision import release_assets
    from cardvision.serve.loader import _preferred_profile_for_recognizer

    v024_sha = next(a.sha256 for a in release_assets.ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME)
    v020_sha = next(a.sha256 for a in release_assets.V020_ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME)
    dual_manifest = {
        "packId": "dual",
        "banks": [
            {"modelProfile": "universal-v0.20", "dim": 256},
            {"modelProfile": "universal-v0.24", "dim": 256},
        ],
    }
    assert _preferred_profile_for_recognizer(v024_sha) == "universal-v0.24"
    assert _preferred_profile_for_recognizer(v020_sha) == "universal-v0.20"
    assert _preferred_profile_for_recognizer("0" * 64) is None
    assert _select_bank_for_session(dual_manifest, 256, preferred_profile=_preferred_profile_for_recognizer(v024_sha))["modelProfile"] == "universal-v0.24"
    assert _select_bank_for_session(dual_manifest, 256, preferred_profile=_preferred_profile_for_recognizer(v020_sha))["modelProfile"] == "universal-v0.20"

    single_v020 = {"packId": "single-v020", "banks": [{"modelProfile": "universal-v0.20", "dim": 256}]}
    single_v024 = {"packId": "single-v024", "banks": [{"modelProfile": "universal-v0.24", "dim": 256}]}
    single_custom = {"packId": "single-custom", "banks": [{"modelProfile": "custom-rec-v1", "dim": 256}]}

    with pytest.raises(ServeLoadError, match=r"fetch-weights --release v0\.20\.0"):
        _select_bank_for_session(single_v020, 256, preferred_profile=_preferred_profile_for_recognizer(v024_sha))
    with pytest.raises(ServeLoadError, match=r"fetch-weights --release v0\.25\.0"):
        _select_bank_for_session(single_v024, 256, preferred_profile=_preferred_profile_for_recognizer(v020_sha))

    # Unknown/custom recognizer falls back to a single matching-dim bank; pinned recognizer also accepts a custom bank.
    assert _select_bank_for_session(single_v020, 256, preferred_profile=_preferred_profile_for_recognizer("0" * 64))["modelProfile"] == "universal-v0.20"
    assert _select_bank_for_session(single_custom, 256, preferred_profile=_preferred_profile_for_recognizer("0" * 64))["modelProfile"] == "custom-rec-v1"
    assert _select_bank_for_session(single_custom, 256, preferred_profile=_preferred_profile_for_recognizer(v024_sha))["modelProfile"] == "custom-rec-v1"


def test_resolve_weights_dir_keeps_prior_quad_s_before_nano_and_prefers_v33(tmp_path: Path) -> None:
    """An existing v0.24.0/v0.20.0 weights folder keeps Quad-S v3 instead of downgrading to Quad-Nano,
    while a folder containing both v3 and v3.3 prefers v3.3."""
    from cardvision import release_assets
    from cardvision.serve.loader import resolve_weights_dir

    v024_dir = tmp_path / "v024-weights"
    v024_dir.mkdir()
    (v024_dir / release_assets.UNIVERSAL_RECOGNIZER_NAME).write_bytes(b"rec")
    (v024_dir / "yolox_s_quad_v3_960x544-int8w.onnx").write_bytes(b"det-s-v3")
    (v024_dir / release_assets.UNIVERSAL_DETECTOR_NANO_NAME).write_bytes(b"det-nano")

    det, rec = resolve_weights_dir(v024_dir)
    assert det.name == "yolox_s_quad_v3_960x544-int8w.onnx"
    assert rec.name == release_assets.UNIVERSAL_RECOGNIZER_NAME

    both_dir = tmp_path / "both-weights"
    both_dir.mkdir()
    (both_dir / release_assets.UNIVERSAL_RECOGNIZER_NAME).write_bytes(b"rec")
    (both_dir / "yolox_s_quad_v3_960x544-int8w.onnx").write_bytes(b"det-s-v3")
    (both_dir / release_assets.UNIVERSAL_DETECTOR_NAME).write_bytes(b"det-s-v33")
    (both_dir / release_assets.UNIVERSAL_DETECTOR_NANO_NAME).write_bytes(b"det-nano")

    det_both, rec_both = resolve_weights_dir(both_dir)
    assert det_both.name == release_assets.UNIVERSAL_DETECTOR_NAME
    assert rec_both.name == release_assets.UNIVERSAL_RECOGNIZER_NAME


