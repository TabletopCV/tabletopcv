# SPDX-License-Identifier: Apache-2.0
"""Load local or cached remote Game Pack v1 packs and local release documents for ``tabletopcv serve``."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from cardvision import release_assets
from cardvision.core.bank import load_bank
from cardvision.core.catalog import Catalog, load_catalog
from cardvision.core.onnx import DEFAULT_PROVIDERS, create_session, output_width
from cardvision.core.preprocess import CONTRACTS, FULL128, preprocessor
from cardvision.detect import Detector
from cardvision.evaluate.config import open_configuration, spec_from_release
from cardvision.infer.pipeline import Pipeline
from cardvision.pack.build import PACK_MANIFEST_NAME, resolve_release_dir, slugify_pack_id
from cardvision.pack.remote_cache import fetch_and_cache_remote_pack
from cardvision.pack.schema import UNIVERSAL_MODEL_PROFILE, UNIVERSAL_MODEL_PROFILE_V020, PackError
from cardvision.pack.verify import FetchFn, verify_local_pack
from cardvision.recognize import AcceptRule, Recognizer
from cardvision.recognize.recognizer import declared_contract
from cardvision.spatial.stage import SpatialStage

_GAME_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

DETECTOR_CANDIDATES: tuple[str, ...] = (
    release_assets.UNIVERSAL_DETECTOR_NAME,
    # Keep existing v0.24.0/v0.20.0 weights folders on Quad-S instead of falling back to Quad-Nano.
    release_assets.PRIOR_UNIVERSAL_DETECTOR_NAME,
    release_assets.UNIVERSAL_DETECTOR_NANO_NAME,
    "detector.onnx",
)
RECOGNIZER_CANDIDATES: tuple[str, ...] = (
    release_assets.UNIVERSAL_RECOGNIZER_NAME,
    "recognizer.onnx",
)


class ServeLoadError(ValueError):
    """Raised when ``--pack``, ``--release``, or ``--weights`` cannot be loaded cleanly."""


def parse_game_pack_target(spec: str) -> tuple[str | None, Path | str]:
    """Parse ``PATH``, ``URL``, ``GAME=PATH``, or ``GAME=URL`` into ``(optional_game_slug, Path | str)``.

    Bare URLs (including query strings containing ``=``) are recognized before splitting on
    ``=``. Only ``https://`` remote URLs are accepted; other URL schemes raise ``ServeLoadError``.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ServeLoadError("empty pack/release argument")
    raw = spec.strip()
    if _URL_SCHEME_RE.match(raw):
        if raw.lower().startswith("https://"):
            return None, raw
        raise ServeLoadError(
            f"unsupported remote URL scheme in {raw!r}; only https:// URLs are supported for --pack"
        )
    if "=" in raw and not Path(raw).exists():
        game, _, target_str = raw.partition("=")
        game = game.strip()
        target_str = target_str.strip()
        if not game or not _GAME_SLUG_RE.fullmatch(game):
            raise ServeLoadError(
                f"invalid game slug {game!r} in {spec!r} (use ASCII letters, digits, '.', '_' or '-')"
            )
        if not target_str:
            raise ServeLoadError(f"missing path or URL after '=' in {spec!r}")
        if _URL_SCHEME_RE.match(target_str):
            if target_str.lower().startswith("https://"):
                return game, target_str
            raise ServeLoadError(
                f"unsupported remote URL scheme in {spec!r}; only https:// URLs are supported for --pack"
            )
        return game, Path(target_str)
    return None, Path(raw)


def parse_pack_cache_dir(value: str) -> Path:
    """Parse ``--pack-cache-dir``, rejecting empty or whitespace-only values before ``Path()``."""
    if not isinstance(value, str) or not value.strip():
        import argparse

        raise argparse.ArgumentTypeError("cache directory path must not be empty or whitespace")
    return Path(value)


def parse_game_target(spec: str) -> tuple[str | None, Path]:
    """Parse ``PATH`` or ``GAME=PATH`` into ``(optional_game_slug, Path)`` (local paths only)."""
    if not isinstance(spec, str) or not spec.strip():
        raise ServeLoadError("empty pack/release argument")
    raw = spec.strip()
    if _URL_SCHEME_RE.match(raw):
        raise ServeLoadError(f"remote URL {raw!r} is not supported here; pass a local path")
    if "=" in raw and not Path(raw).exists():
        _game, _, target_str = raw.partition("=")
        if _URL_SCHEME_RE.match(target_str.strip()):
            raise ServeLoadError(f"remote URL {target_str.strip()!r} is not supported here; pass a local path")
    game, target = parse_game_pack_target(raw)
    if isinstance(target, str):
        raise ServeLoadError(f"remote URL {target!r} is not supported here; pass a local path")
    return game, target


def resolve_weights_dir(weights_dir: str | Path) -> tuple[Path, Path]:
    """Find ``(detector_onnx, recognizer_onnx)`` inside a shared weights folder."""
    folder = Path(weights_dir).resolve()
    if not folder.is_dir():
        raise ServeLoadError(
            f"--weights {weights_dir}: folder does not exist (run `tabletopcv fetch-weights --out {weights_dir}`)"
        )
    detector = next((folder / name for name in DETECTOR_CANDIDATES if (folder / name).is_file()), None)
    recognizer = next((folder / name for name in RECOGNIZER_CANDIDATES if (folder / name).is_file()), None)
    missing: list[str] = []
    if detector is None:
        missing.append(f"detector ({' or '.join(DETECTOR_CANDIDATES)})")
    if recognizer is None:
        missing.append(f"recognizer ({' or '.join(RECOGNIZER_CANDIDATES)})")
    if missing:
        raise ServeLoadError(
            f"--weights {folder} is missing {', '.join(missing)}; run `tabletopcv fetch-weights --out {folder}`"
        )
    return detector, recognizer  # type: ignore[return-value]


@dataclass
class GameSlot:
    """One loaded game ready to serve recognition and video timeline requests."""

    game: str
    display_name: str
    source_kind: Literal["pack", "release"]
    catalog: Catalog
    pipeline: Pipeline
    lock: threading.Lock = field(repr=False)
    detector_name: str
    recognizer_name: str
    has_spatial: bool = False
    has_geometric: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    art_config: dict[str, Any] | None = None

    @property
    def has_external_ids(self) -> bool:
        return any(bool(card.external_ids) for card in self.catalog)

    def info(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "game": self.game,
            "displayName": self.display_name,
            "source": self.source_kind,
            "cardCount": len(self.catalog),
            "hasSpatial": self.has_spatial,
            "hasGeometric": self.has_geometric,
            "hasExternalIds": self.has_external_ids,
            "accept": self.pipeline.recognizer.rule.to_json(),
            "models": {
                "detector": self.detector_name,
                "recognizer": self.recognizer_name,
            },
        }
        out.update(self.metadata)
        return out


class ServeRegistry:
    """Registry of loaded games and shared model metadata."""

    def __init__(self, slots: Sequence[GameSlot]) -> None:
        if not slots:
            raise ServeLoadError("at least one --pack or --release must be loaded")
        self._slots: dict[str, GameSlot] = {}
        for slot in slots:
            if slot.game in self._slots:
                raise ServeLoadError(f"duplicate game name {slot.game!r}; disambiguate with GAME=PATH")
            self._slots[slot.game] = slot

    @property
    def game_names(self) -> tuple[str, ...]:
        return tuple(self._slots)

    def games_info(self) -> list[dict[str, Any]]:
        return [slot.info() for slot in self._slots.values()]

    def models_summary(self) -> dict[str, Any]:
        detectors = list(dict.fromkeys(slot.detector_name for slot in self._slots.values()))
        recognizers = list(dict.fromkeys(slot.recognizer_name for slot in self._slots.values()))
        return {
            "detector": detectors[0] if len(detectors) == 1 else detectors,
            "recognizer": recognizers[0] if len(recognizers) == 1 else recognizers,
        }

    def resolve_game(self, game: str | None) -> GameSlot:
        if game is not None and game != "":
            slot = self._slots.get(game)
            if slot is None:
                avail = ", ".join(self._slots)
                raise KeyError(f"unknown game {game!r} (loaded: {avail})")
            return slot
        if len(self._slots) == 1:
            return next(iter(self._slots.values()))
        avail = ", ".join(self._slots)
        raise ValueError(f"game is required when multiple games are loaded (available: {avail})")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_RELEASE_FOR_PROFILE: dict[str, str] = {
    UNIVERSAL_MODEL_PROFILE: release_assets.RELEASE_TAG,
    UNIVERSAL_MODEL_PROFILE_V020: release_assets.V020_RELEASE_TAG,
}


def _preferred_profile_for_recognizer(rec_sha256: str | None) -> str | None:
    v024_rec_sha = next((a.sha256 for a in release_assets.ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME), None)
    v020_rec_sha = next((a.sha256 for a in release_assets.V020_ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME), None)
    if rec_sha256 is not None and rec_sha256 == v020_rec_sha:
        return UNIVERSAL_MODEL_PROFILE_V020
    if rec_sha256 is not None and rec_sha256 == v024_rec_sha:
        return UNIVERSAL_MODEL_PROFILE
    return None


def _select_bank_for_session(
    manifest: dict[str, Any],
    rec_dim: int,
    *,
    preferred_profile: str | None = UNIVERSAL_MODEL_PROFILE,
) -> dict[str, Any]:
    banks = manifest["banks"]
    if preferred_profile is not None:
        for entry in banks:
            if entry.get("modelProfile") == preferred_profile and int(entry["dim"]) == rec_dim:
                return entry
    matching = [entry for entry in banks if int(entry["dim"]) == rec_dim]
    if (
        preferred_profile in _RELEASE_FOR_PROFILE
        and matching
        and all(entry.get("modelProfile") in _RELEASE_FOR_PROFILE for entry in matching)
    ):
        other_profiles = sorted({str(entry["modelProfile"]) for entry in matching})
        hint_tag = _RELEASE_FOR_PROFILE[other_profiles[0]]
        profiles = ", ".join(other_profiles)
        raise ServeLoadError(
            f"pack {manifest['packId']!r} targets {profiles} (dim {rec_dim}), which does not match "
            f"the loaded {preferred_profile!r} recognizer; run `tabletopcv fetch-weights --release {hint_tag}` "
            "or use a pack built for the loaded model profile"
        )
    if len(matching) == 1:
        return matching[0]
    if len(matching) > 1:
        profiles = ", ".join(b["modelProfile"] for b in matching)
        wanted = f" and none uses {preferred_profile!r}" if preferred_profile is not None else ""
        raise ServeLoadError(
            f"pack {manifest['packId']!r} has multiple banks matching dim {rec_dim} ({profiles}){wanted}"
        )
    avail = ", ".join(f"{b['modelProfile']}(dim={b['dim']})" for b in banks)
    raise ServeLoadError(
        f"pack {manifest['packId']!r} has no bank matching recognizer dim {rec_dim} (available: {avail})"
    )


def load_registry(
    *,
    packs: Sequence[str] = (),
    releases: Sequence[str] = (),
    weights_dir: str | Path | None = None,
    providers: Sequence[str] = DEFAULT_PROVIDERS,
    intra_op_threads: int = 2,
    pack_cache_dir: str | Path | None = None,
    refresh_packs: bool = False,
    pack_fetcher: FetchFn | None = None,
) -> ServeRegistry:
    """Load all requested ``--pack`` (local or cached HTTPS URL) and local ``--release`` targets."""
    if not packs and not releases:
        raise ServeLoadError("pass at least one --pack PATH_OR_URL or --release PATH")
    if isinstance(intra_op_threads, bool) or not isinstance(intra_op_threads, int) or intra_op_threads < 1:
        raise ServeLoadError(f"intra_op_threads must be a positive integer, got {intra_op_threads!r}")

    slots: list[GameSlot] = []

    shared_detector: Detector | None = None
    shared_rec_session: Any = None
    shared_lock: threading.Lock | None = None
    shared_det_name = ""
    shared_rec_name = ""
    shared_rec_dim = 0
    shared_preferred_profile: str | None = UNIVERSAL_MODEL_PROFILE

    if packs:
        if weights_dir is None:
            raise ServeLoadError("--weights DIR is required when loading a --pack (packs never bundle .onnx models)")
        det_path, rec_path = resolve_weights_dir(weights_dir)
        shared_detector = Detector.open(det_path, providers=providers, intra_op_threads=intra_op_threads)
        shared_rec_session = create_session(rec_path, providers=providers, intra_op_threads=intra_op_threads)
        shared_rec_dim = output_width(shared_rec_session)
        shared_lock = threading.Lock()
        shared_det_name = det_path.name
        shared_rec_name = rec_path.name
        shared_preferred_profile = _preferred_profile_for_recognizer(_sha256_file(rec_path))

    for spec_str in packs:
        explicit_game, target = parse_game_pack_target(spec_str)
        if isinstance(target, str):
            target_label = target
            try:
                manifest_path = fetch_and_cache_remote_pack(
                    target,
                    cache_dir=pack_cache_dir,
                    refresh=refresh_packs,
                    profile=None,
                    fetcher=pack_fetcher,
                )
            except PackError as exc:
                raise ServeLoadError(f"--pack {target_label}: failed remote Pack v1 verification: {exc}") from None
            folder = manifest_path.parent
        else:
            target_label = str(target)
            report = verify_local_pack(target)
            if not report.ok:
                reasons = "; ".join(f"[{i.code}] {i.path}: {i.message}" for i in report.issues)
                raise ServeLoadError(f"--pack {target_label}: failed Pack v1 verification: {reasons}")
            resolved = target.resolve()
            manifest_path = (resolved / PACK_MANIFEST_NAME) if resolved.is_dir() else resolved
            folder = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_art = manifest.get("art")
        art_config = dict(raw_art) if isinstance(raw_art, dict) else None
        bank_ref = _select_bank_for_session(
            manifest,
            shared_rec_dim,
            preferred_profile=shared_preferred_profile,
        )

        cat_path = folder / manifest["catalog"]["path"]
        bank_path = folder / bank_ref["path"]
        catalog = load_catalog(cat_path)
        ids, rows, doc = load_bank(bank_path)
        contract = declared_contract(doc) or FULL128
        if contract not in CONTRACTS:
            raise ServeLoadError(f"--pack {target_label}: unsupported bank preprocessing contract {contract!r}")

        spatial_stage: SpatialStage | None = None
        if "spatialPath" in bank_ref:
            spatial_stage = SpatialStage.open(folder / bank_ref["spatialPath"], bank=bank_path)

        rule = AcceptRule(
            tau=float(bank_ref["acceptTau"]),
            delta=float(bank_ref["acceptDelta"]),
            rotation_retry=bool(bank_ref.get("rotationRetry", True)),
        )
        recognizer = Recognizer(
            shared_rec_session,
            ids,
            rows,
            catalog.names(),
            rule,
            preprocessor(contract),
            catalog.identities(),
            spatial=spatial_stage,
        )
        pipeline = Pipeline(shared_detector, recognizer)  # type: ignore[arg-type]
        game_slug = explicit_game or manifest["packId"]
        slots.append(
            GameSlot(
                game=game_slug,
                display_name=manifest["displayName"],
                source_kind="pack",
                catalog=catalog,
                pipeline=pipeline,
                lock=shared_lock,  # type: ignore[arg-type]
                detector_name=shared_det_name,
                recognizer_name=shared_rec_name,
                has_spatial=spatial_stage is not None,
                metadata={
                    "packId": manifest["packId"],
                    "shortName": manifest["shortName"],
                    "version": manifest["version"],
                    "cardFormat": manifest["cardFormat"],
                    "languages": list(manifest["languages"]),
                    "modelProfile": bank_ref["modelProfile"],
                },
                art_config=art_config,
            )
        )

    for spec_str in releases:
        try:
            explicit_game, target_path = parse_game_target(spec_str)
        except ServeLoadError as exc:
            raise ServeLoadError(f"--release {spec_str}: {exc}") from None
        try:
            release_dir = resolve_release_dir(target_path)
        except Exception as exc:
            raise ServeLoadError(f"--release {target_path}: {exc}") from None
        release_json = release_dir / "release.json"
        try:
            spec = spec_from_release(release_json)
            if (release_dir / "spatial.json").is_file():
                spec = spec.replacing(spatial=release_dir / "spatial.json")
            elif (release_dir / "spatial.bin").is_file():
                spec = spec.replacing(spatial=release_dir / "spatial.bin")
            config = open_configuration(spec, intra_op_threads=intra_op_threads)
        except Exception as exc:
            raise ServeLoadError(f"--release {target_path}: {exc}") from None

        game_slug = explicit_game or slugify_pack_id(config.catalog.game)
        slots.append(
            GameSlot(
                game=game_slug,
                display_name=config.catalog.game,
                source_kind="release",
                catalog=config.catalog,
                pipeline=config.pipeline,
                lock=threading.Lock(),
                detector_name=spec.detector.name,
                recognizer_name=spec.recognizer.name,
                has_spatial=config.pipeline.recognizer.spatial is not None,
                has_geometric=config.pipeline.recognizer.geometric is not None,
                metadata={
                    "releaseId": spec.release_id,
                    "locale": config.catalog.locale,
                },
            )
        )

    return ServeRegistry(slots)
