# SPDX-License-Identifier: Apache-2.0
"""Zero-extra-dependency local HTTP and OpenAPI 3.1 inference server (``tabletopcv serve``)."""

from cardvision.serve.loader import (
    GameSlot,
    ServeLoadError,
    ServeRegistry,
    load_registry,
    parse_game_pack_target,
    parse_game_target,
    resolve_weights_dir,
)
from cardvision.serve.openapi import build_openapi_spec
from cardvision.serve.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_IMAGE_BODY_BYTES,
    MAX_VIDEO_BODY_BYTES,
    ApiResponse,
    ServeApp,
    create_server,
    format_chapters,
    validate_cors_origin,
)

__all__ = [
    "ApiResponse",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "GameSlot",
    "MAX_IMAGE_BODY_BYTES",
    "MAX_VIDEO_BODY_BYTES",
    "ServeApp",
    "ServeLoadError",
    "ServeRegistry",
    "build_openapi_spec",
    "create_server",
    "format_chapters",
    "load_registry",
    "parse_game_pack_target",
    "parse_game_target",
    "resolve_weights_dir",
    "validate_cors_origin",
]
