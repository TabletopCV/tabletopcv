# SPDX-License-Identifier: Apache-2.0
"""OpenAPI 3.1.0 schema for ``tabletopcv serve``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def build_openapi_spec(version: str, games: Sequence[str] = ()) -> dict[str, Any]:
    """Return a complete OpenAPI 3.1.0 specification document for ``tabletopcv serve``."""
    game_schema: dict[str, Any] = {"type": "string", "description": "Loaded game identifier."}
    if games:
        game_schema["enum"] = list(games)

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "TabletopCV Local Inference API",
            "version": version,
            "description": (
                "Local zero-dependency HTTP API for trading-card detection, recognition, "
                "and video timeline indexing powered by TabletopCV."
            ),
            "license": {"name": "Apache-2.0", "identifier": "Apache-2.0"},
        },
        "paths": {
            "/v1/health": {
                "get": {
                    "operationId": "getHealth",
                    "summary": "Server health, package version, loaded games, and model info.",
                    "responses": {
                        "200": {
                            "description": "Server is healthy.",
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/HealthResponse"}}
                            },
                        }
                    },
                }
            },
            "/v1/games": {
                "get": {
                    "operationId": "listGames",
                    "summary": "List loaded games, card counts, and pack or release metadata.",
                    "responses": {
                        "200": {
                            "description": "Loaded game slots.",
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/GamesResponse"}}
                            },
                        }
                    },
                }
            },
            "/openapi.json": {
                "get": {
                    "operationId": "getOpenApi",
                    "summary": "Return this OpenAPI 3.1 specification.",
                    "responses": {
                        "200": {
                            "description": "OpenAPI 3.1 JSON schema.",
                            "content": {"application/json": {"schema": {"type": "object"}}},
                        }
                    },
                }
            },
            "/v1/recognize": {
                "post": {
                    "operationId": "recognizeImage",
                    "summary": "Detect and recognize cards in a single image.",
                    "parameters": [
                        {
                            "name": "game",
                            "in": "query",
                            "required": False,
                            "schema": game_schema,
                            "description": "Game slug (optional when only one game is loaded; used for raw image uploads).",
                        },
                        {
                            "name": "allowlistMode",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string", "enum": ["boost", "filter"], "default": "boost"},
                        },
                        {
                            "name": "topK",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
                        },
                        {
                            "name": "deckPrior",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string"},
                            "description": "Comma-separated card IDs or names for raw image uploads.",
                        },
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/RecognizeRequest"}},
                            "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                            "image/png": {"schema": {"type": "string", "format": "binary"}},
                            "image/webp": {"schema": {"type": "string", "format": "binary"}},
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Recognized cards and hands.",
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/RecognizeResponse"}}
                            },
                        },
                        "400": {
                            "description": "Invalid request payload or unknown game.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                        "413": {
                            "description": "Request body exceeds the 32 MiB image limit.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                        "415": {
                            "description": "Unsupported Content-Type.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                    },
                }
            },
            "/v1/timeline": {
                "post": {
                    "operationId": "indexVideoTimeline",
                    "summary": "Scan a video and return debounced card appearances and chapter timestamps.",
                    "parameters": [
                        {
                            "name": "game",
                            "in": "query",
                            "required": False,
                            "schema": game_schema,
                        },
                        {
                            "name": "every",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "number", "exclusiveMinimum": 0, "default": 1.0},
                            "description": "Frame sampling interval in seconds.",
                        },
                        {
                            "name": "confirmFrames",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "integer", "minimum": 1, "default": 2},
                        },
                        {
                            "name": "confirmWindowSec",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "number", "minimum": 0, "default": 3.0},
                        },
                        {
                            "name": "disappearAfterSec",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "number", "minimum": 0, "default": 4.0},
                        },
                        {
                            "name": "boardGraph",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "boolean", "default": False},
                            "description": (
                                "Enable BoardGraph multi-frame consensus pooling, occlusion carry, and "
                                "ambiguity-gated deck priors (defaults confirmFrames to 1 when omitted)."
                            ),
                        },
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/TimelineRequest"}},
                            "video/mp4": {"schema": {"type": "string", "format": "binary"}},
                            "video/webm": {"schema": {"type": "string", "format": "binary"}},
                            "video/quicktime": {"schema": {"type": "string", "format": "binary"}},
                            "video/x-matroska": {"schema": {"type": "string", "format": "binary"}},
                            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Debounced card appearances and YouTube-ready chapters.",
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/TimelineResponse"}}
                            },
                        },
                        "400": {
                            "description": "Invalid video or request parameters.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                        "413": {
                            "description": "Request body exceeds the 128 MiB video limit.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                        "501": {
                            "description": "Video extra (opencv-python-headless) is not installed.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}},
                        },
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "ErrorResponse": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {
                        "error": {
                            "type": "object",
                            "required": ["code", "message"],
                            "properties": {
                                "code": {"type": "string"},
                                "message": {"type": "string"},
                            },
                        }
                    },
                },
                "HealthResponse": {
                    "type": "object",
                    "required": ["status", "version", "games", "models"],
                    "properties": {
                        "status": {"type": "string", "const": "ok"},
                        "version": {"type": "string"},
                        "games": {"type": "array", "items": {"type": "string"}},
                        "models": {
                            "type": "object",
                            "properties": {
                                "detector": {"type": ["string", "array"]},
                                "recognizer": {"type": ["string", "array"]},
                            },
                        },
                    },
                },
                "GamesResponse": {
                    "type": "object",
                    "required": ["games"],
                    "properties": {
                        "games": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["game", "displayName", "source", "cardCount"],
                                "properties": {
                                    "game": {"type": "string"},
                                    "displayName": {"type": "string"},
                                    "source": {"type": "string", "enum": ["pack", "release"]},
                                    "cardCount": {"type": "integer"},
                                    "hasSpatial": {"type": "boolean"},
                                    "hasGeometric": {"type": "boolean"},
                                    "hasExternalIds": {"type": "boolean"},
                                    "accept": {"type": "object"},
                                    "models": {"type": "object"},
                                },
                            },
                        }
                    },
                },
                "RecognizeRequest": {
                    "type": "object",
                    "required": ["imageBase64"],
                    "properties": {
                        "imageBase64": {
                            "type": "string",
                            "description": "Base64-encoded JPEG, PNG, or WebP image (optional data URL prefix).",
                        },
                        "game": game_schema,
                        "deckPrior": {
                            "type": "array",
                            "maxItems": 512,
                            "items": {"type": "string", "maxLength": 128},
                            "description": "Optional list of card IDs or names to boost or filter.",
                        },
                        "allowlistMode": {
                            "type": "string",
                            "enum": ["boost", "filter"],
                            "default": "boost",
                        },
                        "allowlistBoost": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 0.5,
                            "default": 0.06,
                        },
                        "topK": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 3,
                        },
                    },
                },
                "TopKCandidate": {
                    "type": "object",
                    "required": ["cardId", "name", "score", "margin"],
                    "properties": {
                        "cardId": {"type": "string"},
                        "name": {"type": "string"},
                        "externalIds": {"type": "object", "additionalProperties": {"type": "string"}},
                        "score": {"type": "number"},
                        "margin": {"type": "number"},
                    },
                },
                "RecognizedCard": {
                    "type": "object",
                    "required": ["cardId", "name", "box", "quad", "angleDeg", "score", "margin", "topK"],
                    "properties": {
                        "cardId": {"type": "string"},
                        "name": {"type": "string"},
                        "externalIds": {"type": "object", "additionalProperties": {"type": "string"}},
                        "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "quad": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        },
                        "angleDeg": {"type": "number"},
                        "score": {"type": "number"},
                        "margin": {"type": "number"},
                        "topK": {"type": "array", "items": {"$ref": "#/components/schemas/TopKCandidate"}},
                    },
                },
                "HandDetection": {
                    "type": "object",
                    "required": ["box", "quad", "score"],
                    "properties": {
                        "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "quad": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        },
                        "score": {"type": "number"},
                    },
                },
                "RecognizeResponse": {
                    "type": "object",
                    "required": ["game", "width", "height", "elapsedMs", "cards", "hands", "rejectedCount"],
                    "properties": {
                        "game": {"type": "string"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                        "elapsedMs": {"type": "number"},
                        "cards": {"type": "array", "items": {"$ref": "#/components/schemas/RecognizedCard"}},
                        "hands": {"type": "array", "items": {"$ref": "#/components/schemas/HandDetection"}},
                        "rejectedCount": {"type": "integer"},
                    },
                },
                "TimelineRequest": {
                    "type": "object",
                    "required": ["videoBase64"],
                    "properties": {
                        "videoBase64": {"type": "string", "description": "Base64-encoded video file."},
                        "filename": {"type": "string", "description": "Optional filename hint for container suffix."},
                        "game": game_schema,
                        "every": {"type": "number", "exclusiveMinimum": 0, "default": 1.0},
                        "deckPrior": {
                            "type": "array",
                            "maxItems": 512,
                            "items": {"type": "string", "maxLength": 128},
                        },
                        "allowlistMode": {"type": "string", "enum": ["boost", "filter"], "default": "boost"},
                        "allowlistBoost": {"type": "number", "minimum": 0, "maximum": 0.5, "default": 0.06},
                        "confirmFrames": {"type": "integer", "minimum": 1, "default": 2},
                        "confirmWindowSec": {"type": "number", "minimum": 0, "default": 3.0},
                        "disappearAfterSec": {"type": "number", "minimum": 0, "default": 4.0},
                        "boardGraph": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "Enable BoardGraph multi-frame consensus pooling, occlusion carry, and "
                                "ambiguity-gated deck priors (defaults confirmFrames to 1 when omitted)."
                            ),
                        },
                    },
                },
                "CardAppearance": {
                    "type": "object",
                    "required": ["cardId", "name", "tFirstSec", "tLastSec", "sightings", "bestScore", "box", "boxes", "active"],
                    "properties": {
                        "cardId": {"type": "string"},
                        "name": {"type": ["string", "null"]},
                        "externalIds": {"type": "object", "additionalProperties": {"type": "string"}},
                        "tFirstSec": {"type": "number"},
                        "tLastSec": {"type": "number"},
                        "sightings": {"type": "integer"},
                        "bestScore": {"type": "number"},
                        "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "boxes": {"type": "array", "items": {"type": "object"}},
                        "active": {"type": "boolean"},
                    },
                },
                "TimelineResponse": {
                    "type": "object",
                    "required": ["game", "durationSec", "appearances", "chapters"],
                    "properties": {
                        "game": {"type": "string"},
                        "durationSec": {"type": "number"},
                        "appearances": {"type": "array", "items": {"$ref": "#/components/schemas/CardAppearance"}},
                        "chapters": {
                            "type": "string",
                            "description": "Newline-separated YouTube chapter timestamps (M:SS or H:MM:SS Card Name).",
                        },
                    },
                },
            }
        },
    }
