# SPDX-License-Identifier: Apache-2.0
"""Live broadcast bridge: tabletop state machine, SSE event stream, OBS overlay, and producer desk."""

from cardvision.bridge.art import art_origin, resolve_card_art, validate_art_url
from cardvision.bridge.capture import CaptureLoop, clamp_fps
from cardvision.bridge.server import DEFAULT_HOST, DEFAULT_PORT, BridgeApp, create_bridge_server
from cardvision.bridge.state import BridgeConfig, BridgeEventV1, BridgeState, parse_decklist_file

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "BridgeApp",
    "BridgeConfig",
    "BridgeEventV1",
    "BridgeState",
    "CaptureLoop",
    "art_origin",
    "clamp_fps",
    "create_bridge_server",
    "parse_decklist_file",
    "resolve_card_art",
    "validate_art_url",
]
