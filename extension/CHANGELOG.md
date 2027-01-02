<!-- SPDX-License-Identifier: Apache-2.0 -->

# TabletopCV Chrome Extension Changelog

All notable changes to the TabletopCV Chrome Mode A extension (`extension/`) are documented in
this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.1] - 2027-01-02

### Changed

- Publishes the Chrome Mode A `0.3.x` release (direct `.zip` pack import and serialized MV3 Pack
  Manager tab deduplication) through the automated Chrome Web Store release workflow after
  configuring the TabletopCV publisher ID (`b5aaca26-41f1-483e-880c-b42692cb050e`).

## [0.3.0] - 2027-01-01

### Added

- Direct `.zip` pack import and drag-and-drop in Pack Manager (`Load Local Pack (.zip or Folder)`),
  using a hardened zero-dependency streaming ZIP reader with STORE and DEFLATE support, IEEE
  CRC-32 verification, inflation byte caps, and manifest-first validation.

### Fixed

- Serialized MV3 extension tab deduplication in `focusOrOpenExtensionPage` using
  `chrome.runtime.getContexts` so repeated clicks on **Manage / Add Packs** focus the existing
  Pack Manager tab without requiring the `tabs` permission.

## [0.2.0] - 2026-12-31

### Changed

- Updated bundled universal detector weights to `v0.25.0` (`Quad-S v3.3` with Stride-32 corner
  shear fix alongside `Quad-Nano v3` and `universal_dinov2_s_spatial`).
- Refreshed Pack Manager layout with installed packs first, 6 one-click reference packs with
  disclosed card art hosts, and sticky active pack persistence with a collapsible in-player
  drawer (`Alt+Shift+T`).

## [0.1.0] - 2026-12-30

### Added

- Initial public Mode A Chrome MV3 extension with bundled universal ONNX weights, isolated
  compute iframe (`WebGPU` + CPU `WASM` fallback), offline synthetic Toy Game self-test, and
  explicit Consent Card pack installation into local IndexedDB.
