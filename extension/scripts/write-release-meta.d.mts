// SPDX-License-Identifier: Apache-2.0

export interface ReleaseVendorMeta {
  schemaVersion: 1;
  toolkit: {
    version: string;
    commit: string;
  };
  ort: {
    version: string;
  };
}

export function readToolkitVersion(rootDir?: string): string;
export function readOrtVersion(rootDir?: string): string;
export function buildReleaseVendorMeta(opts: { commit: string; rootDir?: string }): ReleaseVendorMeta;
