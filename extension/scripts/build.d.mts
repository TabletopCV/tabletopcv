// SPDX-License-Identifier: Apache-2.0
export function verifyModeAManifest(manifest: Record<string, unknown>): string[];
export function runBuild(opts?: { store?: boolean; standin?: boolean; out?: string; weightsDir?: string }): Promise<{
  outDir: string;
  manifest: Record<string, unknown>;
  assetsInfo: Record<string, unknown>;
}>;
