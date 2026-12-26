// SPDX-License-Identifier: Apache-2.0
export interface WeightPin {
  readonly role: string;
  readonly name: string;
  readonly bytes: number;
  readonly sha256: string;
}
export const RELEASE_TAG: string;
export const BASE_URL: string;
export const WEIGHT_PINS: readonly WeightPin[];
export function verifyPinnedWeightsDir(dir: string): string[];
export function fetchPinnedWeights(outDir: string, opts?: { fetchImpl?: typeof fetch }): Promise<void>;
