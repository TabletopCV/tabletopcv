// SPDX-License-Identifier: Apache-2.0

export interface StandinAssetsResult {
  readonly standin: true;
  readonly toyCards: number;
}

export function buildStandinAssets(distDir: string): StandinAssetsResult;
