// SPDX-License-Identifier: Apache-2.0
// Recovering the vision runtime after a lost WebGPU device (`chrome://gpucrash` or hung run()).
// On a lost GPU device, ONNX Runtime's `session.run()` inside the worker can hang indefinitely.
// After RECOVERY_FAILURE_LIMIT consecutive failures/timeouts, the content realm tears down the
// compute iframe and recreates it with `?exclude=webgpu`, which routes to the bundled Nano CPU
// WASM fallback detector.

import type { ExecutionProvider } from "@tabletopcv/providers";

export const ALL_EXECUTION_PROVIDERS: readonly ExecutionProvider[] = ["webgpu", "wasm"];
export const RECOVERY_FAILURE_LIMIT = 3;
export const EXCLUDE_PARAM = "exclude";

export function parseExcludedProviders(search: string | undefined): ExecutionProvider[] {
  const raw = new RegExp(`[?&]${EXCLUDE_PARAM}=([^&#]*)`).exec(search ?? "")?.[1];
  if (!raw) return [];
  const named = new Set(raw.split(/,|%2C/i));
  return ALL_EXECUTION_PROVIDERS.filter((ep) => named.has(ep));
}

export function excludeQuery(excluded: readonly ExecutionProvider[]): string {
  const eps = ALL_EXECUTION_PROVIDERS.filter((ep) => excluded.includes(ep));
  return eps.length === 0 ? "" : `${EXCLUDE_PARAM}=${eps.join(",")}`;
}

export interface FailedRuntime {
  readonly executionProviders: readonly ExecutionProvider[] | null;
  readonly inUse: readonly ExecutionProvider[];
  readonly hasFallbackTier?: boolean;
}

export type RecoveryPlan =
  | { readonly kind: "recreate"; readonly exclude: ExecutionProvider[]; readonly from: ExecutionProvider[]; readonly to: ExecutionProvider[] }
  | { readonly kind: "give-up"; readonly reason: string; readonly from: ExecutionProvider[] };

export function planRecovery(failed: FailedRuntime, excluded: readonly ExecutionProvider[]): RecoveryPlan {
  const eps = (failed.executionProviders ?? ALL_EXECUTION_PROVIDERS).filter((ep) => !excluded.includes(ep));
  const used = eps.filter((ep) => failed.inUse.includes(ep));
  const from = used.length > 0 ? used : eps.slice(0, 1);
  if (from.length === 0) return { kind: "give-up", reason: "no execution provider left", from: [] };
  const earliest = eps.indexOf(from[0]!);
  const dropped = eps.slice(0, earliest + 1);
  let to = eps.slice(earliest + 1);
  if (to.length === 0 && failed.hasFallbackTier === true && dropped.includes("webgpu") && !excluded.includes("wasm")) {
    to = ["wasm"];
  }
  if (to.length === 0) return { kind: "give-up", reason: `no execution provider left after ${from[0]}`, from };
  const exclude = ALL_EXECUTION_PROVIDERS.filter((ep) => excluded.includes(ep) || dropped.includes(ep));
  return { kind: "recreate", exclude, from, to };
}

/** Decide recovery action when the compute host reports a worker crash, GPU error, or watchdog timeout. */
export function decideRuntimeRecovery(
  backend: string | null,
  reason: string,
  excluded: readonly ExecutionProvider[],
): RecoveryPlan | { readonly kind: "ignore" } {
  const isGpuError =
    /webgpu|device.?lost|gpu.*lost|context.?lost|timed out|no available backend|createsession|adapter/i.test(reason);
  if (backend === "wasm" && !excluded.includes("webgpu")) {
    // Allow default single worker restart for non-GPU WASM crashes instead of excluding WebGPU needlessly.
    return { kind: "ignore" };
  }
  const inUse: ExecutionProvider[] =
    backend === "webgpu" || (backend === null && isGpuError && !excluded.includes("webgpu"))
      ? ["webgpu"]
      : ["wasm"];
  return planRecovery(
    { executionProviders: ["webgpu", "wasm"], inUse, hasFallbackTier: true },
    excluded,
  );
}

export interface PackRecoveryTracker {
  onFailure(packKey: string, backend: string | null, reason: string): RecoveryPlan | { readonly kind: "ignore" };
  shouldMount(packKey: string): boolean;
  excluded(): readonly ExecutionProvider[];
  resetFailed(): void;
}

/** Track excluded execution providers and suppress remount loops after terminal give-up on a pack. */
export function createPackRecoveryTracker(): PackRecoveryTracker {
  let excludedProviders: ExecutionProvider[] = [];
  let failedPackKey: string | null = null;

  return {
    onFailure(packKey, backend, reason) {
      const plan = decideRuntimeRecovery(backend, reason, excludedProviders);
      if (plan.kind === "recreate") {
        excludedProviders = plan.exclude;
      } else if (plan.kind === "give-up") {
        failedPackKey = packKey;
      }
      return plan;
    },
    shouldMount(packKey) {
      if (failedPackKey !== null && failedPackKey !== packKey) {
        failedPackKey = null;
      }
      return failedPackKey !== packKey;
    },
    excluded() {
      return excludedProviders;
    },
    resetFailed() {
      failedPackKey = null;
    },
  };
}
