// SPDX-License-Identifier: Apache-2.0
// Ephemeral parse-worker client with a hard 15 s watchdog timeout.
// Spawns a fresh isolated Web Worker per untrusted pack validation and terminates it immediately
// on completion, error, or timeout.

import type { PackBankEntry, PackIssue, PackManifestV1, PackMode } from "@tabletopcv/pack";

import { PARSE_WORKER_TIMEOUT_MS } from "./constants.js";
import type { ParseWorkerRequest, ParseWorkerResponse } from "./parse-worker-core.js";

export interface WorkerFactory {
  create(): {
    postMessage(message: ParseWorkerRequest, transfer?: Transferable[]): void;
    terminate(): void;
    onmessage: ((event: MessageEvent<ParseWorkerResponse>) => void) | null;
    onerror: ((event: ErrorEvent) => void) | null;
  };
}

export interface ParsePackInput {
  readonly expectedMode: PackMode;
  readonly manifestBytes: Uint8Array;
  readonly catalogBytes: Uint8Array;
  readonly bankBytes: Uint8Array;
  readonly spatialBytes: Uint8Array | null;
}

export type ParsePackResult =
  | { readonly ok: true; readonly manifest: PackManifestV1; readonly bank: PackBankEntry; readonly cardCount: number }
  | { readonly ok: false; readonly issues: readonly PackIssue[] };

let nextReqId = 1;

function copyToBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

/**
 * Validate an untrusted pack inside a fresh zero-API Web Worker, terminating it on completion
 * or if `timeoutMs` (default 15 s) elapses. Copies input bytes into transferable ArrayBuffers so
 * the caller retains its own bytes for atomic IndexedDB staging upon success.
 */
export function parsePackInIsolatedWorker(
  input: ParsePackInput,
  opts: {
    workerUrl?: string;
    timeoutMs?: number;
    workerFactory?: WorkerFactory;
  } = {},
): Promise<ParsePackResult> {
  const timeoutMs = opts.timeoutMs ?? PARSE_WORKER_TIMEOUT_MS;
  const reqId = nextReqId++;
  const factory: WorkerFactory = opts.workerFactory ?? {
    create: () => {
      const url = opts.workerUrl ?? chrome.runtime.getURL("parse-worker.js");
      return new Worker(url, { type: "module" });
    },
  };

  return new Promise<ParsePackResult>((resolve) => {
    let settled = false;
    let worker: ReturnType<WorkerFactory["create"]> | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const finish = (result: ParsePackResult): void => {
      if (settled) return;
      settled = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      if (worker) {
        worker.onmessage = null;
        worker.onerror = null;
        try {
          worker.terminate();
        } catch {
          // ignore
        }
        worker = null;
      }
      resolve(result);
    };

    try {
      worker = factory.create();
    } catch (error) {
      finish({
        ok: false,
        issues: [{ code: "INVALID_SCHEMA", path: "worker", message: `could not start parse worker: ${String(error)}` }],
      });
      return;
    }

    timer = setTimeout(() => {
      finish({
        ok: false,
        issues: [{ code: "ALLOCATION_BOMB", path: "worker", message: `pack validation timed out after ${timeoutMs} ms` }],
      });
    }, timeoutMs);

    worker.onerror = (event) => {
      finish({
        ok: false,
        issues: [{ code: "INVALID_SCHEMA", path: "worker", message: `parse worker error: ${event.message || "unknown error"}` }],
      });
    };

    worker.onmessage = (event) => {
      const data = event.data;
      if (!data || data.id !== reqId) return;
      if (data.ok) {
        finish({ ok: true, manifest: data.manifest, bank: data.bank, cardCount: data.cardCount });
      } else {
        finish({ ok: false, issues: data.issues });
      }
    };

    try {
      const manifestBuf = copyToBuffer(input.manifestBytes);
      const catalogBuf = copyToBuffer(input.catalogBytes);
      const bankBuf = copyToBuffer(input.bankBytes);
      const spatialBuf = input.spatialBytes ? copyToBuffer(input.spatialBytes) : null;
      const transfers: Transferable[] = [manifestBuf, catalogBuf, bankBuf];
      if (spatialBuf) transfers.push(spatialBuf);

      worker.postMessage(
        {
          id: reqId,
          expectedMode: input.expectedMode,
          manifestBytes: manifestBuf,
          catalogBytes: catalogBuf,
          bankBytes: bankBuf,
          spatialBytes: spatialBuf,
        },
        transfers,
      );
    } catch (error) {
      finish({
        ok: false,
        issues: [{ code: "INVALID_SCHEMA", path: "worker", message: `parse worker postMessage failed: ${String(error)}` }],
      });
    }
  });
}
