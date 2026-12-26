// SPDX-License-Identifier: Apache-2.0
// Isolated zero-API Web Worker for validating untrusted Game Pack v1 payloads.
// Has zero access to chrome.*, DOM, or IndexedDB and makes zero network requests.

import { type ParseWorkerRequest, validateUntrustedPackPayload } from "./parse-worker-core.js";

self.onmessage = (event: MessageEvent<ParseWorkerRequest>) => {
  void validateUntrustedPackPayload(event.data).then(
    (response) => {
      self.postMessage(response);
    },
    (error: unknown) => {
      self.postMessage({
        id: event.data?.id ?? 0,
        ok: false,
        issues: [{ code: "INVALID_SCHEMA", path: "worker", message: `parse worker threw: ${String(error)}` }],
      });
    },
  );
};
