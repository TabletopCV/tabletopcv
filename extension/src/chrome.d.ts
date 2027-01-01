// SPDX-License-Identifier: Apache-2.0
// Minimal Chrome MV3 API surface used by TabletopCV Mode A v0.1.

declare const __STORE_BUILD__: boolean;

declare namespace chrome {
  namespace runtime {
    const id: string;
    interface MessageSender {
      readonly id?: string;
      readonly url?: string;
      readonly origin?: string;
      readonly tab?: { readonly id?: number; readonly url?: string };
    }
    interface ExtensionContext {
      readonly contextType?: string;
      readonly documentUrl?: string;
      readonly tabId?: number;
      readonly windowId?: number;
    }
    function getURL(path: string): string;
    function getManifest(): { readonly version: string; readonly name: string };
    const getContexts:
      | ((filter: { contextTypes?: string[]; documentUrls?: string[] }) => Promise<ExtensionContext[]>)
      | undefined;
    function sendMessage<T = unknown>(message: unknown): Promise<T>;
    const onInstalled: {
      addListener(fn: (details: { reason: string }) => void): void;
    };
    const onMessage: {
      addListener(fn: (message: unknown, sender: MessageSender, sendResponse: (res?: unknown) => void) => boolean | void): void;
      removeListener(fn: (message: unknown, sender: MessageSender, sendResponse: (res?: unknown) => void) => boolean | void): void;
    };
    const onMessageExternal: {
      addListener(fn: (message: unknown, sender: MessageSender, sendResponse: (res?: unknown) => void) => boolean | void): void;
    };
  }

  namespace storage {
    interface StorageChange {
      oldValue?: unknown;
      newValue?: unknown;
    }
    interface StorageArea {
      get(keys?: string | string[] | Record<string, unknown> | null): Promise<Record<string, unknown>>;
      set(items: Record<string, unknown>): Promise<void>;
      remove(keys: string | string[]): Promise<void>;
    }
    const local: StorageArea;
    const session: StorageArea | undefined;
    const onChanged: {
      addListener(fn: (changes: Record<string, StorageChange>, areaName: string) => void): void;
      removeListener(fn: (changes: Record<string, StorageChange>, areaName: string) => void): void;
    };
  }

  namespace tabs {
    interface Tab {
      readonly id?: number;
      readonly url?: string;
      readonly active?: boolean;
      readonly windowId?: number;
      readonly status?: string;
    }
    function get(tabId: number): Promise<Tab>;
    function query(queryInfo: { active?: boolean; currentWindow?: boolean; url?: string | string[] }): Promise<Tab[]>;
    function create(createProperties: { url: string; active?: boolean }): Promise<Tab>;
    function update(tabId: number, updateProperties: { url?: string; active?: boolean }): Promise<Tab>;
    function sendMessage<T = unknown>(tabId: number, message: unknown): Promise<T>;
  }

  namespace windows {
    function update(windowId: number, updateInfo: { focused?: boolean }): Promise<unknown>;
  }
}
