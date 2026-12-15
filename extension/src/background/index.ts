import { loadSettings, saveSettings } from '../shared/settings';
import type {
  ClassifyResponseMsg,
  ConnectionState,
  ExtensionSettings,
  ExtensionStatusPayload,
  LocalModelState,
  ModelMode,
  RemoteModelKind,
  RuntimeRequest,
  ServerHealth,
} from '../shared/types';
import { TfidfEngine } from '../tfidf/engine';
import {
  deleteLocalTfidfBundle,
  downloadAndSaveTfidfBundle,
  getLocalModelMetaState,
  loadLocalTfidfBundle,
} from '../tfidf/storage';
import { checkServerHealth, classifyRemote } from './apiClient';
import { ClassifyBatcher } from './batcher';

let localEngine: TfidfEngine | null = null;
let localEnginePromise: Promise<TfidfEngine | null> | null = null;
let lastConnection: ConnectionState = 'checking';
let lastConnectionError: string | undefined;
let lastHealth: ServerHealth | undefined;
let downloadState: { downloading: boolean; progress: number; error?: string } = {
  downloading: false,
  progress: 0,
};

async function getLocalEngine(): Promise<TfidfEngine | null> {
  if (localEngine) return localEngine;
  if (!localEnginePromise) {
    localEnginePromise = loadLocalTfidfBundle()
      .then((bundle) => {
        if (!bundle) return null;
        localEngine = new TfidfEngine(bundle.meta, bundle.vocab, bundle.weights);
        return localEngine;
      })
      .finally(() => {
        localEnginePromise = null;
      });
  }
  return localEnginePromise;
}

const batcher = new ClassifyBatcher(async (model: ModelMode, texts: string[]) => {
  const settings = await loadSettings();
  if (model === 'tfidf_local') {
    const engine = await getLocalEngine();
    if (!engine) {
      return {
        ok: false,
        reason: 'local_model_missing',
        message: 'Chưa tải gói TF-IDF Local về máy',
      };
    }
    return { ok: true, results: engine.predictBatch(texts) };
  }

  const remoteKind: RemoteModelKind = model === 'tfidf_server' ? 'tfidf' : model;
  const outcome = await classifyRemote(settings.serverUrl, settings.apiKey, remoteKind, texts);
  if (outcome.ok) {
    lastConnection = 'online';
    lastConnectionError = undefined;
  } else {
    lastConnection =
      outcome.reason === 'unauthorized'
        ? 'unauthorized'
        : outcome.reason === 'unconfigured'
          ? 'unconfigured'
          : 'offline';
    lastConnectionError = outcome.message;
  }
  return outcome;
}, 15);

async function refreshHealth(settings: ExtensionSettings): Promise<void> {
  const outcome = await checkServerHealth(settings.serverUrl, settings.apiKey);
  lastConnection = outcome.connection;
  lastConnectionError = outcome.error;
  if (outcome.health) {
    lastHealth = outcome.health;
  }
}

async function buildStatusPayload(checkHealthNow: boolean): Promise<ExtensionStatusPayload> {
  const settings = await loadSettings();
  if (checkHealthNow) {
    await refreshHealth(settings);
  }
  const baseLocal = await getLocalModelMetaState();
  const localModel: LocalModelState = downloadState.downloading
    ? {
        ...baseLocal,
        downloading: true,
        progress: downloadState.progress,
        error: downloadState.error,
      }
    : {
        ...baseLocal,
        error: downloadState.error ?? baseLocal.error,
      };

  return {
    settings,
    connection: lastConnection,
    connectionError: lastConnectionError,
    health: lastHealth,
    localModel,
  };
}

async function broadcastToSocialTabs(message: unknown): Promise<void> {
  const tabs = await chrome.tabs.query({
    url: ['https://www.youtube.com/*', 'https://www.facebook.com/*'],
  });
  for (const tab of tabs) {
    if (tab.id !== undefined) {
      chrome.tabs.sendMessage(tab.id, message).catch(() => {
        // Tab may not have content script injected yet
      });
    }
  }
}

chrome.runtime.onMessage.addListener((msg: RuntimeRequest, _sender, sendResponse) => {
  void (async () => {
    try {
      switch (msg.type) {
        case 'CLASSIFY_COMMENTS': {
          const settings = await loadSettings();
          if (!settings.enabled) {
            sendResponse({
              ok: false,
              reason: 'disabled',
              message: 'Extension đang tạm tắt',
            } satisfies ClassifyResponseMsg);
            return;
          }
          const activeModel = msg.requestModel ?? settings.model;
          batcher.setNamespace(`${activeModel}|${settings.serverUrl}|${settings.apiKey}`);
          const out = await batcher.enqueueMany(activeModel, msg.texts);
          if (out.ok) {
            sendResponse({
              ok: true,
              model: activeModel,
              results: out.results,
            } satisfies ClassifyResponseMsg);
          } else {
            sendResponse({
              ok: false,
              reason: out.reason,
              message: out.message,
            } satisfies ClassifyResponseMsg);
          }
          return;
        }

        case 'GET_STATUS': {
          const payload = await buildStatusPayload(false);
          sendResponse(payload);
          return;
        }

        case 'CHECK_HEALTH': {
          const payload = await buildStatusPayload(true);
          sendResponse(payload);
          return;
        }

        case 'UPDATE_SETTINGS': {
          const prev = await loadSettings();
          const next = await saveSettings(msg.patch);
          if (
            prev.model !== next.model ||
            prev.serverUrl !== next.serverUrl ||
            prev.apiKey !== next.apiKey
          ) {
            batcher.clearCache();
            batcher.setNamespace(`${next.model}|${next.serverUrl}|${next.apiKey}`);
          }
          if (prev.serverUrl !== next.serverUrl || prev.apiKey !== next.apiKey) {
            await refreshHealth(next);
          }
          await broadcastToSocialTabs({
            type: 'SETTINGS_UPDATED',
            settings: next,
            modelChanged: prev.model !== next.model || prev.enabled !== next.enabled,
          });
          const payload = await buildStatusPayload(false);
          sendResponse(payload);
          return;
        }

        case 'DOWNLOAD_TFIDF': {
          const settings = await loadSettings();
          downloadState = { downloading: true, progress: 0 };
          try {
            const bundle = await downloadAndSaveTfidfBundle(
              settings.serverUrl,
              settings.apiKey,
              (pct) => {
                downloadState.progress = pct;
                chrome.runtime
                  .sendMessage({ type: 'DOWNLOAD_PROGRESS', progress: pct })
                  .catch(() => {});
              },
            );
            localEngine = new TfidfEngine(bundle.meta, bundle.vocab, bundle.weights);
            downloadState = { downloading: false, progress: 100 };
            if (settings.model === 'tfidf_local') {
              await broadcastToSocialTabs({
                type: 'SETTINGS_UPDATED',
                settings,
                modelChanged: true,
              });
            }
          } catch (err) {
            downloadState = {
              downloading: false,
              progress: 0,
              error: err instanceof Error ? err.message : 'Tải thất bại',
            };
          }
          sendResponse(await buildStatusPayload(false));
          return;
        }

        case 'DELETE_TFIDF': {
          await deleteLocalTfidfBundle();
          localEngine = null;
          downloadState = { downloading: false, progress: 0 };
          batcher.clearCache();
          const settings = await loadSettings();
          if (settings.model === 'tfidf_local') {
            await broadcastToSocialTabs({
              type: 'SETTINGS_UPDATED',
              settings,
              modelChanged: true,
            });
          }
          sendResponse(await buildStatusPayload(false));
          return;
        }
      }
    } catch (err) {
      sendResponse({
        ok: false,
        reason: 'server_error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
  })();

  return true; // keep channel open for async response
});
