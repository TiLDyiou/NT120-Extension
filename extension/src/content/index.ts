import { DEFAULT_SETTINGS, loadSettings } from '../shared/settings';
import type { ClassifyResponseMsg, ExtensionSettings, ModelMode } from '../shared/types';
import { facebookAdapter } from './adapters/facebook';
import type { SiteAdapter } from './adapters/types';
import { youtubeAdapter } from './adapters/youtube';
import {
  clearOverlay,
  createOrGetOverlay,
  renderOverlayError,
  renderOverlayLoading,
  renderOverlayResult,
  type CommentOverlayState,
} from './overlay';

const ADAPTERS: SiteAdapter[] = [youtubeAdapter, facebookAdapter];
const COMMENT_CONTAINER_SELECTOR = 'div[role="article"], ytd-comment-view-model, ytd-comment-renderer';

interface TrackedComment {
  rootEl: HTMLElement;
  text: string;
  overlay: CommentOverlayState;
  classifiedModel?: ModelMode;
  lastAttemptFailedModel?: ModelMode;
  everClassified?: boolean;
  inflight?: boolean;
}

function activeAdapter(): SiteAdapter | null {
  const url = new URL(window.location.href);
  return ADAPTERS.find((a) => a.matches(url)) ?? null;
}

function computePriority(rect: DOMRect, vh: number): number {
  if (rect.bottom >= 0 && rect.top <= vh) return 0;
  if (rect.top > vh) return rect.top - vh;
  return Math.abs(rect.bottom) + 10_000;
}

function startContentScript(): void {
  const adapter = activeAdapter();
  if (!adapter) return;

  let currentSettings: ExtensionSettings = { ...DEFAULT_SETTINGS };
  const tracked = new Map<HTMLElement, TrackedComment>();
  const pendingMutationNodes = new Set<HTMLElement>();
  let activeBatches = 0;
  let flushTimer: number | null = null;
  let mutTimerId: number | null = null;

  const io = new IntersectionObserver(
    (entries) => {
      if (!currentSettings.enabled) return;
      let sawWork = false;
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const item = tracked.get(entry.target as HTMLElement);
        if (!item || item.inflight) continue;
        if (item.classifiedModel === currentSettings.model && item.overlay.lastResult) continue;
        if (item.lastAttemptFailedModel === currentSettings.model) continue;
        if (!item.everClassified && !item.overlay.lastResult) {
          renderOverlayLoading(item.overlay, currentSettings.model, currentSettings);
        }
        sawWork = true;
      }
      if (sawWork) {
        scheduleClassifyFlush(10);
      }
    },
    { rootMargin: '1600px 0px' },
  );

  function scheduleClassifyFlush(delayMs = 16): void {
    if (flushTimer !== null) {
      if (delayMs === 0) {
        window.clearTimeout(flushTimer);
        flushTimer = null;
      } else {
        return;
      }
    }
    flushTimer = window.setTimeout(() => {
      flushTimer = null;
      flushClassifyQueue();
    }, delayMs);
  }

  async function classifyItems(items: TrackedComment[]): Promise<void> {
    const reqModel = currentSettings.model;
    const valid = items.filter((item) => {
      item.inflight = true;
      return true;
    });
    if (valid.length === 0) return;

    activeBatches += 1;
    let batchSucceeded = false;

    try {
      const response = (await chrome.runtime.sendMessage({
        type: 'CLASSIFY_COMMENTS',
        texts: valid.map((x) => x.text),
        requestModel: reqModel,
      })) as ClassifyResponseMsg | undefined;

      if (!response) {
        for (const item of valid) {
          item.inflight = false;
          item.lastAttemptFailedModel = reqModel;
          if (!item.overlay.lastResult && !item.overlay.lastError) {
            clearOverlay(item.overlay);
          }
        }
        return;
      }

      if (!currentSettings.enabled || currentSettings.model !== reqModel) {
        for (const item of valid) {
          item.inflight = false;
        }
        recheckVisible();
        return;
      }

      if (!response.ok) {
        for (const item of valid) {
          item.inflight = false;
          item.lastAttemptFailedModel = reqModel;
          renderOverlayError(item.overlay, reqModel, response.message);
        }
        return;
      }

      batchSucceeded = true;
      for (let i = 0; i < valid.length; i++) {
        const item = valid[i];
        item.inflight = false;
        item.classifiedModel = response.model;
        item.lastAttemptFailedModel = undefined;
        item.everClassified = true;
        const res = response.results[i];
        if (res) {
          renderOverlayResult(item.overlay, res, response.model, currentSettings);
        }
      }
    } catch {
      for (const item of valid) {
        item.inflight = false;
        item.lastAttemptFailedModel = reqModel;
        if (!item.overlay.lastResult && !item.overlay.lastError) {
          clearOverlay(item.overlay);
        }
      }
    } finally {
      activeBatches = Math.max(0, activeBatches - 1);
      if (batchSucceeded && currentSettings.enabled) {
        scheduleClassifyFlush(0);
      }
    }
  }

  function flushClassifyQueue(): void {
    if (!currentSettings.enabled) return;

    for (const [rootEl] of tracked) {
      if (!rootEl.isConnected) {
        io.unobserve(rootEl);
        tracked.delete(rootEl);
      }
    }

    const maxConcurrent = currentSettings.model === 'bamibert' ? 1 : 2;
    if (activeBatches >= maxConcurrent) return;

    const vh = window.innerHeight || 800;
    const isBamibert = currentSettings.model === 'bamibert';

    // Single read pass for layout coordinates before writing loading skeletons
    const scored: Array<{ item: TrackedComment; priority: number }> = [];
    for (const item of tracked.values()) {
      if (item.inflight) continue;
      if (item.classifiedModel === currentSettings.model && item.overlay.lastResult) continue;
      if (item.lastAttemptFailedModel === currentSettings.model) continue;

      const rect = item.rootEl.getBoundingClientRect();
      if (isBamibert && (rect.bottom < -1600 || rect.top > vh + 1600)) {
        continue;
      }
      scored.push({ item, priority: computePriority(rect, vh) });
    }
    if (scored.length === 0) return;

    scored.sort((a, b) => a.priority - b.priority);

    const batchSize = isBamibert ? 4 : 32;
    let offset = 0;
    while (activeBatches < maxConcurrent && offset < scored.length) {
      const batch = scored.slice(offset, offset + batchSize).map((x) => x.item);
      offset += batch.length;
      for (const item of batch) {
        if (!item.everClassified && !item.overlay.lastResult) {
          renderOverlayLoading(item.overlay, currentSettings.model, currentSettings);
        }
      }
      void classifyItems(batch);
    }
  }

  function registerRoot(rootEl: HTMLElement): boolean {
    const extracted = adapter!.extractComment(rootEl);
    if (!extracted) return false;

    const prev = tracked.get(rootEl);
    if (prev) {
      if (prev.text !== extracted.text) {
        prev.text = extracted.text;
        prev.classifiedModel = undefined;
        prev.lastAttemptFailedModel = undefined;
        prev.everClassified = false;
        prev.overlay.revealedByUser = false;
        if (currentSettings.enabled && currentSettings.model !== 'bamibert') {
          renderOverlayLoading(prev.overlay, currentSettings.model, currentSettings);
        }
        return true;
      }
      return false;
    }

    const overlay = createOrGetOverlay(extracted.anchorEl, extracted.blurEl);
    const item: TrackedComment = {
      rootEl,
      text: extracted.text,
      overlay,
    };
    tracked.set(rootEl, item);
    if (currentSettings.enabled && currentSettings.model !== 'bamibert') {
      renderOverlayLoading(item.overlay, currentSettings.model, currentSettings);
    }
    io.observe(rootEl);
    return true;
  }

  function scanContainer(container: ParentNode): boolean {
    let found = false;
    for (const rootEl of adapter!.findCommentRoots(container)) {
      if (registerRoot(rootEl)) {
        found = true;
      }
    }
    return found;
  }

  function drainMutations(): void {
    mutTimerId = null;
    if (!currentSettings.enabled) {
      pendingMutationNodes.clear();
      return;
    }
    const nodes = Array.from(pendingMutationNodes);
    pendingMutationNodes.clear();

    let foundNew = false;
    for (const added of nodes) {
      if (!added.isConnected) continue;
      if (registerRoot(added)) {
        foundNew = true;
      }
      const ancestor = added.parentElement?.closest<HTMLElement>(COMMENT_CONTAINER_SELECTOR);
      if (ancestor && registerRoot(ancestor)) {
        foundNew = true;
      }
      if (scanContainer(added)) {
        foundNew = true;
      }
    }
    if (foundNew) {
      scheduleClassifyFlush(0);
    }
  }

  function scheduleMutationDrain(): void {
    if (mutTimerId !== null) return;
    mutTimerId = window.setTimeout(drainMutations, 16);
  }

  function recheckVisible(): void {
    for (const [rootEl, item] of tracked) {
      if (!rootEl.isConnected) {
        io.unobserve(rootEl);
        tracked.delete(rootEl);
        continue;
      }
      if (!currentSettings.enabled) {
        clearOverlay(item.overlay);
        continue;
      }
      if (item.classifiedModel === currentSettings.model && item.overlay.lastResult) {
        renderOverlayResult(item.overlay, item.overlay.lastResult, currentSettings.model, currentSettings);
      }
    }
    if (currentSettings.enabled) {
      scanContainer(document);
      scheduleClassifyFlush(0);
    }
  }

  const mo = new MutationObserver((mutations) => {
    if (!currentSettings.enabled) return;
    for (const m of mutations) {
      for (const added of m.addedNodes) {
        if (!(added instanceof HTMLElement)) continue;
        if (added.hasAttribute('data-nt120-host') || added.hasAttribute('data-nt120-tip-portal')) {
          continue;
        }
        pendingMutationNodes.add(added);
        scheduleMutationDrain();
      }
    }
  });

  chrome.runtime.onMessage.addListener((msg: { type?: string; settings?: ExtensionSettings; modelChanged?: boolean }) => {
    if (msg.type === 'SETTINGS_UPDATED' && msg.settings) {
      currentSettings = msg.settings;
      for (const item of tracked.values()) {
        item.lastAttemptFailedModel = undefined;
        if (msg.modelChanged) {
          item.classifiedModel = undefined;
          item.overlay.lastResult = undefined;
          item.overlay.revealedByUser = false;
        }
      }
      recheckVisible();
    }
  });

  window.addEventListener('yt-navigate-finish', () => {
    if (!currentSettings.enabled) return;
    scanContainer(document);
    scheduleClassifyFlush(16);
  });

  void loadSettings().then((settings) => {
    currentSettings = settings;
    mo.observe(document.body ?? document.documentElement, { childList: true, subtree: true });
    if (currentSettings.enabled) {
      scanContainer(document);
      scheduleClassifyFlush(0);
    }
  });
}

startContentScript();
