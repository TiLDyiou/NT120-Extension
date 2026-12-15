import { DEFAULT_SETTINGS, loadSettings } from '../shared/settings';
import type { ClassifyResponseMsg, ExtensionSettings, ModelMode } from '../shared/types';
import { facebookAdapter } from './adapters/facebook';
import type { SiteAdapter } from './adapters/types';
import { youtubeAdapter } from './adapters/youtube';
import {
  clearCommentSkeleton,
  clearOverlay,
  createOrGetOverlay,
  ensurePageBlurStyles,
  markCommentDone,
  renderOverlayError,
  renderOverlayResult,
  showCommentSkeleton,
  type CommentOverlayState,
} from './overlay';

const ADAPTERS: SiteAdapter[] = [youtubeAdapter, facebookAdapter];
const COMMENT_CONTAINER_SELECTOR = 'div[role="article"], ytd-comment-view-model, ytd-comment-renderer';
const ACTIVE_ATTR = 'data-nt120-active';
const BLUR_STYLE_ID = 'nt120-global-blur-style';
const NON_TEXT_RELEASE_MS = 120;

function isMessengerRoute(): boolean {
  try {
    const path = window.location.pathname.toLowerCase();
    return path === '/messages' || path.startsWith('/messages/') || path.startsWith('/e2ee/');
  } catch {
    return false;
  }
}

function syncActiveAttr(enabled: boolean): void {
  const root = document.documentElement;
  if (!root) return;
  if (enabled && !isMessengerRoute()) {
    root.setAttribute(ACTIVE_ATTR, '1');
  } else {
    root.removeAttribute(ACTIVE_ATTR);
  }
}

interface TrackedComment {
  rootEl: HTMLElement;
  text: string;
  overlay: CommentOverlayState;
  replyToggleEl?: HTMLElement | null;
  classifiedModel?: ModelMode;
  lastAttemptFailedModel?: ModelMode;
  everClassified?: boolean;
  inflight?: boolean;
  skeletonActive?: boolean;
  skeletonTimer?: number;
}

function activeAdapter(): SiteAdapter | null {
  const url = new URL(window.location.href);
  return ADAPTERS.find((a) => a.matches(url)) ?? null;
}

function safetyTimeoutMs(model: ModelMode): number {
  if (model === 'tfidf_local') return 1500;
  if (model === 'bamibert') return 5000;
  return 2500;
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
  let settingsLoaded = false;
  let lastPathname = window.location.pathname;

  ensurePageBlurStyles();
  syncActiveAttr(true);

  const tracked = new Map<HTMLElement, TrackedComment>();
  const nonTextTimers = new Map<HTMLElement, number>();
  const nonTextReleased = new WeakSet<HTMLElement>();
  let activeBatches = 0;
  let flushTimer: number | null = null;

  function isActiveForPage(): boolean {
    return currentSettings.enabled && !isMessengerRoute();
  }

  function cancelNonTextRelease(el: HTMLElement): void {
    const timer = nonTextTimers.get(el);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      nonTextTimers.delete(el);
    }
    nonTextReleased.delete(el);
  }

  function cancelAllNonTextReleases(): void {
    for (const timer of nonTextTimers.values()) {
      window.clearTimeout(timer);
    }
    nonTextTimers.clear();
  }

  function stopSkeleton(item: TrackedComment): void {
    if (item.skeletonTimer !== undefined) {
      window.clearTimeout(item.skeletonTimer);
      item.skeletonTimer = undefined;
    }
    if (item.skeletonActive) {
      clearCommentSkeleton(item.rootEl, item.replyToggleEl);
      item.skeletonActive = false;
    }
  }

  function stopAllSkeletons(): void {
    for (const item of tracked.values()) {
      stopSkeleton(item);
    }
  }

  function startSkeleton(item: TrackedComment): void {
    if (!isActiveForPage() || item.everClassified || item.skeletonActive) return;
    showCommentSkeleton(item.rootEl, item.replyToggleEl);
    item.skeletonActive = true;
    item.skeletonTimer = window.setTimeout(() => {
      item.skeletonTimer = undefined;
      stopSkeleton(item);
    }, safetyTimeoutMs(currentSettings.model));
  }

  function scheduleNonTextRelease(el: HTMLElement): void {
    if (
      !isActiveForPage() ||
      tracked.has(el) ||
      nonTextTimers.has(el) ||
      nonTextReleased.has(el) ||
      el.hasAttribute('data-nt120-done')
    ) {
      return;
    }
    const timer = window.setTimeout(() => {
      nonTextTimers.delete(el);
      if (!el.isConnected || tracked.has(el) || !isActiveForPage()) return;
      if (!registerRoot(el)) {
        nonTextReleased.add(el);
        markCommentDone(el);
      }
    }, NON_TEXT_RELEASE_MS);
    nonTextTimers.set(el, timer);
  }

  const io = new IntersectionObserver(
    (entries) => {
      if (!settingsLoaded || !isActiveForPage()) return;
      let sawWork = false;
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const item = tracked.get(entry.target as HTMLElement);
        if (!item || item.inflight) continue;
        if (item.classifiedModel === currentSettings.model && item.overlay.lastResult) continue;
        if (item.lastAttemptFailedModel === currentSettings.model) continue;
        if (!item.everClassified) {
          startSkeleton(item);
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
          stopSkeleton(item);
        }
        stopAllSkeletons();
        return;
      }

      if (!settingsLoaded || !isActiveForPage() || currentSettings.model !== reqModel) {
        for (const item of valid) {
          item.inflight = false;
          if (!currentSettings.enabled) {
            stopSkeleton(item);
          }
        }
        recheckVisible();
        return;
      }

      if (!response.ok) {
        for (const item of valid) {
          item.inflight = false;
          item.lastAttemptFailedModel = reqModel;
          renderOverlayError(item.overlay, reqModel, response.message);
          stopSkeleton(item);
        }
        stopAllSkeletons();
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
        stopSkeleton(item);
      }
    } catch {
      for (const item of valid) {
        item.inflight = false;
        item.lastAttemptFailedModel = reqModel;
        stopSkeleton(item);
      }
      stopAllSkeletons();
    } finally {
      activeBatches = Math.max(0, activeBatches - 1);
      if (batchSucceeded && settingsLoaded && isActiveForPage()) {
        scheduleClassifyFlush(0);
      }
    }
  }

  function flushClassifyQueue(): void {
    if (!settingsLoaded || !isActiveForPage()) return;

    for (const [rootEl, item] of tracked) {
      if (!rootEl.isConnected) {
        stopSkeleton(item);
        io.unobserve(rootEl);
        tracked.delete(rootEl);
      }
    }

    const maxConcurrent = currentSettings.model === 'bamibert' ? 1 : 2;
    if (activeBatches >= maxConcurrent) return;

    const vh = window.innerHeight || 800;
    const isBamibert = currentSettings.model === 'bamibert';

    // Single read pass for layout coordinates before dispatching batches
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
        if (!item.everClassified) {
          startSkeleton(item);
        }
      }
      void classifyItems(batch);
    }
  }

  function registerRoot(rootEl: HTMLElement): boolean {
    if (!isActiveForPage()) return false;
    const extracted = adapter!.extractComment(rootEl);
    if (!extracted) return false;

    cancelNonTextRelease(rootEl);

    const prev = tracked.get(rootEl);
    if (prev) {
      if (extracted.replyToggleEl && prev.replyToggleEl !== extracted.replyToggleEl) {
        prev.replyToggleEl = extracted.replyToggleEl;
        if (prev.skeletonActive) {
          showCommentSkeleton(prev.rootEl, prev.replyToggleEl);
        }
      }
      if (prev.text !== extracted.text) {
        prev.text = extracted.text;
        prev.classifiedModel = undefined;
        prev.lastAttemptFailedModel = undefined;
        prev.everClassified = false;
        prev.overlay.revealedByUser = false;
        startSkeleton(prev);
        return true;
      }
      return false;
    }

    const overlay = createOrGetOverlay(extracted.anchorEl, extracted.blurEl);
    const item: TrackedComment = {
      rootEl,
      text: extracted.text,
      overlay,
      replyToggleEl: extracted.replyToggleEl,
    };
    tracked.set(rootEl, item);
    startSkeleton(item);
    io.observe(rootEl);
    return true;
  }

  function tryHandleCandidateRoot(rootEl: HTMLElement): boolean {
    if (!rootEl.isConnected) return false;
    if (registerRoot(rootEl)) {
      return true;
    }
    if (isActiveForPage() && !tracked.has(rootEl) && rootEl.matches(COMMENT_CONTAINER_SELECTOR)) {
      scheduleNonTextRelease(rootEl);
    }
    return false;
  }

  function scanContainer(container: ParentNode): boolean {
    let found = false;
    for (const rootEl of adapter!.findCommentRoots(container)) {
      if (tryHandleCandidateRoot(rootEl)) {
        found = true;
      }
    }
    return found;
  }

  function recheckVisible(): void {
    const active = isActiveForPage();
    for (const [rootEl, item] of tracked) {
      if (!rootEl.isConnected) {
        stopSkeleton(item);
        io.unobserve(rootEl);
        tracked.delete(rootEl);
        continue;
      }
      if (!active) {
        stopSkeleton(item);
        clearOverlay(item.overlay);
        continue;
      }
      if (item.classifiedModel === currentSettings.model && item.overlay.lastResult) {
        renderOverlayResult(item.overlay, item.overlay.lastResult, currentSettings.model, currentSettings);
        stopSkeleton(item);
      }
    }
    if (settingsLoaded && active) {
      scanContainer(document);
      scheduleClassifyFlush(0);
    }
  }

  function handleRouteChange(): void {
    const pathname = window.location.pathname;
    if (pathname === lastPathname) return;
    lastPathname = pathname;
    const active = isActiveForPage();
    syncActiveAttr(currentSettings.enabled);
    if (!active) {
      cancelAllNonTextReleases();
      stopAllSkeletons();
    } else if (settingsLoaded) {
      scanContainer(document);
      scheduleClassifyFlush(currentSettings.model === 'tfidf_local' ? 0 : 12);
    }
  }

  const mo = new MutationObserver((mutations) => {
    handleRouteChange();
    if (!isActiveForPage()) return;
    ensurePageBlurStyles();

    const candidateRoots = new Set<HTMLElement>();
    for (const m of mutations) {
      for (const added of m.addedNodes) {
        if (added.nodeType === Node.TEXT_NODE) {
          const host = m.target instanceof HTMLElement ? m.target : added.parentElement;
          const container = host?.closest<HTMLElement>(COMMENT_CONTAINER_SELECTOR);
          if (container && container.isConnected) {
            candidateRoots.add(container);
          }
          continue;
        }
        if (!(added instanceof HTMLElement)) continue;
        if (
          added.id === BLUR_STYLE_ID ||
          added.hasAttribute('data-nt120-host') ||
          added.hasAttribute('data-nt120-skel') ||
          added.hasAttribute('data-nt120-tip-portal') ||
          !added.isConnected
        ) {
          continue;
        }
        if (added.matches(COMMENT_CONTAINER_SELECTOR)) {
          candidateRoots.add(added);
        }
        const ancestor = added.parentElement?.closest<HTMLElement>(COMMENT_CONTAINER_SELECTOR);
        if (ancestor && ancestor.isConnected) {
          candidateRoots.add(ancestor);
        }
        if (added.firstElementChild !== null) {
          for (const rootEl of adapter.findCommentRoots(added)) {
            candidateRoots.add(rootEl);
          }
        }
      }
    }

    let foundNew = false;
    for (const rootEl of candidateRoots) {
      if (tryHandleCandidateRoot(rootEl)) {
        foundNew = true;
      }
    }
    if (foundNew && settingsLoaded) {
      scheduleClassifyFlush(currentSettings.model === 'tfidf_local' ? 0 : 12);
    }
  });

  if (document.documentElement) {
    mo.observe(document.documentElement, { childList: true, subtree: true });
  }

  chrome.runtime.onMessage.addListener((msg: { type?: string; settings?: ExtensionSettings; modelChanged?: boolean }) => {
    if (msg.type === 'SETTINGS_UPDATED' && msg.settings) {
      settingsLoaded = true;
      currentSettings = msg.settings;
      syncActiveAttr(currentSettings.enabled);
      if (!isActiveForPage()) {
        cancelAllNonTextReleases();
      }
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

  window.addEventListener('popstate', handleRouteChange);

  window.addEventListener('yt-navigate-finish', () => {
    handleRouteChange();
    if (!settingsLoaded || !isActiveForPage()) return;
    scanContainer(document);
    scheduleClassifyFlush(currentSettings.model === 'tfidf_local' ? 0 : 12);
  });

  void loadSettings().then((settings) => {
    settingsLoaded = true;
    currentSettings = settings;
    syncActiveAttr(currentSettings.enabled);
    if (!isActiveForPage()) {
      cancelAllNonTextReleases();
      stopAllSkeletons();
      return;
    }
    scanContainer(document);
    scheduleClassifyFlush(0);
  });
}

startContentScript();
