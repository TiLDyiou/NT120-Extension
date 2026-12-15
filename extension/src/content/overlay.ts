import { MODEL_LABELS, SENTIMENT_META, TOXICITY_META } from '../shared/labels';
import { DEFAULT_APPEARANCE } from '../shared/settings';
import type { ClassifyResult, ExtensionSettings, ModelMode } from '../shared/types';
import { GLOBAL_BLUR_CSS, OVERLAY_TOKENS_CSS } from './tokens';

const HOST_ATTR = 'data-nt120-host';
const SKEL_HOST_ATTR = 'data-nt120-skel';
const DONE_ATTR = 'data-nt120-done';
const BLUR_STYLE_ID = 'nt120-global-blur-style';
const TIP_PORTAL_ATTR = 'data-nt120-tip-portal';
const TIP_OFFSET = 6;
const VIEWPORT_PAD = 8;

export function ensurePageBlurStyles(): void {
  if (document.getElementById(BLUR_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = BLUR_STYLE_ID;
  style.textContent = GLOBAL_BLUR_CSS;
  (document.head ?? document.documentElement).appendChild(style);
}

const SHADOW_CSS = `
${OVERLAY_TOKENS_CSS}
.wrap {
  --nt-sq-radius: 2px;
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: var(--nt-gap);
  padding: var(--nt-pad-y) var(--nt-pad-x);
  margin-left: var(--nt-gap);
  border-radius: var(--nt-radius-pill);
  vertical-align: middle;
  font-family: var(--nt-font-sans);
  line-height: 1;
  outline: none;
}
.wrap[data-size="sm"] {
  --nt-dot-size: 6px;
  --nt-bar-w: 11px;
  --nt-bar-h: 5px;
  --nt-bar-w-severe: 13px;
  --nt-sq-radius: 2px;
}
.wrap[data-size="lg"] {
  --nt-dot-size: 10px;
  --nt-bar-w: 18px;
  --nt-bar-h: 7px;
  --nt-bar-w-severe: 20px;
  --nt-sq-radius: 3px;
}
.wrap:focus-visible {
  box-shadow: 0 0 0 var(--nt-focus-w) var(--nt-focus-ring);
}
.sent-dot {
  display: inline-block;
  width: var(--nt-dot-size);
  height: var(--nt-dot-size);
  border-radius: var(--nt-radius-pill);
  border: var(--nt-border-w) solid var(--nt-ring-subtle);
  flex-shrink: 0;
}
.tox-bar {
  display: inline-block;
  width: var(--nt-bar-w);
  height: var(--nt-bar-h);
  border-radius: var(--nt-radius-pill);
  border: var(--nt-border-w) solid var(--nt-ring-subtle);
  flex-shrink: 0;
}
.tox-bar.severe {
  width: var(--nt-bar-w-severe);
  border-color: var(--nt-ring-strong);
}
.wrap[data-shape="dots"] .tox-bar {
  width: var(--nt-dot-size);
  height: var(--nt-dot-size);
  border-radius: var(--nt-radius-pill);
}
.wrap[data-shape="dots"] .tox-bar.severe {
  width: calc(var(--nt-dot-size) + 1px);
  height: calc(var(--nt-dot-size) + 1px);
}
.wrap[data-shape="squares"] .sent-dot {
  border-radius: var(--nt-sq-radius);
}
.wrap[data-shape="squares"] .tox-bar {
  width: var(--nt-dot-size);
  height: var(--nt-dot-size);
  border-radius: var(--nt-sq-radius);
}
.wrap[data-shape="squares"] .tox-bar.severe {
  width: calc(var(--nt-dot-size) + 1px);
  height: calc(var(--nt-dot-size) + 1px);
}
.err-dot {
  display: inline-block;
  width: var(--nt-dot-size);
  height: var(--nt-dot-size);
  border-radius: var(--nt-radius-pill);
  background: var(--nt-offline-dot);
  border: var(--nt-focus-w) solid var(--nt-offline-ring);
  box-sizing: border-box;
}
.eye-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: var(--nt-pad-y);
  border: none;
  background: transparent;
  color: var(--nt-sent-neu);
  border-radius: var(--nt-radius-pill);
  cursor: pointer;
  transition: background-color var(--nt-duration) ease;
}
.eye-btn:hover {
  background: var(--nt-btn-hover);
}
.eye-btn:focus-visible {
  outline: var(--nt-focus-w) solid var(--nt-focus-ring);
  outline-offset: var(--nt-border-w);
}
@media (prefers-reduced-motion: reduce) {
  .eye-btn {
    transition: none;
  }
}
`;

const COMMENT_SKEL_CSS = `
@keyframes nt120-skel-pulse {
  0%, 100% {
    opacity: 0.45;
  }
  50% {
    opacity: 1;
  }
}
.skel-card {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 6px 4px;
  width: 100%;
  height: 100%;
  box-sizing: border-box;
  overflow: hidden;
  animation: nt120-skel-pulse 1.2s ease-in-out infinite;
}
.skel-avatar {
  width: 32px;
  height: 32px;
  border-radius: 9999px;
  background: rgba(148, 163, 184, 0.24);
  flex-shrink: 0;
}
.skel-body {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding-top: 2px;
}
.skel-line {
  height: 11px;
  border-radius: 9999px;
  background: rgba(148, 163, 184, 0.24);
}
.skel-author {
  width: 112px;
}
.skel-text-1 {
  width: 88%;
  max-width: 420px;
}
.skel-text-2 {
  width: 62%;
  max-width: 300px;
}
.skel-meta {
  width: 92px;
  height: 10px;
  margin-top: 2px;
  border-radius: 9999px;
  background: rgba(148, 163, 184, 0.18);
}
@media (prefers-reduced-motion: reduce) {
  .skel-card {
    animation: none;
    opacity: 0.75;
  }
}
`;

const TIP_PORTAL_CSS = `
${OVERLAY_TOKENS_CSS}
.tip {
  position: fixed;
  inset: auto;
  margin: 0;
  z-index: 2147483647;
  min-width: var(--nt-tip-min-w);
  max-width: var(--nt-tip-max-w);
  padding: var(--nt-tip-pad-y) var(--nt-tip-pad-x);
  border-radius: var(--nt-radius-tip);
  border: var(--nt-border-w) solid var(--nt-tip-border);
  background: var(--nt-tip-bg);
  color: var(--nt-tip-fg);
  font-family: var(--nt-font-sans);
  font-size: var(--nt-text-xs);
  line-height: 1.4;
  font-variant-numeric: tabular-nums;
  box-shadow: var(--nt-shadow-tip);
  pointer-events: none;
  white-space: normal;
  box-sizing: border-box;
  overflow: visible;
  opacity: 0;
  transition: opacity var(--nt-duration) ease;
}
.tip::backdrop {
  display: none;
}
.tip.open {
  opacity: 1;
}
.tip-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--nt-tip-gap);
}
.tip-model {
  margin-top: var(--nt-tip-sep);
  padding-top: var(--nt-tip-sep);
  border-top: var(--nt-border-w) solid var(--nt-tip-border);
  color: var(--nt-tip-muted);
}
@media (prefers-reduced-motion: reduce) {
  .tip {
    transition: none;
  }
}
`;

interface TooltipPayload {
  rows: Array<{ label: string; value?: string }>;
  modelLabel: string;
}

interface TipPortalState {
  host: HTMLElement;
  tip: HTMLDivElement;
  supportsPopover: boolean;
}

let tipPortal: TipPortalState | null = null;
let activeTipAnchor: HTMLElement | null = null;
let portalListenersBound = false;

function ensureTipPortal(): TipPortalState {
  if (!portalListenersBound) {
    portalListenersBound = true;
    window.addEventListener('scroll', () => hideTooltip(), true);
    window.addEventListener('resize', () => hideTooltip());
  }

  if (tipPortal) {
    if (!tipPortal.host.isConnected) {
      document.documentElement.appendChild(tipPortal.host);
    }
    return tipPortal;
  }

  const existing = document.documentElement.querySelector<HTMLElement>(`div[${TIP_PORTAL_ATTR}="1"]`);
  if (existing && existing.shadowRoot) {
    const existingTip = existing.shadowRoot.querySelector<HTMLDivElement>('.tip');
    if (existingTip) {
      tipPortal = {
        host: existing,
        tip: existingTip,
        supportsPopover: typeof existingTip.showPopover === 'function',
      };
      return tipPortal;
    }
  }

  const host = document.createElement('div');
  host.setAttribute(TIP_PORTAL_ATTR, '1');
  host.style.cssText =
    'all: initial; position: fixed; top: 0; left: 0; width: 0; height: 0; pointer-events: none; z-index: 2147483647;';

  const shadow = host.attachShadow({ mode: 'open' });
  const styleEl = document.createElement('style');
  styleEl.textContent = TIP_PORTAL_CSS;
  shadow.appendChild(styleEl);

  const tip = document.createElement('div');
  tip.className = 'tip';
  tip.setAttribute('role', 'tooltip');
  const supportsPopover = typeof tip.showPopover === 'function';
  if (supportsPopover) {
    tip.setAttribute('popover', 'manual');
  } else {
    tip.style.display = 'none';
  }
  shadow.appendChild(tip);

  document.documentElement.appendChild(host);
  tipPortal = { host, tip, supportsPopover };
  return tipPortal;
}

function showTooltip(anchor: HTMLElement, payload: TooltipPayload): void {
  const { tip, supportsPopover } = ensureTipPortal();

  const children: HTMLElement[] = [];
  for (const row of payload.rows) {
    const rowEl = document.createElement('div');
    rowEl.className = 'tip-row';
    const labelEl = document.createElement('span');
    labelEl.textContent = row.label;
    rowEl.appendChild(labelEl);
    if (row.value !== undefined) {
      const valEl = document.createElement('span');
      valEl.textContent = row.value;
      rowEl.appendChild(valEl);
    }
    children.push(rowEl);
  }
  const modelEl = document.createElement('div');
  modelEl.className = 'tip-model';
  modelEl.textContent = payload.modelLabel;
  children.push(modelEl);
  tip.replaceChildren(...children);

  tip.style.top = '0px';
  tip.style.left = '0px';
  if (supportsPopover) {
    try {
      tip.showPopover();
    } catch {
      // Ignore InvalidStateError if already open
    }
  } else {
    tip.style.display = 'block';
  }

  const aRect = anchor.getBoundingClientRect();
  const tRect = tip.getBoundingClientRect();

  let top = aRect.top - tRect.height - TIP_OFFSET;
  if (top < VIEWPORT_PAD) {
    const below = aRect.bottom + TIP_OFFSET;
    if (below + tRect.height <= window.innerHeight - VIEWPORT_PAD) {
      top = below;
    } else {
      top = Math.max(VIEWPORT_PAD, window.innerHeight - tRect.height - VIEWPORT_PAD);
    }
  }

  const left = Math.max(
    VIEWPORT_PAD,
    Math.min(aRect.left, window.innerWidth - tRect.width - VIEWPORT_PAD),
  );

  tip.style.top = `${Math.round(top)}px`;
  tip.style.left = `${Math.round(left)}px`;
  tip.classList.add('open');
  activeTipAnchor = anchor;
}

function hideTooltip(onlyForAnchor?: HTMLElement): void {
  if (onlyForAnchor && activeTipAnchor !== onlyForAnchor) return;
  if (!tipPortal) {
    activeTipAnchor = null;
    return;
  }
  const { tip, supportsPopover } = tipPortal;
  tip.classList.remove('open');
  if (supportsPopover) {
    try {
      tip.hidePopover();
    } catch {
      // Ignore InvalidStateError if already closed
    }
  } else {
    tip.style.display = 'none';
  }
  activeTipAnchor = null;
}

export interface CommentOverlayState {
  host: HTMLElement;
  shadow: ShadowRoot;
  blurEl: HTMLElement;
  revealedByUser: boolean;
  lastResult?: ClassifyResult;
  lastModel?: ModelMode;
  lastSettings?: ExtensionSettings;
  lastError?: string;
  tipPayload?: TooltipPayload;
}

export function createOrGetOverlay(
  anchorEl: HTMLElement,
  blurEl: HTMLElement,
): CommentOverlayState {
  ensurePageBlurStyles();
  const existing = anchorEl.querySelector<HTMLElement>(`span[${HOST_ATTR}="1"]`);
  if (existing && (existing as unknown as { __nt120State?: CommentOverlayState }).__nt120State) {
    return (existing as unknown as { __nt120State: CommentOverlayState }).__nt120State;
  }

  const host = document.createElement('span');
  host.setAttribute(HOST_ATTR, '1');
  host.style.display = 'inline-flex';
  host.style.alignItems = 'center';
  host.style.verticalAlign = 'middle';

  const shadow = host.attachShadow({ mode: 'open' });
  const styleEl = document.createElement('style');
  styleEl.textContent = SHADOW_CSS;
  shadow.appendChild(styleEl);

  const wrap = document.createElement('span');
  wrap.className = 'wrap';
  wrap.tabIndex = 0;
  wrap.setAttribute('role', 'status');
  shadow.appendChild(wrap);

  anchorEl.appendChild(host);

  const state: CommentOverlayState = {
    host,
    shadow,
    blurEl,
    revealedByUser: false,
  };
  (host as unknown as { __nt120State: CommentOverlayState }).__nt120State = state;

  wrap.addEventListener('mouseenter', () => {
    if (state.tipPayload) showTooltip(wrap, state.tipPayload);
  });
  wrap.addEventListener('mouseleave', () => {
    hideTooltip(wrap);
  });
  wrap.addEventListener('focusin', () => {
    if (state.tipPayload) showTooltip(wrap, state.tipPayload);
  });
  wrap.addEventListener('focusout', (ev) => {
    if (!wrap.contains(ev.relatedTarget as Node | null)) {
      hideTooltip(wrap);
    }
  });

  // Allow clicking blurred comment text to reveal it cleanly
  blurEl.addEventListener(
    'click',
    (ev) => {
      if (blurEl.classList.contains('nt120-comment-blurred')) {
        ev.preventDefault();
        ev.stopPropagation();
        state.revealedByUser = true;
        if (state.lastResult && state.lastModel && state.lastSettings) {
          renderOverlayResult(state, state.lastResult, state.lastModel, state.lastSettings);
        } else {
          blurEl.classList.remove('nt120-comment-blurred');
          blurEl.removeAttribute('title');
        }
      }
    },
    true,
  );

  return state;
}

function makeSvgEye(isHidden: boolean): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('width', '12');
  svg.setAttribute('height', '12');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('aria-hidden', 'true');

  const path = document.createElementNS(ns, 'path');
  path.setAttribute(
    'd',
    isHidden
      ? 'M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24M1 1l22 22'
      : 'M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z',
  );
  svg.appendChild(path);

  if (!isHidden) {
    const circle = document.createElementNS(ns, 'circle');
    circle.setAttribute('cx', '12');
    circle.setAttribute('cy', '12');
    circle.setAttribute('r', '3');
    svg.appendChild(circle);
  }
  return svg;
}

export function clearOverlay(state: CommentOverlayState): void {
  state.tipPayload = undefined;
  const wrap = state.shadow.querySelector<HTMLElement>('.wrap');
  if (wrap) {
    hideTooltip(wrap);
    wrap.replaceChildren();
  }
  state.host.style.display = 'none';
  state.blurEl.classList.remove('nt120-comment-blurred');
  state.blurEl.removeAttribute('title');
}

export function markCommentDone(rootEl: HTMLElement): void {
  rootEl.setAttribute(DONE_ATTR, '1');
}

export function showCommentSkeleton(
  rootEl: HTMLElement,
  replyToggleEl?: HTMLElement | null,
): void {
  ensurePageBlurStyles();
  rootEl.removeAttribute(DONE_ATTR);
  rootEl.classList.add('nt120-comment-skeleton');

  const existingSkel = Array.from(rootEl.children).find(
    (c): c is HTMLElement => c instanceof HTMLElement && c.getAttribute(SKEL_HOST_ATTR) === '1',
  );
  if (!existingSkel) {
    const skelHost = document.createElement('div');
    skelHost.setAttribute(SKEL_HOST_ATTR, '1');
    skelHost.style.cssText = 'position: absolute; inset: 0; pointer-events: none; z-index: 10;';

    const shadow = skelHost.attachShadow({ mode: 'open' });
    const styleEl = document.createElement('style');
    styleEl.textContent = COMMENT_SKEL_CSS;

    const card = document.createElement('div');
    card.className = 'skel-card';
    card.setAttribute('aria-hidden', 'true');

    const avatar = document.createElement('div');
    avatar.className = 'skel-avatar';

    const body = document.createElement('div');
    body.className = 'skel-body';

    const author = document.createElement('div');
    author.className = 'skel-line skel-author';
    const text1 = document.createElement('div');
    text1.className = 'skel-line skel-text-1';
    const text2 = document.createElement('div');
    text2.className = 'skel-line skel-text-2';
    const meta = document.createElement('div');
    meta.className = 'skel-meta';

    body.append(author, text1, text2, meta);
    card.append(avatar, body);
    shadow.append(styleEl, card);
    rootEl.appendChild(skelHost);
  }

  if (replyToggleEl && !rootEl.contains(replyToggleEl)) {
    replyToggleEl.classList.add('nt120-reply-skeleton');
  }
}

export function clearCommentSkeleton(
  rootEl: HTMLElement,
  replyToggleEl?: HTMLElement | null,
): void {
  rootEl.setAttribute(DONE_ATTR, '1');
  rootEl.classList.remove('nt120-comment-skeleton');
  for (const child of Array.from(rootEl.children)) {
    if (child instanceof HTMLElement && child.getAttribute(SKEL_HOST_ATTR) === '1') {
      child.remove();
    }
  }
  if (replyToggleEl) {
    replyToggleEl.classList.remove('nt120-reply-skeleton');
  }
}

export function renderOverlayError(
  state: CommentOverlayState,
  model: ModelMode,
  message: string,
): void {
  state.lastError = message;
  state.blurEl.classList.remove('nt120-comment-blurred');
  const wrap = state.shadow.querySelector<HTMLElement>('.wrap');
  if (!wrap) return;
  state.host.style.display = 'inline-flex';
  wrap.replaceChildren();
  wrap.setAttribute('aria-label', `${MODEL_LABELS[model]}: ${message}`);

  const dot = document.createElement('span');
  dot.className = 'err-dot';
  wrap.appendChild(dot);

  state.tipPayload = {
    rows: [{ label: message }],
    modelLabel: `Model: ${MODEL_LABELS[model]}`,
  };
  if (activeTipAnchor === wrap) {
    showTooltip(wrap, state.tipPayload);
  }
}

export function renderOverlayResult(
  state: CommentOverlayState,
  result: ClassifyResult,
  model: ModelMode,
  settings: ExtensionSettings,
): void {
  state.lastResult = result;
  state.lastModel = model;
  state.lastSettings = settings;
  state.lastError = undefined;

  if (!settings.enabled) {
    clearOverlay(state);
    return;
  }

  const shouldBlur = settings.blurThreshold > 0 && result.toxicity >= settings.blurThreshold;
  if (shouldBlur && !state.revealedByUser) {
    state.blurEl.classList.add('nt120-comment-blurred');
    state.blurEl.setAttribute('title', 'Bình luận bị làm mờ do độc hại. Bấm để xem.');
  } else {
    state.blurEl.classList.remove('nt120-comment-blurred');
    state.blurEl.removeAttribute('title');
  }

  const wrap = state.shadow.querySelector<HTMLElement>('.wrap');
  if (!wrap) return;
  wrap.replaceChildren();

  const showAnyIndicator = settings.showSentimentTag || settings.showToxicityTag || shouldBlur;
  if (!showAnyIndicator) {
    state.tipPayload = undefined;
    hideTooltip(wrap);
    state.host.style.display = 'none';
    return;
  }
  state.host.style.display = 'inline-flex';

  const app = settings.appearance ?? DEFAULT_APPEARANCE;
  wrap.dataset.size = app.indicatorSize;
  wrap.dataset.shape = app.indicatorShape;
  state.host.style.setProperty('--nt-focus-ring', app.accentColor);

  const sentColors: Record<-1 | 0 | 1, string> = {
    [-1]: app.colors.sentNeg,
    [0]: app.colors.sentNeu,
    [1]: app.colors.sentPos,
  };
  const toxColors: Record<0 | 1 | 2 | 3, string> = {
    0: app.colors.tox0,
    1: app.colors.tox1,
    2: app.colors.tox2,
    3: app.colors.tox3,
  };

  const sentMeta = SENTIMENT_META[result.sentiment];
  const toxMeta = TOXICITY_META[result.toxicity];
  const sentPct = Math.round((result.sentiment_proba[sentMeta.probaIndex] ?? 0) * 100);
  const toxPct = Math.round((result.toxicity_proba[result.toxicity] ?? 0) * 100);

  wrap.setAttribute(
    'aria-label',
    `Thái độ ${sentMeta.labelVi} ${sentPct}%, Độc hại ${toxMeta.labelVi} ${toxPct}%`,
  );

  // Pure color dot for Sentiment (NO text inside dot)
  if (settings.showSentimentTag) {
    const dot = document.createElement('span');
    dot.className = 'sent-dot';
    dot.style.background = sentColors[result.sentiment];
    wrap.appendChild(dot);
  }

  // Pure color bar for Toxicity (NO text inside bar)
  if (settings.showToxicityTag) {
    const bar = document.createElement('span');
    bar.className = result.toxicity === 3 ? 'tox-bar severe' : 'tox-bar';
    bar.style.background = toxColors[result.toxicity];
    wrap.appendChild(bar);
  }

  // Subtle icon button to reveal/re-hide when comment matches blur rule
  if (shouldBlur) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'eye-btn';
    btn.setAttribute(
      'aria-label',
      state.revealedByUser ? 'Ẩn lại bình luận độc hại' : 'Hiện bình luận bị làm mờ',
    );
    btn.appendChild(makeSvgEye(!state.revealedByUser));
    btn.addEventListener('click', (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      state.revealedByUser = !state.revealedByUser;
      renderOverlayResult(state, result, model, settings);
    });
    wrap.appendChild(btn);
  }

  state.tipPayload = {
    rows: [
      { label: `Thái độ: ${sentMeta.labelVi}`, value: `${sentPct}%` },
      { label: `Độc hại: ${toxMeta.labelVi}`, value: `${toxPct}%` },
    ],
    modelLabel: `Model: ${MODEL_LABELS[model]}`,
  };
  if (activeTipAnchor === wrap) {
    showTooltip(wrap, state.tipPayload);
  }
}
