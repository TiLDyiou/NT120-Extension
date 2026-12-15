/**
 * Single source of truth for Shadow DOM on-page indicator & blur tokens.
 * Contrast verified >= 3.0:1 (WCAG 1.4.11) on both Light (#FFFFFF/#F0F2F5) and Dark (#0F0F0F/#18191A) YT/FB themes.
 */
export const OVERLAY_TOKENS_CSS = `
:host {
  --nt-font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --nt-font-mono: ui-monospace, "SFMono-Regular", Menlo, monospace;

  --nt-sent-neg: #DC2626;
  --nt-sent-neu: #64748B;
  --nt-sent-pos: #15803D;

  --nt-tox-0: #0D9488;
  --nt-tox-1: #B57C00;
  --nt-tox-2: #D95300;
  --nt-tox-3: #E11D48;

  --nt-ring-subtle: rgba(128, 128, 128, 0.28);
  --nt-ring-strong: rgba(225, 29, 72, 0.45);
  --nt-tip-bg: #0F172A;
  --nt-tip-fg: #F8FAFC;
  --nt-tip-muted: #CBD5E1;
  --nt-tip-border: #334155;
  --nt-focus-ring: #0284C7;
  --nt-btn-hover: rgba(100, 116, 139, 0.16);
  --nt-offline-dot: #64748B;
  --nt-offline-ring: #DC2626;

  --nt-dot-size: 8px;
  --nt-bar-w: 14px;
  --nt-bar-h: 6px;
  --nt-bar-w-severe: 16px;
  --nt-border-w: 1px;
  --nt-focus-w: 2px;
  --nt-gap: 5px;
  --nt-pad-y: 2px;
  --nt-pad-x: 4px;
  --nt-radius-pill: 9999px;
  --nt-radius-tip: 6px;
  --nt-tip-pad-y: 6px;
  --nt-tip-pad-x: 8px;
  --nt-tip-offset: 6px;
  --nt-tip-min-w: 196px;
  --nt-tip-max-w: 260px;
  --nt-tip-gap: 8px;
  --nt-tip-sep: 3px;
  --nt-tip-shift: 2px;
  --nt-blur-radius: 6px;
  --nt-text-xs: 11px;
  --nt-duration: 120ms;
  --nt-shadow-tip: 0 4px 14px rgba(15, 23, 42, 0.28);
}
`;

export const GLOBAL_BLUR_CSS = `
  @keyframes nt120-global-skel-pulse {
    0%, 100% {
      opacity: 0.45;
    }
    50% {
      opacity: 1;
    }
  }
  .nt120-comment-blurred {
    filter: blur(6px) !important;
    user-select: none !important;
    cursor: pointer !important;
    transition: filter 120ms ease;
  }
  html[data-nt120-active="1"] ytd-comment-view-model:where(:not([data-nt120-done="1"]):not(.nt120-comment-skeleton)),
  html[data-nt120-active="1"] ytd-comment-renderer:where(:not([data-nt120-done="1"]):not(.nt120-comment-skeleton)),
  html[data-nt120-active="1"] div[role="article"]:where(
    [aria-label*="bình luận" i],
    [aria-label*="phản hồi" i],
    [aria-label*="trả lời" i],
    [aria-label*="comment" i],
    [aria-label*="reply" i]
  ):where(:not([aria-label*="tin nhắn" i]):not([aria-label*="message" i]):not([data-nt120-done="1"]):not(.nt120-comment-skeleton)) {
    visibility: hidden !important;
    pointer-events: none !important;
  }
  html[data-nt120-active="1"] :is(
    [data-pagelet*="Chat" i],
    [data-pagelet*="Messenger" i],
    [data-pagelet*="MWThread" i],
    [data-scope="messages_table"],
    [role="grid"][aria-label*="Tin nhắn" i],
    [role="grid"][aria-label*="Messages" i],
    [role="grid"][aria-label*="Cuộc trò chuyện" i],
    [role="grid"][aria-label*="Conversation" i],
    [role="region"][aria-label*="Tin nhắn" i],
    [role="region"][aria-label*="Messages" i],
    [role="region"][aria-label*="Messenger" i],
    [role="dialog"][aria-label*="Messenger" i],
    [role="dialog"][aria-label*="Chat" i],
    [role="dialog"][aria-label*="Tin nhắn" i],
    [role="dialog"][aria-label*="Cuộc trò chuyện" i],
    [role="grid"] [role="row"]
  ) div[role="article"],
  html[data-nt120-active="1"] div[role="article"]:is(
    [data-pagelet*="Chat" i],
    [data-pagelet*="Messenger" i],
    [data-pagelet*="MWThread" i],
    [data-scope="messages_table"]
  ) {
    visibility: visible !important;
    pointer-events: auto !important;
  }
  .nt120-comment-skeleton {
    position: relative;
    overflow: hidden !important;
  }
  .nt120-comment-skeleton > :not([data-nt120-skel="1"]) {
    visibility: hidden !important;
    pointer-events: none !important;
  }
  .nt120-reply-skeleton {
    position: relative;
    visibility: hidden !important;
    pointer-events: none !important;
  }
  .nt120-reply-skeleton::after {
    content: "";
    position: absolute;
    left: 0;
    top: 50%;
    transform: translateY(-50%);
    width: 116px;
    height: 11px;
    border-radius: 9999px;
    background: rgba(148, 163, 184, 0.24);
    visibility: visible !important;
    pointer-events: none !important;
    animation: nt120-global-skel-pulse 1.2s ease-in-out infinite;
  }
  @media (prefers-reduced-motion: reduce) {
    .nt120-comment-blurred {
      transition: none !important;
    }
    .nt120-reply-skeleton::after {
      animation: none !important;
      opacity: 0.75;
    }
  }
`;

export const SENTIMENT_COLOR_VAR: Record<-1 | 0 | 1, string> = {
  [-1]: 'var(--nt-sent-neg)',
  [0]: 'var(--nt-sent-neu)',
  [1]: 'var(--nt-sent-pos)',
};

export const TOXICITY_COLOR_VAR: Record<0 | 1 | 2 | 3, string> = {
  0: 'var(--nt-tox-0)',
  1: 'var(--nt-tox-1)',
  2: 'var(--nt-tox-2)',
  3: 'var(--nt-tox-3)',
};
