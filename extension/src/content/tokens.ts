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
  .nt120-comment-blurred {
    filter: blur(6px) !important;
    user-select: none !important;
    cursor: pointer !important;
    transition: filter 120ms ease;
  }
  @media (prefers-reduced-motion: reduce) {
    .nt120-comment-blurred {
      transition: none !important;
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
