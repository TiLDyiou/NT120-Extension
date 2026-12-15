import type { ExtractedComment, SiteAdapter } from './types';

const YT_COMMENT_SELECTOR = 'ytd-comment-view-model, ytd-comment-renderer';

export const youtubeAdapter: SiteAdapter = {
  id: 'youtube',
  matches(url: URL): boolean {
    return url.hostname === 'www.youtube.com';
  },
  findCommentRoots(container: ParentNode): HTMLElement[] {
    return Array.from(container.querySelectorAll<HTMLElement>(YT_COMMENT_SELECTOR));
  },
  extractComment(rootEl: HTMLElement): ExtractedComment | null {
    if (!rootEl.matches(YT_COMMENT_SELECTOR)) return null;
    const contentEl = rootEl.querySelector<HTMLElement>('#content-text');
    if (!contentEl) return null;

    const text = (contentEl.textContent ?? '').trim();
    if (!text) return null;

    const anchorEl =
      rootEl.querySelector<HTMLElement>('#header-author') ??
      rootEl.querySelector<HTMLElement>('#author-text')?.parentElement ??
      contentEl;

    const replyToggleEl =
      rootEl
        .closest('ytd-comment-thread-renderer')
        ?.querySelector<HTMLElement>('#replies #more-replies') ?? null;

    return {
      rootEl,
      text,
      anchorEl,
      blurEl: contentEl,
      replyToggleEl,
    };
  },
};
