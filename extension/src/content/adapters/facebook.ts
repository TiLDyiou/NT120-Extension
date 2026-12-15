import type { ExtractedComment, SiteAdapter } from './types';

const COMMENT_ARIA_RE = /(bình luận|phản hồi|trả lời|comment|reply)/i;
const MESSAGE_ARIA_RE = /(tin nhắn|message)/i;
const REPLY_TOGGLE_RE =
  /(xem\s+\d+|xem\s+tất\s+cả|xem\s+thêm|phản hồi|câu trả lời|view\s+\d+|view\s+all|\d+\s+repl)/i;
const MESSENGER_CONTAINER_SELECTOR = [
  '[data-pagelet*="Chat" i]',
  '[data-pagelet*="Messenger" i]',
  '[data-pagelet*="MWThread" i]',
  '[data-scope="messages_table"]',
  '[role="grid"][aria-label*="Tin nhắn" i]',
  '[role="grid"][aria-label*="Messages" i]',
  '[role="grid"][aria-label*="Cuộc trò chuyện" i]',
  '[role="grid"][aria-label*="Conversation" i]',
  '[role="region"][aria-label*="Tin nhắn" i]',
  '[role="region"][aria-label*="Messages" i]',
  '[role="region"][aria-label*="Messenger" i]',
  '[role="dialog"][aria-label*="Messenger" i]',
  '[role="dialog"][aria-label*="Chat" i]',
  '[role="dialog"][aria-label*="Tin nhắn" i]',
  '[role="dialog"][aria-label*="Cuộc trò chuyện" i]',
].join(', ');

function isMessengerPage(): boolean {
  try {
    const path = window.location.pathname.toLowerCase();
    return path === '/messages' || path.startsWith('/messages/') || path.startsWith('/e2ee/');
  } catch {
    return false;
  }
}

function isInsideMessenger(el: HTMLElement): boolean {
  return (
    el.closest(MESSENGER_CONTAINER_SELECTOR) !== null ||
    el.closest('[role="grid"] [role="row"]') !== null
  );
}

function isCommentArticle(el: HTMLElement): boolean {
  if (isMessengerPage()) return false;
  if (!el.matches('div[role="article"]')) return false;
  if (isInsideMessenger(el)) return false;

  const aria = el.getAttribute('aria-label') ?? '';
  return COMMENT_ARIA_RE.test(aria) && !MESSAGE_ARIA_RE.test(aria);
}

function isOnlyLink(el: HTMLElement): boolean {
  if (el.closest('a[role="link"]')) return true;
  const links = el.querySelectorAll<HTMLElement>('a[role="link"]');
  if (links.length === 0) return false;
  let linkLen = 0;
  for (const a of links) {
    linkLen += (a.textContent ?? '').trim().length;
  }
  const totalLen = (el.textContent ?? '').trim().length;
  return totalLen > 0 && linkLen >= totalLen;
}

function findPrimaryTextContainer(rootEl: HTMLElement): HTMLElement | null {
  const candidates = Array.from(rootEl.querySelectorAll<HTMLElement>('div[dir="auto"]'));
  for (const el of candidates) {
    if (el.closest('div[role="article"]') !== rootEl) continue;
    // Skip author name links and tiny timestamps
    if (isOnlyLink(el)) continue;
    if (el.closest('ul[role="menu"]')) continue;
    const text = (el.textContent ?? '').trim();
    if (text.length > 0) {
      return el;
    }
  }
  return null;
}

function matchesReplyToggle(el: Element | null): el is HTMLElement {
  if (!(el instanceof HTMLElement)) return false;
  if (el.querySelector('div[role="article"]') !== null) return false;
  const text = (el.textContent ?? '').trim();
  return text.length > 0 && text.length <= 80 && REPLY_TOGGLE_RE.test(text);
}

function findReplyToggleEl(rootEl: HTMLElement): HTMLElement | null {
  if (matchesReplyToggle(rootEl.nextElementSibling)) {
    return rootEl.nextElementSibling;
  }
  const parent = rootEl.parentElement;
  if (parent) {
    const articles = parent.querySelectorAll('div[role="article"]');
    if (articles.length === 1 && matchesReplyToggle(parent.nextElementSibling)) {
      return parent.nextElementSibling;
    }
  }
  return null;
}

export const facebookAdapter: SiteAdapter = {
  id: 'facebook',
  matches(url: URL): boolean {
    return url.hostname === 'www.facebook.com';
  },
  findCommentRoots(container: ParentNode): HTMLElement[] {
    if (isMessengerPage()) return [];
    const articles = Array.from(
      container.querySelectorAll<HTMLElement>('div[role="article"]'),
    );
    return articles.filter(isCommentArticle);
  },
  extractComment(rootEl: HTMLElement): ExtractedComment | null {
    if (!isCommentArticle(rootEl)) return null;
    const textEl = findPrimaryTextContainer(rootEl);
    if (!textEl) return null;

    const text = (textEl.textContent ?? '').trim();
    if (!text) return null;

    // Place indicator cleanly right after the comment text block's parent header/body or beside textEl
    const anchorEl = textEl.parentElement ?? rootEl;
    return {
      rootEl,
      text,
      anchorEl,
      blurEl: textEl,
      replyToggleEl: findReplyToggleEl(rootEl),
    };
  },
};
