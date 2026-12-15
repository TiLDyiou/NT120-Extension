const HTML_RE = /<[^>]+>/g;
const URL_PROTO_RE = /^(?:https?:\/\/|ftp:\/\/|www\.)/i;
const URL_ANY_RE =
  /(?:https?:\/\/|ftp:\/\/|www\.)\S+|[a-zA-Z0-9.-]+\.(?:com|vn|net|org|edu|gov|io|ly|me)(?=\/|\s|$|[^\p{L}\p{N}_])(?:\S*)?/giu;
const TIMESTAMP_RE =
  /(?<![\p{L}\p{N}_])(?:\d{1,2}[:h]\d{2}(?::\d{2})?(?:\s?[ap]m)?|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})(?![\p{L}\p{N}_])/giu;
const SYS_ERR_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\u200b\u200c\u200d\ufeff]/g;
const MULTISPACE_RE = /\s+/g;
const PY_WORD_CHAR_RE = /[\p{L}\p{N}_]/u;
const STRIP_EDGE_CHARS = new Set('",;:!?()[]{}<>«»'.split(''));

function replaceUrlsExact(text: string): string {
  URL_ANY_RE.lastIndex = 0;
  let out = '';
  let lastCopied = 0;
  let m: RegExpExecArray | null;

  while ((m = URL_ANY_RE.exec(text)) !== null) {
    const matched = m[0];
    const start = m.index;
    const isProto = URL_PROTO_RE.test(matched);
    let boundaryOk = true;

    if (!isProto && start > 0) {
      // Check previous Unicode code point (handle surrogate pairs cleanly)
      const prevCode = text.codePointAt(start - 1);
      if (prevCode !== undefined) {
        const prevStr =
          prevCode > 0xffff ? text.slice(start - 2, start) : text[start - 1];
        if (PY_WORD_CHAR_RE.test(prevStr)) {
          boundaryOk = false;
        }
      }
    }

    if (boundaryOk) {
      out += text.slice(lastCopied, start) + ' ';
      lastCopied = start + matched.length;
    } else {
      URL_ANY_RE.lastIndex = start + 1;
    }
  }
  out += text.slice(lastCopied);
  return out;
}

export function cleanTfidfText(raw: string): string {
  let t = raw.normalize('NFC');
  t = t.replace(HTML_RE, ' ');
  t = replaceUrlsExact(t);
  t = t.replace(TIMESTAMP_RE, ' ');
  t = t.replace(SYS_ERR_RE, '');
  t = t.replace(MULTISPACE_RE, ' ').trim();
  return t.length === 0 ? '<empty_comment>' : t;
}

function stripEdgePunct(tok: string): string {
  let start = 0;
  let end = tok.length;
  while (start < end && STRIP_EDGE_CHARS.has(tok[start])) start++;
  while (end > start && STRIP_EDGE_CHARS.has(tok[end - 1])) end--;
  return tok.slice(start, end);
}

export function socialWordTokenizer(cleaned: string): string[] {
  const parts = cleaned.trim().split(/\s+/);
  const tokens: string[] = [];
  for (let i = 0; i < parts.length; i++) {
    const t = stripEdgePunct(parts[i]);
    if (t.length > 0) {
      tokens.push(t);
    }
  }
  return tokens.length > 0 ? tokens : ['<empty>'];
}
