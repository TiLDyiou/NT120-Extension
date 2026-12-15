import { describe, expect, it, vi } from 'vitest';
import { classifyRemote } from '../src/background/apiClient';
import { ClassifyBatcher } from '../src/background/batcher';
import type { ClassifyResult } from '../src/shared/types';

function dummyResult(sent: -1 | 0 | 1, tox: 0 | 1 | 2 | 3): ClassifyResult {
  return {
    sentiment: sent,
    toxicity: tox,
    sentiment_proba: [0.1, 0.2, 0.7],
    toxicity_proba: [0.8, 0.1, 0.05, 0.05],
  };
}

describe('apiClient no-fallback behavior', () => {
  it('returns unauthorized on 401 without falling back', async () => {
    const fakeFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
    }) as unknown as typeof fetch;

    const out = await classifyRemote('http://localhost:8080', 'bad-key', 'fasttext', ['hello'], fakeFetch);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      expect(out.reason).toBe('unauthorized');
    }
  });

  it('returns offline on network failure without falling back', async () => {
    const fakeFetch = vi.fn().mockRejectedValue(new TypeError('Failed to fetch')) as unknown as typeof fetch;
    const out = await classifyRemote('http://localhost:8080', 'key', 'bamibert', ['hello'], fakeFetch);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      expect(out.reason).toBe('offline');
    }
  });

  it('returns unconfigured when API key is empty', async () => {
    const out = await classifyRemote('http://localhost:8080', '', 'fasttext', ['hello']);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      expect(out.reason).toBe('unconfigured');
    }
  });
});

describe('ClassifyBatcher', () => {
  it('deduplicates texts, batches by model max size, and caches results', async () => {
    const calls: string[][] = [];
    const batcher = new ClassifyBatcher(async (_model, texts) => {
      calls.push(texts);
      return {
        ok: true,
        results: texts.map((_, idx) => dummyResult(1, (idx % 4) as 0 | 1 | 2 | 3)),
      };
    }, 10);

    // 10 items on bamibert (maxBatch=8) -> 2 calls; duplicates inside slice deduplicated
    const inputs = Array.from({ length: 10 }, (_, i) => (i < 3 ? 'trùng lặp' : `câu ${i}`));
    const res1 = await batcher.enqueueMany('bamibert', inputs);
    expect(res1.ok).toBe(true);
    expect(calls.length).toBe(2);
    expect(calls[0]).toEqual(['trùng lặp', 'câu 3', 'câu 4', 'câu 5', 'câu 6', 'câu 7']);

    // Second call hits in-memory cache (0 new executor calls)
    const res2 = await batcher.enqueueMany('bamibert', ['trùng lặp', 'câu 9']);
    expect(res2.ok).toBe(true);
    expect(calls.length).toBe(2);
  });
});
