import type { ClassifyResult, ModelMode } from '../shared/types';

export type BatchExecutor = (
  model: ModelMode,
  texts: string[],
) => Promise<{ ok: true; results: ClassifyResult[] } | { ok: false; reason: string; message: string }>;

interface PendingItem {
  text: string;
  resolve: (r: { ok: true; result: ClassifyResult } | { ok: false; reason: string; message: string }) => void;
}

export class ClassifyBatcher {
  private readonly cache = new Map<string, ClassifyResult>();
  private readonly queues = new Map<ModelMode, PendingItem[]>();
  private readonly timers = new Map<ModelMode, ReturnType<typeof setTimeout>>();
  private cacheNamespace = '';
  private readonly maxCacheSize = 2000;
  private readonly debounceMs: number;
  private readonly executor: BatchExecutor;

  constructor(executor: BatchExecutor, debounceMs = 250) {
    this.executor = executor;
    this.debounceMs = debounceMs;
  }

  setNamespace(ns: string): void {
    if (this.cacheNamespace !== ns) {
      this.cacheNamespace = ns;
      this.cache.clear();
    }
  }

  clearCache(): void {
    this.cache.clear();
  }

  enqueueMany(
    model: ModelMode,
    texts: string[],
  ): Promise<
    { ok: true; results: ClassifyResult[] } | { ok: false; reason: any; message: string }
  > {
    if (texts.length === 0) {
      return Promise.resolve({ ok: true, results: [] });
    }

    const results: Array<ClassifyResult | null> = new Array(texts.length).fill(null);
    const missPromises: Array<Promise<{ idx: number; out: { ok: true; result: ClassifyResult } | { ok: false; reason: string; message: string } }>> = [];

    for (let i = 0; i < texts.length; i++) {
      const key = `${model}::${texts[i]}`;
      const hit = this.cache.get(key);
      if (hit) {
        results[i] = hit;
      } else {
        const idx = i;
        const p = new Promise<{ idx: number; out: { ok: true; result: ClassifyResult } | { ok: false; reason: string; message: string } }>((res) => {
          this.enqueueOne(model, texts[idx], (out) => res({ idx, out }));
        });
        missPromises.push(p);
      }
    }

    if (missPromises.length === 0) {
      return Promise.resolve({ ok: true, results: results as ClassifyResult[] });
    }

    return Promise.all(missPromises).then((outcomes) => {
      for (const { idx, out } of outcomes) {
        if (!out.ok) {
          return { ok: false as const, reason: out.reason, message: out.message };
        }
        results[idx] = out.result;
      }
      return { ok: true as const, results: results as ClassifyResult[] };
    });
  }

  private enqueueOne(
    model: ModelMode,
    text: string,
    resolve: PendingItem['resolve'],
  ): void {
    let q = this.queues.get(model);
    if (!q) {
      q = [];
      this.queues.set(model, q);
    }
    q.push({ text, resolve });

    const maxBatch = model === 'bamibert' ? 8 : 32;
    if (q.length >= maxBatch) {
      const existingTimer = this.timers.get(model);
      if (existingTimer !== undefined) {
        clearTimeout(existingTimer);
        this.timers.delete(model);
      }
      void this.flushModel(model, maxBatch);
      return;
    }

    if (!this.timers.has(model)) {
      const delay = model === 'tfidf_local' ? 0 : this.debounceMs;
      const timer = setTimeout(() => {
        this.timers.delete(model);
        void this.flushModel(model, maxBatch);
      }, delay);
      this.timers.set(model, timer);
    }
  }

  private async flushModel(model: ModelMode, maxBatch: number): Promise<void> {
    const q = this.queues.get(model);
    if (!q || q.length === 0) return;

    while (q.length > 0) {
      const slice = q.splice(0, maxBatch);
      // Deduplicate identical texts within the same network batch
      const uniqueTexts: string[] = [];
      const textToUniqueIdx = new Map<string, number>();
      const itemUniqueIdx: number[] = new Array(slice.length);

      for (let i = 0; i < slice.length; i++) {
        const t = slice[i].text;
        let uIdx = textToUniqueIdx.get(t);
        if (uIdx === undefined) {
          uIdx = uniqueTexts.length;
          uniqueTexts.push(t);
          textToUniqueIdx.set(t, uIdx);
        }
        itemUniqueIdx[i] = uIdx;
      }

      const outcome = await this.executor(model, uniqueTexts);
      if (!outcome.ok) {
        for (const item of slice) {
          item.resolve({ ok: false, reason: outcome.reason, message: outcome.message });
        }
        continue;
      }

      for (let u = 0; u < uniqueTexts.length; u++) {
        const r = outcome.results[u];
        const key = `${model}::${uniqueTexts[u]}`;
        if (this.cache.size >= this.maxCacheSize) {
          const oldest = this.cache.keys().next().value;
          if (oldest !== undefined) this.cache.delete(oldest);
        }
        this.cache.set(key, r);
      }

      for (let i = 0; i < slice.length; i++) {
        slice[i].resolve({ ok: true, result: outcome.results[itemUniqueIdx[i]] });
      }
    }
  }
}
