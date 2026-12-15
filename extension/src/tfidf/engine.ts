import type { ClassifyResult } from '../shared/types';
import { cleanTfidfText, socialWordTokenizer } from './cleaner';
import { fnv1a64 } from './hash';

export interface TfidfMeta {
  version: string;
  source_sha256: string;
  vocab_sha256: string;
  weights_sha256: string;
  vocab_bytes: number;
  weights_bytes: number;
  word_slots: number;
  char_slots: number;
  num_selected: number;
  num_folds: number;
  sent_biases: number[][];
  sent_platt_a: number[][];
  sent_platt_b: number[][];
  tox_biases: number[][];
  tox_platt_a: number[][];
  tox_platt_b: number[][];
  tox_thresholds: number[];
}

interface HashTableViews {
  hashLo: Uint32Array;
  hashHi: Uint32Array;
  idf: Float32Array;
  featIdx: Int32Array;
  mask: number;
}

const F16_LUT = (() => {
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const mant = h & 0x3ff;
    if (exp === 0) {
      lut[h] = mant === 0 ? (sign < 0 ? -0 : 0) : sign * Math.pow(2, -14) * (mant / 1024);
    } else if (exp === 31) {
      lut[h] = mant === 0 ? sign * Infinity : NaN;
    } else {
      lut[h] = sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
    }
  }
  return lut;
})();

function makeTableViews(buf: ArrayBuffer, byteOffset: number, slots: number): HashTableViews {
  const bytesPerArr = slots * 4;
  return {
    hashLo: new Uint32Array(buf, byteOffset, slots),
    hashHi: new Uint32Array(buf, byteOffset + bytesPerArr, slots),
    idf: new Float32Array(buf, byteOffset + bytesPerArr * 2, slots),
    featIdx: new Int32Array(buf, byteOffset + bytesPerArr * 3, slots),
    mask: slots - 1,
  };
}

function lookupSlot(table: HashTableViews, term: string): number {
  const [lo, hi] = fnv1a64(term);
  let pos = lo & table.mask;
  while (true) {
    const slo = table.hashLo[pos];
    const shi = table.hashHi[pos];
    if (slo === 0 && shi === 0) return -1;
    if (slo === lo && shi === hi) return pos;
    pos = (pos + 1) & table.mask;
  }
}

export class TfidfEngine {
  readonly version: string;
  private readonly wordTable: HashTableViews;
  private readonly charTable: HashTableViews;
  private readonly weightsF16: Uint16Array;
  private readonly meta: TfidfMeta;
  private readonly acc = new Float64Array(35);

  constructor(meta: TfidfMeta, vocabBuffer: ArrayBuffer, weightsBuffer: ArrayBuffer) {
    const expectedVocab = (meta.word_slots + meta.char_slots) * 16;
    if (vocabBuffer.byteLength !== expectedVocab) {
      throw new Error(`Invalid tfidf_vocab.bin size: ${vocabBuffer.byteLength} != ${expectedVocab}`);
    }
    const expectedWeights = meta.num_selected * 35 * 2;
    if (weightsBuffer.byteLength !== expectedWeights) {
      throw new Error(`Invalid tfidf_weights.bin size: ${weightsBuffer.byteLength} != ${expectedWeights}`);
    }
    this.version = meta.version;
    this.meta = meta;
    this.wordTable = makeTableViews(vocabBuffer, 0, meta.word_slots);
    this.charTable = makeTableViews(vocabBuffer, meta.word_slots * 16, meta.char_slots);
    this.weightsF16 = new Uint16Array(weightsBuffer);
  }

  predictOne(rawText: string): ClassifyResult {
    const cleaned = cleanTfidfText(rawText);

    // 1. Word (1, 2) n-grams
    const words = socialWordTokenizer(cleaned);
    const wordCounts = new Map<number, number>();
    for (let i = 0; i < words.length; i++) {
      const slot = lookupSlot(this.wordTable, words[i]);
      if (slot !== -1) wordCounts.set(slot, (wordCounts.get(slot) ?? 0) + 1);
      if (i + 1 < words.length) {
        const slot2 = lookupSlot(this.wordTable, `${words[i]} ${words[i + 1]}`);
        if (slot2 !== -1) wordCounts.set(slot2, (wordCounts.get(slot2) ?? 0) + 1);
      }
    }

    let wNormSq = 0;
    const wFeats: Array<[number, number]> = [];
    for (const [slot, cnt] of wordCounts) {
      const val = (1 + Math.log(cnt)) * this.wordTable.idf[slot];
      wNormSq += val * val;
      const fidx = this.wordTable.featIdx[slot];
      if (fidx >= 0) wFeats.push([fidx, val]);
    }

    // 2. Char (2, 5) n-grams using Unicode code points (preserves emojis vs UTF-16 surrogate pairs)
    const chars = Array.from(cleaned);
    const charCounts = new Map<number, number>();
    for (let ng = 2; ng <= 5; ng++) {
      if (chars.length < ng) break;
      for (let i = 0; i <= chars.length - ng; i++) {
        const gram = chars.slice(i, i + ng).join('');
        const slot = lookupSlot(this.charTable, gram);
        if (slot !== -1) charCounts.set(slot, (charCounts.get(slot) ?? 0) + 1);
      }
    }

    let cNormSq = 0;
    const cFeats: Array<[number, number]> = [];
    for (const [slot, cnt] of charCounts) {
      const val = (1 + Math.log(cnt)) * this.charTable.idf[slot];
      cNormSq += val * val;
      const fidx = this.charTable.featIdx[slot];
      if (fidx >= 0) cFeats.push([fidx, val]);
    }

    // 3. Sparse linear dot-product across 35 fold-class vectors
    const acc = this.acc;
    acc.fill(0);
    const weights = this.weightsF16;

    if (wNormSq > 0) {
      const invW = 1 / Math.sqrt(wNormSq);
      for (let k = 0; k < wFeats.length; k++) {
        const [fidx, v] = wFeats[k];
        const scaled = v * invW;
        const base = fidx * 35;
        for (let j = 0; j < 35; j++) {
          acc[j] += scaled * F16_LUT[weights[base + j]];
        }
      }
    }
    if (cNormSq > 0) {
      const invC = 1 / Math.sqrt(cNormSq);
      for (let k = 0; k < cFeats.length; k++) {
        const [fidx, v] = cFeats[k];
        const scaled = v * invC;
        const base = fidx * 35;
        for (let j = 0; j < 35; j++) {
          acc[j] += scaled * F16_LUT[weights[base + j]];
        }
      }
    }

    // 4. 5-fold Platt scaling: Sentiment (3 classes)
    const sp: [number, number, number] = [0, 0, 0];
    for (let f = 0; f < 5; f++) {
      let s = 0;
      const p0 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.sent_platt_a[f][0] * (acc[f * 3] + this.meta.sent_biases[f][0]) + this.meta.sent_platt_b[f][0]))));
      const p1 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.sent_platt_a[f][1] * (acc[f * 3 + 1] + this.meta.sent_biases[f][1]) + this.meta.sent_platt_b[f][1]))));
      const p2 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.sent_platt_a[f][2] * (acc[f * 3 + 2] + this.meta.sent_biases[f][2]) + this.meta.sent_platt_b[f][2]))));
      s = p0 + p1 + p2;
      sp[0] += s > 0 ? p0 / s : 1 / 3;
      sp[1] += s > 0 ? p1 / s : 1 / 3;
      sp[2] += s > 0 ? p2 / s : 1 / 3;
    }
    sp[0] /= 5;
    sp[1] /= 5;
    sp[2] /= 5;

    // 5. 5-fold Platt scaling: Toxicity (4 classes)
    const tp: [number, number, number, number] = [0, 0, 0, 0];
    for (let f = 0; f < 5; f++) {
      const p0 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.tox_platt_a[f][0] * (acc[15 + f * 4] + this.meta.tox_biases[f][0]) + this.meta.tox_platt_b[f][0]))));
      const p1 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.tox_platt_a[f][1] * (acc[15 + f * 4 + 1] + this.meta.tox_biases[f][1]) + this.meta.tox_platt_b[f][1]))));
      const p2 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.tox_platt_a[f][2] * (acc[15 + f * 4 + 2] + this.meta.tox_biases[f][2]) + this.meta.tox_platt_b[f][2]))));
      const p3 = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, this.meta.tox_platt_a[f][3] * (acc[15 + f * 4 + 3] + this.meta.tox_biases[f][3]) + this.meta.tox_platt_b[f][3]))));
      const s = p0 + p1 + p2 + p3;
      tp[0] += s > 0 ? p0 / s : 0.25;
      tp[1] += s > 0 ? p1 / s : 0.25;
      tp[2] += s > 0 ? p2 / s : 0.25;
      tp[3] += s > 0 ? p3 / s : 0.25;
    }
    tp[0] /= 5;
    tp[1] /= 5;
    tp[2] /= 5;
    tp[3] /= 5;

    let sentIdx = 0;
    if (sp[1] > sp[sentIdx]) sentIdx = 1;
    if (sp[2] > sp[sentIdx]) sentIdx = 2;

    const tau = this.meta.tox_thresholds;
    let toxIdx = 0;
    let bestTox = tp[0] * tau[0];
    for (let c = 1; c < 4; c++) {
      const score = tp[c] * tau[c];
      if (score > bestTox) {
        bestTox = score;
        toxIdx = c;
      }
    }

    return {
      sentiment: (sentIdx - 1) as -1 | 0 | 1,
      toxicity: toxIdx as 0 | 1 | 2 | 3,
      sentiment_proba: sp,
      toxicity_proba: tp,
    };
  }

  predictBatch(texts: string[]): ClassifyResult[] {
    return texts.map((t) => this.predictOne(t));
  }
}
