import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { cleanTfidfText } from '../src/tfidf/cleaner';
import { TfidfEngine, type TfidfMeta } from '../src/tfidf/engine';

interface GoldenSample {
  text: string;
  sentiment: -1 | 0 | 1;
  toxicity: 0 | 1 | 2 | 3;
  sentiment_proba: [number, number, number];
  toxicity_proba: [number, number, number, number];
}

function toExactArrayBuffer(buf: Buffer): ArrayBuffer {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

describe('Local TypeScript TfidfEngine', () => {
  it('matches Python/sklearn golden vectors 100% on labels and < 1e-3 on probabilities', () => {
    const dir = path.resolve(__dirname, '../../artifacts_runtime/tfidf');
    const meta = JSON.parse(fs.readFileSync(path.join(dir, 'tfidf_meta.json'), 'utf8')) as TfidfMeta;
    const vocabBuf = toExactArrayBuffer(fs.readFileSync(path.join(dir, 'tfidf_vocab.bin')));
    const weightsBuf = toExactArrayBuffer(fs.readFileSync(path.join(dir, 'tfidf_weights.bin')));
    const golden = JSON.parse(fs.readFileSync(path.join(dir, 'golden_tfidf.json'), 'utf8')) as GoldenSample[];

    const engine = new TfidfEngine(meta, vocabBuf, weightsBuf);
    let maxDiff = 0;

    for (let i = 0; i < golden.length; i++) {
      const g = golden[i];
      const pred = engine.predictOne(g.text);
      expect(pred.sentiment, `sentiment mismatch at #${i}: ${JSON.stringify(g.text)}`).toBe(g.sentiment);
      expect(pred.toxicity, `toxicity mismatch at #${i}: ${JSON.stringify(g.text)}`).toBe(g.toxicity);
      for (let c = 0; c < 3; c++) {
        maxDiff = Math.max(maxDiff, Math.abs(pred.sentiment_proba[c] - g.sentiment_proba[c]));
      }
      for (let c = 0; c < 4; c++) {
        maxDiff = Math.max(maxDiff, Math.abs(pred.toxicity_proba[c] - g.toxicity_proba[c]));
      }
    }

    expect(maxDiff).toBeLessThan(1e-3);
  });

  it('preserves Vietnamese words with .vn suffix while stripping real URLs', () => {
    expect(cleanTfidfText('tôi.vn và xem abc.com đi')).toBe('tôi.vn và xem đi');
    expect(cleanTfidfText('   ')).toBe('<empty_comment>');
  });
});
