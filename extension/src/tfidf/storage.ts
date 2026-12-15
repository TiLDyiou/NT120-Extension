import type { LocalModelState } from '../shared/types';
import type { TfidfMeta } from './engine';

const DB_NAME = 'nt120_tfidf_db';
const STORE_NAME = 'artifacts';
const RECORD_KEY = 'bundle_v1';

export interface StoredTfidfBundle {
  meta: TfidfMeta;
  vocab: ArrayBuffer;
  weights: ArrayBuffer;
  savedAt: number;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

export async function loadLocalTfidfBundle(): Promise<StoredTfidfBundle | null> {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(RECORD_KEY);
      req.onsuccess = () => resolve((req.result as StoredTfidfBundle | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB read failed'));
    });
  } finally {
    db.close();
  }
}

export async function getLocalModelMetaState(): Promise<LocalModelState> {
  try {
    const bundle = await loadLocalTfidfBundle();
    if (!bundle) {
      return { downloaded: false, downloading: false, progress: 0 };
    }
    return {
      downloaded: true,
      version: bundle.meta.version,
      sizeBytes: bundle.vocab.byteLength + bundle.weights.byteLength,
      downloading: false,
      progress: 100,
    };
  } catch (err) {
    return {
      downloaded: false,
      downloading: false,
      progress: 0,
      error: err instanceof Error ? err.message : 'Lỗi đọc IndexedDB',
    };
  }
}

export async function deleteLocalTfidfBundle(): Promise<void> {
  const db = await openDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const req = tx.objectStore(STORE_NAME).delete(RECORD_KEY);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error ?? new Error('IndexedDB delete failed'));
    });
  } finally {
    db.close();
  }
}

async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

async function fetchBinaryWithProgress(
  url: string,
  apiKey: string,
  onLoaded: (loadedBytes: number, totalBytes: number) => void,
): Promise<ArrayBuffer> {
  const res = await fetch(url, {
    headers: { 'X-API-Key': apiKey },
  });
  if (res.status === 401) {
    throw new Error('Sai API Key (401 Unauthorized)');
  }
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} khi tải ${url}`);
  }
  const totalHeader = Number(res.headers.get('content-length') ?? 0);
  if (!res.body) {
    const buf = await res.arrayBuffer();
    onLoaded(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onLoaded(loaded, totalHeader);
    }
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged.buffer;
}

export async function downloadAndSaveTfidfBundle(
  serverUrl: string,
  apiKey: string,
  onProgress: (percent: number) => void,
): Promise<StoredTfidfBundle> {
  if (!serverUrl) throw new Error('Chưa cấu hình URL Server');
  if (!apiKey) throw new Error('Chưa nhập API Key');

  onProgress(2);
  const metaRes = await fetch(`${serverUrl}/v1/assets/tfidf/meta`, {
    headers: { 'X-API-Key': apiKey },
  });
  if (metaRes.status === 401) {
    throw new Error('Sai API Key (401 Unauthorized)');
  }
  if (!metaRes.ok) {
    throw new Error(`HTTP ${metaRes.status} khi tải metadata`);
  }
  const meta = (await metaRes.json()) as TfidfMeta;
  const totalExpected = Math.max(1, meta.vocab_bytes + meta.weights_bytes);

  onProgress(5);
  const vocab = await fetchBinaryWithProgress(
    `${serverUrl}/v1/assets/tfidf/vocab`,
    apiKey,
    (loaded) => {
      onProgress(Math.min(60, 5 + Math.round((loaded / totalExpected) * 90)));
    },
  );

  const weights = await fetchBinaryWithProgress(
    `${serverUrl}/v1/assets/tfidf/weights`,
    apiKey,
    (loaded) => {
      onProgress(Math.min(96, 5 + Math.round(((vocab.byteLength + loaded) / totalExpected) * 90)));
    },
  );

  const [vocabHash, weightsHash] = await Promise.all([sha256Hex(vocab), sha256Hex(weights)]);
  if (vocabHash !== meta.vocab_sha256) {
    throw new Error('Lỗi toàn vẹn SHA-256 của tfidf_vocab.bin');
  }
  if (weightsHash !== meta.weights_sha256) {
    throw new Error('Lỗi toàn vẹn SHA-256 của tfidf_weights.bin');
  }

  const bundle: StoredTfidfBundle = {
    meta,
    vocab,
    weights,
    savedAt: Date.now(),
  };

  const db = await openDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const req = tx.objectStore(STORE_NAME).put(bundle, RECORD_KEY);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error ?? new Error('IndexedDB write failed'));
    });
  } finally {
    db.close();
  }
  onProgress(100);
  return bundle;
}
