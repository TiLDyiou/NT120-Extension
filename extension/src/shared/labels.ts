export interface SentimentMeta {
  value: -1 | 0 | 1;
  labelVi: string;
  probaIndex: number;
}

export interface ToxicityMeta {
  value: 0 | 1 | 2 | 3;
  code: string;
  labelVi: string;
}

export const SENTIMENT_META: Record<-1 | 0 | 1, SentimentMeta> = {
  [-1]: { value: -1, labelVi: 'Tiêu cực (-1)', probaIndex: 0 },
  [0]: { value: 0, labelVi: 'Trung tính (0)', probaIndex: 1 },
  [1]: { value: 1, labelVi: 'Tích cực (+1)', probaIndex: 2 },
};

export const TOXICITY_META: Record<0 | 1 | 2 | 3, ToxicityMeta> = {
  0: { value: 0, code: 'T0', labelVi: 'Không độc hại (T0)' },
  1: { value: 1, code: 'T1', labelVi: 'Thiếu lịch sự (T1)' },
  2: { value: 2, code: 'T2', labelVi: 'Xúc phạm cá nhân (T2)' },
  3: { value: 3, code: 'T3', labelVi: 'Thù ghét / Đe dọa (T3)' },
};

export const MODEL_LABELS: Record<'tfidf_local' | 'tfidf_server' | 'fasttext' | 'bamibert', string> = {
  tfidf_local: 'TF-IDF (Local)',
  tfidf_server: 'TF-IDF (Server)',
  fasttext: 'FastText (Server)',
  bamibert: 'BamiBERT (Server)',
};
