export type ModelMode = 'tfidf_local' | 'tfidf_server' | 'fasttext' | 'bamibert';
export type RemoteModelKind = 'tfidf' | 'fasttext' | 'bamibert';
export type BlurThreshold = 0 | 1 | 2 | 3;
export type ThemeMode = 'auto' | 'light' | 'dark';
export type IndicatorSize = 'sm' | 'md' | 'lg';
export type IndicatorShape = 'dot_bar' | 'dots' | 'squares';

export interface IndicatorColors {
  sentNeg: string;
  sentNeu: string;
  sentPos: string;
  tox0: string;
  tox1: string;
  tox2: string;
  tox3: string;
}

export interface AppearanceSettings {
  theme: ThemeMode;
  accentColor: string;
  indicatorSize: IndicatorSize;
  indicatorShape: IndicatorShape;
  colors: IndicatorColors;
}

export interface ExtensionSettings {
  enabled: boolean;
  model: ModelMode;
  serverUrl: string;
  apiKey: string;
  showSentimentTag: boolean;
  showToxicityTag: boolean;
  blurThreshold: BlurThreshold;
  appearance: AppearanceSettings;
}

export interface ClassifyResult {
  sentiment: -1 | 0 | 1;
  toxicity: 0 | 1 | 2 | 3;
  sentiment_proba: [number, number, number];
  toxicity_proba: [number, number, number, number];
}

export type ConnectionState =
  | 'online'
  | 'offline'
  | 'unauthorized'
  | 'unconfigured'
  | 'checking';

export interface ServerHealth {
  status: string;
  models: {
    tfidf: boolean;
    fasttext: boolean;
    bamibert_available: boolean;
    bamibert_loaded: boolean;
  };
  oov: {
    index_available: boolean;
    learned_count: number;
    pending_total: number;
    pending_eligible: number;
    max_learned: number;
  };
  tfidf_version: string;
}

export interface LocalModelState {
  downloaded: boolean;
  version?: string;
  sizeBytes?: number;
  downloading: boolean;
  progress: number;
  error?: string;
}

export interface ExtensionStatusPayload {
  settings: ExtensionSettings;
  connection: ConnectionState;
  connectionError?: string;
  health?: ServerHealth;
  localModel: LocalModelState;
}

export type ClassifyErrorReason =
  | 'disabled'
  | 'local_model_missing'
  | 'unconfigured'
  | 'unauthorized'
  | 'offline'
  | 'server_error';

export type ClassifyResponseMsg =
  | { ok: true; model: ModelMode; results: ClassifyResult[] }
  | { ok: false; reason: ClassifyErrorReason; message: string };

export type RuntimeRequest =
  | { type: 'CLASSIFY_COMMENTS'; texts: string[]; requestModel?: ModelMode }
  | { type: 'GET_STATUS' }
  | { type: 'CHECK_HEALTH' }
  | { type: 'UPDATE_SETTINGS'; patch: Partial<ExtensionSettings> }
  | { type: 'DOWNLOAD_TFIDF' }
  | { type: 'DELETE_TFIDF' };
