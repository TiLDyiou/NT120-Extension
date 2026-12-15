import type {
  AppearanceSettings,
  ExtensionSettings,
  IndicatorColors,
  IndicatorShape,
  IndicatorSize,
  ThemeMode,
} from './types';

export const DEFAULT_APPEARANCE: AppearanceSettings = {
  theme: 'auto',
  accentColor: '#0369A1',
  indicatorSize: 'md',
  indicatorShape: 'dot_bar',
  colors: {
    sentNeg: '#DC2626',
    sentNeu: '#64748B',
    sentPos: '#15803D',
    tox0: '#0D9488',
    tox1: '#B57C00',
    tox2: '#D95300',
    tox3: '#E11D48',
  },
};

export const DEFAULT_SETTINGS: ExtensionSettings = {
  enabled: true,
  model: 'tfidf_local',
  serverUrl: 'https://nt120-api-relay.dain03242.workers.dev',
  apiKey: '',
  showSentimentTag: true,
  showToxicityTag: true,
  blurThreshold: 2,
  appearance: DEFAULT_APPEARANCE,
};

const STORAGE_KEY = 'nt120_settings_v1';
const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

function validHex(value: unknown, fallback: string): string {
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (HEX_COLOR_RE.test(trimmed)) {
      return trimmed.toUpperCase();
    }
  }
  return fallback;
}

function validTheme(value: unknown): ThemeMode {
  return value === 'auto' || value === 'light' || value === 'dark'
    ? value
    : DEFAULT_APPEARANCE.theme;
}

function validSize(value: unknown): IndicatorSize {
  return value === 'sm' || value === 'md' || value === 'lg'
    ? value
    : DEFAULT_APPEARANCE.indicatorSize;
}

function validShape(value: unknown): IndicatorShape {
  return value === 'dot_bar' || value === 'dots' || value === 'squares'
    ? value
    : DEFAULT_APPEARANCE.indicatorShape;
}

export function normalizeAppearance(
  raw?: Omit<Partial<AppearanceSettings>, 'colors'> & { colors?: Partial<IndicatorColors> },
): AppearanceSettings {
  const dc = DEFAULT_APPEARANCE.colors;
  const rc = raw?.colors;
  return {
    theme: validTheme(raw?.theme),
    accentColor: validHex(raw?.accentColor, DEFAULT_APPEARANCE.accentColor),
    indicatorSize: validSize(raw?.indicatorSize),
    indicatorShape: validShape(raw?.indicatorShape),
    colors: {
      sentNeg: validHex(rc?.sentNeg, dc.sentNeg),
      sentNeu: validHex(rc?.sentNeu, dc.sentNeu),
      sentPos: validHex(rc?.sentPos, dc.sentPos),
      tox0: validHex(rc?.tox0, dc.tox0),
      tox1: validHex(rc?.tox1, dc.tox1),
      tox2: validHex(rc?.tox2, dc.tox2),
      tox3: validHex(rc?.tox3, dc.tox3),
    },
  };
}

export function normalizeServerUrl(url: string): string {
  return url.trim().replace(/\/+$/, '');
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const stored = await chrome.storage.local.get(STORAGE_KEY);
  const raw = (stored[STORAGE_KEY] ?? {}) as Partial<ExtensionSettings>;
  return {
    ...DEFAULT_SETTINGS,
    ...raw,
    serverUrl: normalizeServerUrl(raw.serverUrl || DEFAULT_SETTINGS.serverUrl),
    appearance: normalizeAppearance(raw.appearance),
  };
}

export async function saveSettings(patch: Partial<ExtensionSettings>): Promise<ExtensionSettings> {
  const cur = await loadSettings();
  const mergedAppearance = patch.appearance
    ? normalizeAppearance({
        ...cur.appearance,
        ...patch.appearance,
        colors: {
          ...cur.appearance.colors,
          ...(patch.appearance.colors ?? {}),
        },
      })
    : cur.appearance;
  const next: ExtensionSettings = {
    ...cur,
    ...patch,
    appearance: mergedAppearance,
  };
  next.serverUrl = normalizeServerUrl(next.serverUrl || DEFAULT_SETTINGS.serverUrl);
  await chrome.storage.local.set({ [STORAGE_KEY]: next });
  return next;
}
