import { DEFAULT_APPEARANCE } from '../shared/settings';
import type {
  AppearanceSettings,
  BlurThreshold,
  ExtensionSettings,
  ExtensionStatusPayload,
  IndicatorColors,
  IndicatorShape,
  IndicatorSize,
  ModelMode,
  ThemeMode,
} from '../shared/types';

const appShell = document.getElementById('appShell') as HTMLElement;
const enabledToggle = document.getElementById('enabledToggle') as HTMLInputElement;
const connectionPill = document.getElementById('connectionPill') as HTMLElement;
const connectionAlert = document.getElementById('connectionAlert') as HTMLElement;
const modelRadios = Array.from(
  document.querySelectorAll<HTMLInputElement>('input[name="model"]'),
);
const localBox = document.getElementById('localBox') as HTMLElement;
const localStatusText = document.getElementById('localStatusText') as HTMLElement;
const downloadTfidfBtn = document.getElementById('downloadTfidfBtn') as HTMLButtonElement;
const deleteTfidfBtn = document.getElementById('deleteTfidfBtn') as HTMLButtonElement;
const downloadProgressWrap = document.getElementById('downloadProgressWrap') as HTMLElement;
const downloadProgressFill = document.getElementById('downloadProgressFill') as HTMLElement;
const downloadProgressText = document.getElementById('downloadProgressText') as HTMLElement;
const localErrorText = document.getElementById('localErrorText') as HTMLElement;

const showSentimentCheck = document.getElementById('showSentimentCheck') as HTMLInputElement;
const showToxicityCheck = document.getElementById('showToxicityCheck') as HTMLInputElement;
const blurThresholdSelect = document.getElementById('blurThresholdSelect') as HTMLSelectElement;

const themeSummaryText = document.getElementById('themeSummaryText') as HTMLElement;
const themeRadios = Array.from(
  document.querySelectorAll<HTMLInputElement>('input[name="theme"]'),
);
const sizeRadios = Array.from(
  document.querySelectorAll<HTMLInputElement>('input[name="indicatorSize"]'),
);
const shapeRadios = Array.from(
  document.querySelectorAll<HTMLInputElement>('input[name="indicatorShape"]'),
);
const accentColorInput = document.getElementById('accentColorInput') as HTMLInputElement;
const accentHexText = document.getElementById('accentHexText') as HTMLElement;
const resetAppearanceBtn = document.getElementById('resetAppearanceBtn') as HTMLButtonElement;

const indicatorColorInputs: Array<[HTMLInputElement, keyof IndicatorColors]> = [
  [document.getElementById('colorSentNeg') as HTMLInputElement, 'sentNeg'],
  [document.getElementById('colorSentNeu') as HTMLInputElement, 'sentNeu'],
  [document.getElementById('colorSentPos') as HTMLInputElement, 'sentPos'],
  [document.getElementById('colorTox0') as HTMLInputElement, 'tox0'],
  [document.getElementById('colorTox1') as HTMLInputElement, 'tox1'],
  [document.getElementById('colorTox2') as HTMLInputElement, 'tox2'],
  [document.getElementById('colorTox3') as HTMLInputElement, 'tox3'],
];

const serverDetails = document.getElementById('serverDetails') as HTMLDetailsElement;
const serverSummary = document.getElementById('serverSummary') as HTMLElement;
const serverForm = document.getElementById('serverForm') as HTMLFormElement;
const serverUrlInput = document.getElementById('serverUrlInput') as HTMLInputElement;
const apiKeyInput = document.getElementById('apiKeyInput') as HTMLInputElement;
const toggleKeyBtn = document.getElementById('toggleKeyBtn') as HTMLButtonElement;
const serverMetaText = document.getElementById('serverMetaText') as HTMLElement;
const testConnBtn = document.getElementById('testConnBtn') as HTMLButtonElement;

let userToggledServer = false;
let latestAppearance: AppearanceSettings = {
  ...DEFAULT_APPEARANCE,
  colors: { ...DEFAULT_APPEARANCE.colors },
};

const THEME_LABELS: Record<ThemeMode, string> = {
  auto: 'Tự động',
  light: 'Sáng',
  dark: 'Tối',
};

function computeOnAccent(hex: string): string {
  const m = /^#([0-9a-fA-F]{6})$/.exec(hex.trim());
  if (!m) return '#FFFFFF';
  const raw = m[1];
  const lin = (c: number): number => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  const r = lin(parseInt(raw.slice(0, 2), 16));
  const g = lin(parseInt(raw.slice(2, 4), 16));
  const b = lin(parseInt(raw.slice(4, 6), 16));
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return lum > 0.45 ? '#0F172A' : '#FFFFFF';
}

function applyAppearanceToDom(app: AppearanceSettings): void {
  const root = document.documentElement;
  root.dataset.theme = app.theme;
  root.dataset.indicatorSize = app.indicatorSize;
  root.dataset.indicatorShape = app.indicatorShape;

  root.style.setProperty('--accent', app.accentColor);
  root.style.setProperty('--on-accent', computeOnAccent(app.accentColor));
  root.style.setProperty('--dot-neg', app.colors.sentNeg);
  root.style.setProperty('--dot-neu', app.colors.sentNeu);
  root.style.setProperty('--dot-pos', app.colors.sentPos);
  root.style.setProperty('--tox-0', app.colors.tox0);
  root.style.setProperty('--tox-1', app.colors.tox1);
  root.style.setProperty('--tox-2', app.colors.tox2);
  root.style.setProperty('--tox-3', app.colors.tox3);

  themeSummaryText.textContent = THEME_LABELS[app.theme];
  accentHexText.textContent = app.accentColor.toUpperCase();

  for (const r of themeRadios) r.checked = r.value === app.theme;
  for (const r of sizeRadios) r.checked = r.value === app.indicatorSize;
  for (const r of shapeRadios) r.checked = r.value === app.indicatorShape;

  if (document.activeElement !== accentColorInput) {
    accentColorInput.value = app.accentColor.toLowerCase();
  }
  for (const [input, key] of indicatorColorInputs) {
    if (document.activeElement !== input) {
      input.value = app.colors[key].toLowerCase();
    }
  }
}

function formatMb(bytes?: number): string {
  if (!bytes) return '18.3 MB';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function sendMsg<T>(msg: unknown): Promise<T> {
  return chrome.runtime.sendMessage(msg) as Promise<T>;
}

function renderStatus(payload: ExtensionStatusPayload, checkingNow = false): void {
  const { settings, connection, connectionError, health, localModel } = payload;

  latestAppearance = settings.appearance ?? DEFAULT_APPEARANCE;
  applyAppearanceToDom(latestAppearance);

  enabledToggle.checked = settings.enabled;
  appShell.classList.toggle('is-disabled', !settings.enabled);

  for (const r of modelRadios) {
    r.checked = r.value === settings.model;
  }

  showSentimentCheck.checked = settings.showSentimentTag;
  showToxicityCheck.checked = settings.showToxicityTag;
  blurThresholdSelect.value = String(settings.blurThreshold);

  if (document.activeElement !== serverUrlInput) {
    serverUrlInput.value = settings.serverUrl;
  }
  if (document.activeElement !== apiKeyInput) {
    apiKeyInput.value = settings.apiKey;
  }

  // Connection status indicator + alert (only warn if server-based model is failing)
  const effectiveConn = checkingNow ? 'checking' : connection;
  connectionPill.dataset.state = effectiveConn;
  const connText: Record<typeof effectiveConn, string> = {
    online: 'Online',
    offline: 'Offline',
    unauthorized: 'Lỗi Key',
    unconfigured: 'Chưa cài',
    checking: '...',
  };
  connectionPill.textContent = connText[effectiveConn];

  const usingServerModel = settings.model !== 'tfidf_local';
  if (usingServerModel && effectiveConn !== 'online' && effectiveConn !== 'checking') {
    connectionAlert.hidden = false;
    delete connectionAlert.dataset.level;
    connectionAlert.textContent =
      connectionError ??
      'Server đang offline hoặc chưa xác thực. Model đã chọn sẽ không tự chuyển về Local.';
  } else {
    connectionAlert.hidden = true;
  }

  if (!userToggledServer) {
    serverDetails.open =
      usingServerModel &&
      (effectiveConn === 'offline' ||
        effectiveConn === 'unauthorized' ||
        effectiveConn === 'unconfigured');
  }

  // Local TF-IDF panel (progressive disclosure)
  localBox.hidden = !(
    settings.model === 'tfidf_local' ||
    localModel.downloading ||
    Boolean(localModel.error)
  );
  if (localModel.downloading) {
    localStatusText.textContent = 'Đang tải...';
    downloadProgressWrap.hidden = false;
    downloadProgressFill.style.transform = `scaleX(${Math.max(0, Math.min(1, localModel.progress / 100))})`;
    downloadProgressText.textContent = `${localModel.progress}%`;
    downloadTfidfBtn.disabled = true;
    deleteTfidfBtn.hidden = true;
  } else if (localModel.downloaded) {
    localStatusText.textContent = `Đã lưu (${formatMb(localModel.sizeBytes)})`;
    downloadProgressWrap.hidden = true;
    downloadTfidfBtn.disabled = false;
    downloadTfidfBtn.textContent = 'Tải lại';
    deleteTfidfBtn.hidden = false;
  } else {
    localStatusText.textContent = 'Chưa tải (~18 MB)';
    downloadProgressWrap.hidden = true;
    downloadTfidfBtn.disabled = false;
    downloadTfidfBtn.textContent = 'Tải về';
    deleteTfidfBtn.hidden = true;
  }

  if (localModel.error) {
    localErrorText.hidden = false;
    localErrorText.textContent = localModel.error;
  } else {
    localErrorText.hidden = true;
  }

  if (health) {
    const bbState = health.models.bamibert_available
      ? health.models.bamibert_loaded
        ? 'BamiBERT đang chạy'
        : 'BamiBERT sẵn sàng'
      : 'BamiBERT tắt';
    serverMetaText.textContent = `OOV: ${health.oov.learned_count} · ${bbState}`;
  } else {
    serverMetaText.textContent = connectionError ?? 'Chưa kết nối tới máy chủ';
  }
}

async function updateSettings(patch: Partial<ExtensionSettings>): Promise<void> {
  const payload = await sendMsg<ExtensionStatusPayload>({
    type: 'UPDATE_SETTINGS',
    patch,
  });
  renderStatus(payload);
}

enabledToggle.addEventListener('change', () => {
  void updateSettings({ enabled: enabledToggle.checked });
});

for (const radio of modelRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      void updateSettings({ model: radio.value as ModelMode });
    }
  });
}

showSentimentCheck.addEventListener('change', () => {
  void updateSettings({ showSentimentTag: showSentimentCheck.checked });
});

showToxicityCheck.addEventListener('change', () => {
  void updateSettings({ showToxicityTag: showToxicityCheck.checked });
});

blurThresholdSelect.addEventListener('change', () => {
  void updateSettings({
    blurThreshold: Number(blurThresholdSelect.value) as BlurThreshold,
  });
});

for (const radio of themeRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      latestAppearance = { ...latestAppearance, theme: radio.value as ThemeMode };
      applyAppearanceToDom(latestAppearance);
      void updateSettings({ appearance: latestAppearance });
    }
  });
}

for (const radio of sizeRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      latestAppearance = { ...latestAppearance, indicatorSize: radio.value as IndicatorSize };
      applyAppearanceToDom(latestAppearance);
      void updateSettings({ appearance: latestAppearance });
    }
  });
}

for (const radio of shapeRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      latestAppearance = { ...latestAppearance, indicatorShape: radio.value as IndicatorShape };
      applyAppearanceToDom(latestAppearance);
      void updateSettings({ appearance: latestAppearance });
    }
  });
}

accentColorInput.addEventListener('input', () => {
  latestAppearance = {
    ...latestAppearance,
    accentColor: accentColorInput.value.toUpperCase(),
  };
  applyAppearanceToDom(latestAppearance);
});

accentColorInput.addEventListener('change', () => {
  latestAppearance = {
    ...latestAppearance,
    accentColor: accentColorInput.value.toUpperCase(),
  };
  applyAppearanceToDom(latestAppearance);
  void updateSettings({ appearance: latestAppearance });
});

for (const [input, key] of indicatorColorInputs) {
  input.addEventListener('input', () => {
    latestAppearance = {
      ...latestAppearance,
      colors: { ...latestAppearance.colors, [key]: input.value.toUpperCase() },
    };
    applyAppearanceToDom(latestAppearance);
  });
  input.addEventListener('change', () => {
    latestAppearance = {
      ...latestAppearance,
      colors: { ...latestAppearance.colors, [key]: input.value.toUpperCase() },
    };
    applyAppearanceToDom(latestAppearance);
    void updateSettings({ appearance: latestAppearance });
  });
}

resetAppearanceBtn.addEventListener('click', () => {
  latestAppearance = {
    ...DEFAULT_APPEARANCE,
    colors: { ...DEFAULT_APPEARANCE.colors },
  };
  applyAppearanceToDom(latestAppearance);
  void updateSettings({ appearance: latestAppearance });
});

toggleKeyBtn.addEventListener('click', () => {
  const isPass = apiKeyInput.type === 'password';
  apiKeyInput.type = isPass ? 'text' : 'password';
  toggleKeyBtn.textContent = isPass ? 'Ẩn' : 'Hiện';
});

serverSummary.addEventListener('click', () => {
  userToggledServer = true;
});

serverForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  void (async () => {
    testConnBtn.disabled = true;
    connectionPill.dataset.state = 'checking';
    connectionPill.textContent = '...';
    try {
      const payload = await sendMsg<ExtensionStatusPayload>({
        type: 'UPDATE_SETTINGS',
        patch: {
          serverUrl: serverUrlInput.value,
          apiKey: apiKeyInput.value,
        },
      });
      renderStatus(payload);
    } finally {
      testConnBtn.disabled = false;
    }
  })();
});

downloadTfidfBtn.addEventListener('click', () => {
  void (async () => {
    downloadTfidfBtn.disabled = true;
    downloadProgressWrap.hidden = false;
    downloadProgressFill.style.transform = 'scaleX(0.02)';
    downloadProgressText.textContent = '2%';
    const saved = await sendMsg<ExtensionStatusPayload>({
      type: 'UPDATE_SETTINGS',
      patch: {
        serverUrl: serverUrlInput.value,
        apiKey: apiKeyInput.value,
      },
    });
    renderStatus(saved);
    const payload = await sendMsg<ExtensionStatusPayload>({
      type: 'DOWNLOAD_TFIDF',
    });
    renderStatus(payload);
  })();
});

deleteTfidfBtn.addEventListener('click', () => {
  void (async () => {
    const payload = await sendMsg<ExtensionStatusPayload>({
      type: 'DELETE_TFIDF',
    });
    renderStatus(payload);
  })();
});

chrome.runtime.onMessage.addListener((msg: { type?: string; progress?: number }) => {
  if (msg.type === 'DOWNLOAD_PROGRESS' && typeof msg.progress === 'number') {
    downloadProgressWrap.hidden = false;
    downloadProgressFill.style.transform = `scaleX(${Math.max(0, Math.min(1, msg.progress / 100))})`;
    downloadProgressText.textContent = `${msg.progress}%`;
  }
});

async function init(): Promise<void> {
  if (typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) {
    return;
  }
  const initial = await sendMsg<ExtensionStatusPayload>({ type: 'GET_STATUS' });
  renderStatus(initial, true);
  const checked = await sendMsg<ExtensionStatusPayload>({ type: 'CHECK_HEALTH' });
  renderStatus(checked, false);
}

void init();
