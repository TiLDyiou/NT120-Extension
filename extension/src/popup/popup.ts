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

const appearanceDetails = document.getElementById('appearanceDetails') as HTMLDetailsElement;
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
const accentColorInput = document.getElementById('accentColorInput') as HTMLButtonElement;
const accentHexText = document.getElementById('accentHexText') as HTMLElement;
const resetAppearanceBtn = document.getElementById('resetAppearanceBtn') as HTMLButtonElement;

const colorPickerPanel = document.getElementById('colorPickerPanel') as HTMLElement;
const cpTitle = document.getElementById('cpTitle') as HTMLElement;
const cpCloseBtn = document.getElementById('cpCloseBtn') as HTMLButtonElement;
const cpSv = document.getElementById('cpSv') as HTMLElement;
const cpSvThumb = document.getElementById('cpSvThumb') as HTMLElement;
const cpHue = document.getElementById('cpHue') as HTMLInputElement;
const cpPresets = document.getElementById('cpPresets') as HTMLElement;
const cpPreview = document.getElementById('cpPreview') as HTMLElement;
const cpHexInput = document.getElementById('cpHexInput') as HTMLInputElement;

const indicatorColorInputs: Array<[HTMLButtonElement, keyof IndicatorColors]> = [
  [document.getElementById('colorSentNeg') as HTMLButtonElement, 'sentNeg'],
  [document.getElementById('colorSentNeu') as HTMLButtonElement, 'sentNeu'],
  [document.getElementById('colorSentPos') as HTMLButtonElement, 'sentPos'],
  [document.getElementById('colorTox0') as HTMLButtonElement, 'tox0'],
  [document.getElementById('colorTox1') as HTMLButtonElement, 'tox1'],
  [document.getElementById('colorTox2') as HTMLButtonElement, 'tox2'],
  [document.getElementById('colorTox3') as HTMLButtonElement, 'tox3'],
];

const allColorButtons: HTMLButtonElement[] = [
  accentColorInput,
  ...indicatorColorInputs.map(([btn]) => btn),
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

type ColorTarget = 'accent' | keyof IndicatorColors;

const ACCENT_PRESETS = [
  '#0369A1',
  '#2563EB',
  '#7C3AED',
  '#0D9488',
  '#15803D',
  '#D97706',
  '#DC2626',
  '#E11D48',
];
const INDICATOR_PRESETS = [
  '#DC2626',
  '#64748B',
  '#15803D',
  '#0D9488',
  '#B57C00',
  '#D95300',
  '#E11D48',
  '#2563EB',
];

let activeColorTarget: ColorTarget | null = null;
let activeColorButton: HTMLButtonElement | null = null;
let pickerState = { h: 201, s: 0.98, v: 0.63 };
let draggingSv = false;

function hexToHsv(hex: string): { h: number; s: number; v: number } {
  const clean = hex.trim().replace(/^#/, '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return { h: 201, s: 0.98, v: 0.63 };
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  const v = max;
  const s = max === 0 ? 0 : d / max;
  let h = 0;
  if (d !== 0) {
    if (max === r) h = 60 * (((g - b) / d) % 6);
    else if (max === g) h = 60 * ((b - r) / d + 2);
    else h = 60 * ((r - g) / d + 4);
    if (h < 0) h += 360;
  }
  return { h, s, v };
}

function hsvToHex(h: number, s: number, v: number): string {
  const hue = ((h % 360) + 360) % 360;
  const sat = Math.max(0, Math.min(1, s));
  const val = Math.max(0, Math.min(1, v));
  const c = val * sat;
  const x = c * (1 - Math.abs(((hue / 60) % 2) - 1));
  const m = val - c;
  const sector = Math.floor(hue / 60);
  const rgb = [
    [c, x, 0],
    [x, c, 0],
    [0, c, x],
    [0, x, c],
    [x, 0, c],
    [c, 0, x],
  ][sector] ?? [c, 0, x];
  return (
    '#' +
    rgb
      .map((n) =>
        Math.round((n + m) * 255)
          .toString(16)
          .padStart(2, '0')
          .toUpperCase(),
      )
      .join('')
  );
}

function parseHexInput(raw: string): string | null {
  const cleaned = raw.trim().replace(/^#/, '');
  return /^[0-9a-fA-F]{6}$/.test(cleaned) ? `#${cleaned.toUpperCase()}` : null;
}

function getTargetHex(target: ColorTarget): string {
  return (
    target === 'accent' ? latestAppearance.accentColor : latestAppearance.colors[target]
  ).toUpperCase();
}

function setTargetHex(target: ColorTarget, hex: string): void {
  const upper = hex.toUpperCase();
  if (target === 'accent') {
    latestAppearance = { ...latestAppearance, accentColor: upper };
  } else {
    latestAppearance = {
      ...latestAppearance,
      colors: { ...latestAppearance.colors, [target]: upper },
    };
  }
}

function syncPickerUi(hex: string, syncHexField: boolean): void {
  const upper = hex.toUpperCase();
  cpSv.style.setProperty('--cp-hue', String(Math.round(pickerState.h)));
  cpSvThumb.style.left = `${(pickerState.s * 100).toFixed(2)}%`;
  cpSvThumb.style.top = `${((1 - pickerState.v) * 100).toFixed(2)}%`;
  cpHue.value = String(Math.round(pickerState.h));
  cpPreview.style.setProperty('--preview-color', upper);
  if (syncHexField && document.activeElement !== cpHexInput) {
    cpHexInput.value = upper;
  }
  for (const presetBtn of Array.from(cpPresets.querySelectorAll<HTMLButtonElement>('.cp-preset'))) {
    presetBtn.classList.toggle('is-selected', presetBtn.dataset.hex === upper);
  }
}

function applyAppearanceToDom(app: AppearanceSettings, syncHexField = true): void {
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

  accentColorInput.style.setProperty('--swatch-color', app.accentColor);
  for (const [btn, key] of indicatorColorInputs) {
    btn.style.setProperty('--swatch-color', app.colors[key]);
  }
  if (!colorPickerPanel.hidden && activeColorTarget) {
    syncPickerUi(getTargetHex(activeColorTarget), syncHexField);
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

function applyColorChange(hex: string, persist: boolean, syncHexField = true): void {
  if (!activeColorTarget) return;
  setTargetHex(activeColorTarget, hex);
  applyAppearanceToDom(latestAppearance, syncHexField);
  if (persist) {
    void updateSettings({ appearance: latestAppearance });
  }
}

function renderPresets(target: ColorTarget): void {
  const palette = target === 'accent' ? ACCENT_PRESETS : INDICATOR_PRESETS;
  const frag = document.createDocumentFragment();
  for (const hex of palette) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cp-preset';
    btn.dataset.hex = hex;
    btn.title = hex;
    btn.setAttribute('aria-label', `Chọn màu ${hex}`);
    btn.style.setProperty('--preset-color', hex);
    frag.appendChild(btn);
  }
  cpPresets.replaceChildren(frag);
}

function closeColorPicker(restoreFocus = false): void {
  if (colorPickerPanel.hidden) return;
  colorPickerPanel.hidden = true;
  const prevBtn = activeColorButton;
  if (prevBtn) {
    prevBtn.classList.remove('is-active');
    prevBtn.setAttribute('aria-expanded', 'false');
  }
  activeColorTarget = null;
  activeColorButton = null;
  draggingSv = false;
  if (restoreFocus && prevBtn) {
    prevBtn.focus();
  }
}

function openColorPicker(btn: HTMLButtonElement): void {
  const target = btn.dataset.colorTarget as ColorTarget | undefined;
  if (!target) return;
  if (activeColorButton === btn && !colorPickerPanel.hidden) {
    closeColorPicker(false);
    return;
  }

  if (activeColorButton) {
    activeColorButton.classList.remove('is-active');
    activeColorButton.setAttribute('aria-expanded', 'false');
  }

  btn.closest('.inline-row')?.insertAdjacentElement('afterend', colorPickerPanel);
  activeColorTarget = target;
  activeColorButton = btn;
  btn.classList.add('is-active');
  btn.setAttribute('aria-expanded', 'true');

  cpTitle.textContent = btn.dataset.colorLabel ?? 'Chọn màu';
  const currentHex = getTargetHex(target);
  pickerState = hexToHsv(currentHex);
  renderPresets(target);
  colorPickerPanel.hidden = false;
  syncPickerUi(currentHex, true);
  cpHexInput.value = currentHex;
  colorPickerPanel.scrollIntoView({ block: 'nearest' });
}

function updateFromSvPointer(ev: PointerEvent, persist: boolean): void {
  const rect = cpSv.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  pickerState.s = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  pickerState.v = Math.max(0, Math.min(1, 1 - (ev.clientY - rect.top) / rect.height));
  applyColorChange(hsvToHex(pickerState.h, pickerState.s, pickerState.v), persist);
}

for (const btn of allColorButtons) {
  btn.addEventListener('click', () => openColorPicker(btn));
}

cpSv.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0 || !activeColorTarget) return;
  draggingSv = true;
  cpSv.setPointerCapture(ev.pointerId);
  updateFromSvPointer(ev, false);
});

cpSv.addEventListener('pointermove', (ev) => {
  if (!draggingSv || !activeColorTarget) return;
  updateFromSvPointer(ev, false);
});

cpSv.addEventListener('pointerup', (ev) => {
  if (!draggingSv || !activeColorTarget) return;
  draggingSv = false;
  updateFromSvPointer(ev, true);
});

cpSv.addEventListener('pointercancel', () => {
  if (!draggingSv || !activeColorTarget) return;
  draggingSv = false;
  applyColorChange(getTargetHex(activeColorTarget), true);
});

cpHue.addEventListener('input', () => {
  pickerState.h = Number(cpHue.value);
  applyColorChange(hsvToHex(pickerState.h, pickerState.s, pickerState.v), false);
});

cpHue.addEventListener('change', () => {
  pickerState.h = Number(cpHue.value);
  applyColorChange(hsvToHex(pickerState.h, pickerState.s, pickerState.v), true);
});

cpPresets.addEventListener('click', (ev) => {
  const btn = (ev.target as HTMLElement | null)?.closest<HTMLButtonElement>('.cp-preset');
  const hex = btn?.dataset.hex;
  if (!hex || !activeColorTarget) return;
  const hsv = hexToHsv(hex);
  if (hsv.s > 0) pickerState.h = hsv.h;
  pickerState.s = hsv.s;
  pickerState.v = hsv.v;
  applyColorChange(hex, true);
});

cpHexInput.addEventListener('input', () => {
  const hex = parseHexInput(cpHexInput.value);
  if (!hex || !activeColorTarget) return;
  const hsv = hexToHsv(hex);
  if (hsv.s > 0) pickerState.h = hsv.h;
  pickerState.s = hsv.s;
  pickerState.v = hsv.v;
  applyColorChange(hex, false, false);
});

function commitHexInput(): void {
  if (!activeColorTarget) return;
  const hex = parseHexInput(cpHexInput.value);
  if (hex) {
    const hsv = hexToHsv(hex);
    if (hsv.s > 0) pickerState.h = hsv.h;
    pickerState.s = hsv.s;
    pickerState.v = hsv.v;
    cpHexInput.value = hex;
    applyColorChange(hex, true);
  } else {
    cpHexInput.value = getTargetHex(activeColorTarget);
  }
}

cpHexInput.addEventListener('change', commitHexInput);
cpHexInput.addEventListener('blur', commitHexInput);
cpHexInput.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    cpHexInput.blur();
  }
});

cpCloseBtn.addEventListener('click', () => closeColorPicker(true));

document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && !colorPickerPanel.hidden) {
    ev.preventDefault();
    closeColorPicker(true);
  }
});

appearanceDetails.addEventListener('toggle', () => {
  if (!appearanceDetails.open) {
    closeColorPicker(false);
  }
});

resetAppearanceBtn.addEventListener('click', () => {
  latestAppearance = {
    ...DEFAULT_APPEARANCE,
    colors: { ...DEFAULT_APPEARANCE.colors },
  };
  if (!colorPickerPanel.hidden && activeColorTarget) {
    pickerState = hexToHsv(getTargetHex(activeColorTarget));
  }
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
