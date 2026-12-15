import { describe, expect, it } from 'vitest';
import {
  DEFAULT_APPEARANCE,
  DEFAULT_SETTINGS,
  loadSettings,
  normalizeAppearance,
  saveSettings,
} from '../src/shared/settings';
import type { IndicatorColors } from '../src/shared/types';

describe('normalizeAppearance', () => {
  it('returns DEFAULT_APPEARANCE when input is undefined or empty', () => {
    expect(normalizeAppearance()).toEqual(DEFAULT_APPEARANCE);
    expect(normalizeAppearance({})).toEqual(DEFAULT_APPEARANCE);
  });

  it('normalizes valid hex colors to uppercase and falls back on invalid hex or enum values', () => {
    const partialColors = {
      sentNeg: '#ff00aa',
      tox0: 'not-a-hex',
      tox3: '#123',
    } as Partial<IndicatorColors>;

    const out = normalizeAppearance({
      theme: 'invalid-theme' as never,
      indicatorSize: 'xl' as never,
      indicatorShape: 'triangle' as never,
      accentColor: '#10b981',
      colors: partialColors,
    });

    expect(out.theme).toBe('auto');
    expect(out.indicatorSize).toBe('md');
    expect(out.indicatorShape).toBe('dot_bar');
    expect(out.accentColor).toBe('#10B981');
    expect(out.colors).toEqual({
      ...DEFAULT_APPEARANCE.colors,
      sentNeg: '#FF00AA',
    });
  });

  it('preserves valid custom modes and merges partial colors cleanly', () => {
    const out = normalizeAppearance({
      theme: 'dark',
      indicatorSize: 'lg',
      indicatorShape: 'squares',
      colors: { tox2: '#abcdef' },
    });

    expect(out).toEqual({
      theme: 'dark',
      accentColor: DEFAULT_APPEARANCE.accentColor,
      indicatorSize: 'lg',
      indicatorShape: 'squares',
      colors: {
        ...DEFAULT_APPEARANCE.colors,
        tox2: '#ABCDEF',
      },
    });
  });
});

describe('loadSettings & saveSettings appearance persistence', () => {
  it('upgrades legacy storage without appearance and deep-merges partial color saves', async () => {
    const store: Record<string, unknown> = {
      nt120_settings_v1: { model: 'fasttext', serverUrl: 'http://localhost:8080' },
    };
    const prevChrome = (globalThis as { chrome?: unknown }).chrome;
    (globalThis as { chrome: unknown }).chrome = {
      storage: {
        local: {
          get: async (key: string) => ({ [key]: store[key] }),
          set: async (obj: Record<string, unknown>) => {
            Object.assign(store, obj);
          },
        },
      },
    };

    try {
      const loaded = await loadSettings();
      expect(loaded.appearance).toEqual(DEFAULT_APPEARANCE);

      const saved1 = await saveSettings({
        appearance: {
          ...loaded.appearance,
          theme: 'dark',
          indicatorShape: 'dots',
          colors: { ...loaded.appearance.colors, sentPos: '#22c55e' },
        },
      });
      expect(saved1.appearance.theme).toBe('dark');
      expect(saved1.appearance.indicatorShape).toBe('dots');
      expect(saved1.appearance.colors.sentPos).toBe('#22C55E');

      // Saving a partial appearance preserves sibling custom fields
      const saved2 = await saveSettings({
        appearance: {
          accentColor: '#f59e0b',
        } as typeof DEFAULT_SETTINGS.appearance,
      });
      expect(saved2.appearance.theme).toBe('dark');
      expect(saved2.appearance.indicatorShape).toBe('dots');
      expect(saved2.appearance.accentColor).toBe('#F59E0B');
      expect(saved2.appearance.colors.sentPos).toBe('#22C55E');
    } finally {
      (globalThis as { chrome?: unknown }).chrome = prevChrome;
    }
  });
});
