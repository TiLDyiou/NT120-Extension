import type {
  ClassifyErrorReason,
  ClassifyResult,
  ConnectionState,
  RemoteModelKind,
  ServerHealth,
} from '../shared/types';
import { normalizeServerUrl } from '../shared/settings';

export type RemoteClassifyOutcome =
  | { ok: true; results: ClassifyResult[] }
  | { ok: false; reason: ClassifyErrorReason; message: string };

export interface HealthOutcome {
  connection: ConnectionState;
  health?: ServerHealth;
  error?: string;
}

export async function checkServerHealth(
  rawUrl: string,
  apiKey: string,
): Promise<HealthOutcome> {
  const serverUrl = normalizeServerUrl(rawUrl);
  if (!serverUrl) {
    return { connection: 'unconfigured', error: 'Chưa nhập URL Server' };
  }

  try {
    const res = await fetch(`${serverUrl}/health`, {
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) {
      return {
        connection: 'offline',
        error: `Server trả HTTP ${res.status}`,
      };
    }
    const health = (await res.json()) as ServerHealth;

    if (!apiKey.trim()) {
      return {
        connection: 'unconfigured',
        health,
        error: 'Thiếu API Key (server bắt buộc X-API-Key)',
      };
    }

    // Verify API key against /v1/assets/tfidf/meta (fast uncached header check)
    const authProbe = await fetch(`${serverUrl}/v1/assets/tfidf/meta`, {
      headers: { 'X-API-Key': apiKey.trim() },
      signal: AbortSignal.timeout(5000),
    });
    if (authProbe.status === 401) {
      return {
        connection: 'unauthorized',
        health,
        error: 'Sai X-API-Key (401 Unauthorized)',
      };
    }
    if (!authProbe.ok) {
      return {
        connection: 'offline',
        health,
        error: `Xác thực thất bại (HTTP ${authProbe.status})`,
      };
    }

    return { connection: 'online', health };
  } catch (err) {
    return {
      connection: 'offline',
      error:
        err instanceof Error && err.name === 'TimeoutError'
          ? 'Server phản hồi quá chậm (timeout)'
          : 'Không thể kết nối tới API Server',
    };
  }
}

export async function classifyRemote(
  rawUrl: string,
  apiKey: string,
  model: RemoteModelKind,
  texts: string[],
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteClassifyOutcome> {
  const serverUrl = normalizeServerUrl(rawUrl);
  if (!serverUrl || !apiKey.trim()) {
    return {
      ok: false,
      reason: 'unconfigured',
      message: 'Thiếu URL Server hoặc X-API-Key',
    };
  }

  const timeoutMs = model === 'bamibert' ? 60_000 : 15_000;
  try {
    const res = await fetchImpl(`${serverUrl}/v1/classify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': apiKey.trim(),
      },
      body: JSON.stringify({ model, texts }),
      signal: AbortSignal.timeout(timeoutMs),
    });

    if (res.status === 401) {
      return {
        ok: false,
        reason: 'unauthorized',
        message: 'Sai X-API-Key (401 Unauthorized)',
      };
    }
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = (await res.json()) as { error?: string };
        if (errBody.error) detail = errBody.error;
      } catch {
        // ignore JSON parse failure
      }
      return {
        ok: false,
        reason: 'server_error',
        message: `Lỗi từ server: ${detail}`,
      };
    }

    const body = (await res.json()) as { results: ClassifyResult[] };
    return { ok: true, results: body.results };
  } catch (err) {
    return {
      ok: false,
      reason: 'offline',
      message:
        err instanceof Error && err.name === 'TimeoutError'
          ? 'API Server quá thời gian chờ'
          : 'API Server đang offline hoặc mất kết nối',
    };
  }
}
