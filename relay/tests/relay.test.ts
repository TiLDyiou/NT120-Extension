import { describe, expect, it, vi } from 'vitest';

vi.mock('cloudflare:workers', () => {
  class MockDurableObject<E = unknown> {
    protected ctx: unknown;
    protected env: E;
    constructor(ctx: unknown, env: E) {
      this.ctx = ctx;
      this.env = env;
    }
  }
  return {
    DurableObject: MockDurableObject,
  };
});

vi.stubGlobal(
  'WebSocketRequestResponsePair',
  class {
    constructor(
      public request: string,
      public response: string,
    ) {}
  },
);

import worker, {
  base64ToBytes,
  bytesToBase64,
  constantTimeEqual,
  TunnelRelay,
  type Env,
} from '../src/index';

function makeEnv(overrides: Partial<Env> = {}): Env {
  const stub = {
    fetch: vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ status: 'ok' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    ),
  };
  return {
    RELAY_SECRET: 'tunnel-secret-123',
    API_KEY: 'api-key-456',
    TFIDF_ASSETS_BASE_URL: '',
    TUNNEL: {
      idFromName: vi.fn().mockReturnValue('id-primary'),
      get: vi.fn().mockReturnValue(stub),
    } as unknown as Env['TUNNEL'],
    ...overrides,
  };
}

describe('Cloudflare Worker edge routing', () => {
  it('answers OPTIONS preflight with CORS headers immediately', async () => {
    const res = await worker.fetch(
      new Request('https://relay.example.com/v1/classify', { method: 'OPTIONS' }),
      makeEnv(),
    );
    expect(res.status).toBe(204);
    expect(res.headers.get('Access-Control-Allow-Origin')).toBe('*');
    expect(res.headers.get('Access-Control-Allow-Headers')).toContain('X-API-Key');
  });

  it('rejects /_tunnel when RELAY_SECRET is missing or wrong', async () => {
    const env = makeEnv();
    const res1 = await worker.fetch(
      new Request('https://relay.example.com/_tunnel'),
      env,
    );
    expect(res1.status).toBe(401);

    const res2 = await worker.fetch(
      new Request('https://relay.example.com/_tunnel', {
        headers: { Authorization: 'Bearer wrong-secret' },
      }),
      env,
    );
    expect(res2.status).toBe(401);

    const res3 = await worker.fetch(
      new Request('https://relay.example.com/_tunnel', {
        headers: { Authorization: 'Bearer tunnel-secret-123' },
      }),
      env,
    );
    expect(res3.status).toBe(200);
  });

  it('protects static TF-IDF assets with X-API-Key and streams from TFIDF_ASSETS_BASE_URL', async () => {
    const env = makeEnv({ TFIDF_ASSETS_BASE_URL: 'https://cdn.example.com/tfidf' });

    const unauth = await worker.fetch(
      new Request('https://relay.example.com/v1/assets/tfidf/vocab'),
      env,
    );
    expect(unauth.status).toBe(401);

    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(new Uint8Array([1, 2, 3, 4]), {
        status: 200,
        headers: { 'content-length': '4' },
      }),
    ) as unknown as typeof fetch;

    try {
      const ok = await worker.fetch(
        new Request('https://relay.example.com/v1/assets/tfidf/vocab', {
          headers: { 'X-API-Key': 'api-key-456' },
        }),
        env,
      );
      expect(ok.status).toBe(200);
      expect(ok.headers.get('Content-Type')).toBe('application/octet-stream');
      expect(ok.headers.get('Access-Control-Allow-Origin')).toBe('*');
      expect(new Uint8Array(await ok.arrayBuffer())).toEqual(new Uint8Array([1, 2, 3, 4]));
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('protects static TF-IDF assets with X-API-Key and serves from ASSETS binding when TFIDF_ASSETS_BASE_URL is empty', async () => {
    const assetsFetch = vi.fn(async (input: RequestInfo | URL) => {
      const reqUrl = new URL(typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url);
      if (reqUrl.pathname === '/tfidf_vocab.bin') {
        return new Response(new Uint8Array([10, 20, 30, 40]), {
          status: 200,
          headers: { 'content-length': '4' },
        });
      }
      if (reqUrl.pathname === '/tfidf_meta.json') {
        return new Response(JSON.stringify({ version: 'nt120-tfidf-v1' }), {
          status: 200,
          headers: { 'content-length': '28' },
        });
      }
      return new Response('Not found', { status: 404 });
    });

    const env = makeEnv({
      TFIDF_ASSETS_BASE_URL: '',
      ASSETS: { fetch: assetsFetch } as unknown as Env['ASSETS'],
    });

    const unauth = await worker.fetch(
      new Request('https://relay.example.com/v1/assets/tfidf/vocab'),
      env,
    );
    expect(unauth.status).toBe(401);
    expect(assetsFetch).not.toHaveBeenCalled();

    const vocabRes = await worker.fetch(
      new Request('https://relay.example.com/v1/assets/tfidf/vocab', {
        headers: { 'X-API-Key': 'api-key-456' },
      }),
      env,
    );
    expect(vocabRes.status).toBe(200);
    expect(vocabRes.headers.get('Content-Type')).toBe('application/octet-stream');
    expect(vocabRes.headers.get('Access-Control-Allow-Origin')).toBe('*');
    expect(new Uint8Array(await vocabRes.arrayBuffer())).toEqual(new Uint8Array([10, 20, 30, 40]));

    const metaRes = await worker.fetch(
      new Request('https://relay.example.com/v1/assets/tfidf/meta', {
        headers: { 'X-API-Key': 'api-key-456' },
      }),
      env,
    );
    expect(metaRes.status).toBe(200);
    expect(metaRes.headers.get('Content-Type')).toBe('application/json; charset=utf-8');
    expect(await metaRes.json()).toEqual({ version: 'nt120-tfidf-v1' });
    expect(assetsFetch).toHaveBeenCalledTimes(2);
  });
});

describe('TunnelRelay Durable Object', () => {
  it('returns 502 when no tunnel WebSocket is connected and relays JSON RPC when connected', async () => {
    const sockets: Array<{ send: ReturnType<typeof vi.fn>; close: ReturnType<typeof vi.fn> }> = [];
    const ctx = {
      setWebSocketAutoResponse: vi.fn(),
      getWebSockets: () => sockets,
      acceptWebSocket: vi.fn(),
    } as unknown as DurableObjectState;

    const relay = new TunnelRelay(ctx, makeEnv());

    // Offline -> 502
    const offline = await relay.fetch(new Request('https://relay.example.com/health'));
    expect(offline.status).toBe(502);

    // Simulate connected backend WebSocket
    const fakeWs = {
      send: vi.fn((raw: string) => {
        const reqEnv = JSON.parse(raw) as { id: string; method: string; path: string };
        expect(reqEnv.method).toBe('POST');
        expect(reqEnv.path).toBe('/v1/classify');
        const replyBytes = new TextEncoder().encode(JSON.stringify({ model: 'tfidf', ok: true }));
        void relay.webSocketMessage(
          fakeWs as unknown as WebSocket,
          JSON.stringify({
            id: reqEnv.id,
            status: 200,
            headers: { 'content-type': 'application/json' },
            body_b64: bytesToBase64(replyBytes),
          }),
        );
      }),
      close: vi.fn(),
    };
    sockets.push(fakeWs);

    const res = await relay.fetch(
      new Request('https://relay.example.com/v1/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-API-Key': 'api-key-456' },
        body: JSON.stringify({ model: 'tfidf', texts: ['tốt'] }),
      }),
    );
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ model: 'tfidf', ok: true });
  });

  it('base64 roundtrips and constantTimeEqual behave accurately', () => {
    const data = new Uint8Array([0, 127, 128, 255, 42]);
    expect(base64ToBytes(bytesToBase64(data))).toEqual(data);
    expect(constantTimeEqual('abc', 'abc')).toBe(true);
    expect(constantTimeEqual('abc', 'abd')).toBe(false);
    expect(constantTimeEqual('', '')).toBe(false);
  });
});
