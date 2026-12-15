import { DurableObject } from 'cloudflare:workers';

export interface Env {
  TUNNEL: DurableObjectNamespace<TunnelRelay>;
  ASSETS?: Fetcher;
  RELAY_SECRET: string;
  API_KEY?: string;
  TFIDF_ASSETS_BASE_URL?: string;
}

interface TunnelRequestEnvelope {
  id: string;
  method: string;
  path: string;
  headers: Record<string, string>;
  body_b64: string;
}

interface TunnelResponseEnvelope {
  id: string;
  status: number;
  headers: Record<string, string>;
  body_b64: string;
}

const REQUEST_TIMEOUT_MS = 65_000;
const TFIDF_FILE_MAP: Record<string, { file: string; contentType: string }> = {
  '/v1/assets/tfidf/meta': { file: 'tfidf_meta.json', contentType: 'application/json; charset=utf-8' },
  '/v1/assets/tfidf/vocab': { file: 'tfidf_vocab.bin', contentType: 'application/octet-stream' },
  '/v1/assets/tfidf/weights': { file: 'tfidf_weights.bin', contentType: 'application/octet-stream' },
};

export function corsHeaders(): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, X-API-Key',
  };
}

export function withCors(res: Response): Response {
  const headers = new Headers(res.headers);
  for (const [k, v] of Object.entries(corsHeaders())) {
    headers.set(k, v);
  }
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

export function jsonError(status: number, error: string): Response {
  return new Response(JSON.stringify({ error }), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...corsHeaders(),
    },
  });
}

export function constantTimeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ba = enc.encode(a);
  const bb = enc.encode(b);
  if (ba.length === 0 || ba.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ba.length; i++) {
    diff |= ba[i] ^ bb[i];
  }
  return diff === 0;
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function base64ToBytes(b64: string): Uint8Array {
  if (!b64) return new Uint8Array(0);
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

async function handleTfidfStaticProxy(
  request: Request,
  env: Env,
  pathname: string,
): Promise<Response | null> {
  const asset = TFIDF_FILE_MAP[pathname];
  if (!asset) return null;

  const base = (env.TFIDF_ASSETS_BASE_URL ?? '').trim().replace(/\/+$/, '');
  const hasStatic = Boolean(base) || Boolean(env.ASSETS);
  if (!hasStatic) {
    // Allow small meta JSON (~3.8 KB) through tunnel when static CDN isn't configured
    if (pathname === '/v1/assets/tfidf/meta') return null;

    // Protect binary asset endpoint with API_KEY even before returning 503 guidance
    const expectedKey = (env.API_KEY ?? '').trim();
    const providedKey = (request.headers.get('x-api-key') ?? '').trim();
    if (!expectedKey || !constantTimeEqual(providedKey, expectedKey)) {
      return jsonError(401, 'unauthorized');
    }
    return jsonError(
      503,
      'TFIDF_ASSETS_BASE_URL is not configured on relay; host tfidf_vocab.bin & tfidf_weights.bin on Cloudflare Pages or GitHub Releases',
    );
  }

  const expectedKey = (env.API_KEY ?? '').trim();
  const providedKey = (request.headers.get('x-api-key') ?? '').trim();
  if (!expectedKey || !constantTimeEqual(providedKey, expectedKey)) {
    return jsonError(401, 'unauthorized');
  }

  const upstream = base
    ? await fetch(`${base}/${asset.file}`, {
        headers: { 'User-Agent': 'nt120-api-relay' },
      })
    : await env.ASSETS!.fetch(
        new Request(new URL(`/${asset.file}`, request.url), { method: 'GET' }),
      );
  if (!upstream.ok) {
    return jsonError(502, `upstream TF-IDF asset fetch failed: HTTP ${upstream.status}`);
  }

  const headers = new Headers(corsHeaders());
  headers.set('Content-Type', asset.contentType);
  if (!upstream.headers.get('content-encoding')) {
    const len = upstream.headers.get('content-length');
    if (len) headers.set('Content-Length', len);
  }
  headers.set('Cache-Control', 'public, max-age=86400');
  return new Response(upstream.body, { status: 200, headers });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: corsHeaders() });
    }

    const url = new URL(request.url);
    if (url.pathname === '/_tunnel') {
      const auth = request.headers.get('authorization') ?? '';
      const token = auth.startsWith('Bearer ') ? auth.slice(7).trim() : '';
      const secret = (env.RELAY_SECRET ?? '').trim();
      if (!secret || !constantTimeEqual(token, secret)) {
        return jsonError(401, 'unauthorized tunnel');
      }
      const stub = env.TUNNEL.get(env.TUNNEL.idFromName('primary'));
      return stub.fetch(request);
    }

    if (request.method === 'GET' && url.pathname in TFIDF_FILE_MAP) {
      const staticRes = await handleTfidfStaticProxy(request, env, url.pathname);
      if (staticRes) return staticRes;
    }

    const stub = env.TUNNEL.get(env.TUNNEL.idFromName('primary'));
    const res = await stub.fetch(request);
    return res.status === 101 ? res : withCors(res);
  },
};

interface PendingRequest {
  resolve: (res: Response) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class TunnelRelay extends DurableObject<Env> {
  private readonly pending = new Map<string, PendingRequest>();

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    // Keepalive "ping" -> "pong" handled at edge without waking hibernated DO
    this.ctx.setWebSocketAutoResponse(new WebSocketRequestResponsePair('ping', 'pong'));
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);

    if (url.pathname === '/_tunnel') {
      if (request.headers.get('upgrade')?.toLowerCase() !== 'websocket') {
        return jsonError(426, 'expected websocket upgrade');
      }
      for (const existing of this.ctx.getWebSockets()) {
        try {
          existing.close(1000, 'replaced');
        } catch {
          // ignore close errors on stale sockets
        }
      }
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      this.ctx.acceptWebSocket(server);
      return new Response(null, { status: 101, webSocket: client });
    }

    const sockets = this.ctx.getWebSockets();
    const active = sockets[sockets.length - 1];
    if (!active) {
      return jsonError(502, 'backend tunnel offline');
    }

    const id = crypto.randomUUID();
    const headers: Record<string, string> = {};
    request.headers.forEach((v, k) => {
      headers[k] = v;
    });
    const bodyBytes = new Uint8Array(await request.arrayBuffer());
    const envelope: TunnelRequestEnvelope = {
      id,
      method: request.method,
      path: `${url.pathname}${url.search}`,
      headers,
      body_b64: bytesToBase64(bodyBytes),
    };

    return new Promise<Response>((resolve) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        resolve(jsonError(504, 'backend tunnel request timeout'));
      }, REQUEST_TIMEOUT_MS);

      this.pending.set(id, { resolve, timer });
      try {
        active.send(JSON.stringify(envelope));
      } catch {
        clearTimeout(timer);
        this.pending.delete(id);
        resolve(jsonError(502, 'failed sending to backend tunnel'));
      }
    });
  }

  async webSocketMessage(_ws: WebSocket, message: string | ArrayBuffer): Promise<void> {
    if (typeof message !== 'string') return;
    let payload: TunnelResponseEnvelope;
    try {
      payload = JSON.parse(message) as TunnelResponseEnvelope;
    } catch {
      return;
    }

    const waiter = this.pending.get(payload.id);
    if (!waiter) return;
    clearTimeout(waiter.timer);
    this.pending.delete(payload.id);

    const outHeaders = new Headers();
    for (const [k, v] of Object.entries(payload.headers ?? {})) {
      if (k.toLowerCase() !== 'transfer-encoding') {
        outHeaders.set(k, v);
      }
    }
    const raw = base64ToBytes(payload.body_b64 ?? '');
    const body = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
    waiter.resolve(new Response(body, { status: payload.status ?? 200, headers: outHeaders }));
  }

  async webSocketClose(ws: WebSocket, _code: number, _reason: string): Promise<void> {
    this.failPendingIfNoSockets(ws);
  }

  async webSocketError(ws: WebSocket): Promise<void> {
    this.failPendingIfNoSockets(ws);
  }

  private failPendingIfNoSockets(closedWs: WebSocket): void {
    const remaining = this.ctx.getWebSockets().filter((s) => s !== closedWs);
    if (remaining.length > 0) return;
    for (const [id, waiter] of this.pending.entries()) {
      clearTimeout(waiter.timer);
      this.pending.delete(id);
      waiter.resolve(jsonError(502, 'backend tunnel disconnected'));
    }
  }
}
