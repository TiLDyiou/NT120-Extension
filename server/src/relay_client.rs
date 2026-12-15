use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::http::{HeaderName, HeaderValue, Method, Request};
use axum::Router;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::time::{interval, sleep, Duration};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue as WsHeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{client_async_tls_with_config, MaybeTlsStream, WebSocketStream};
use tower::ServiceExt;
use tracing::{info, warn};
use url::Url;

#[derive(Debug, Deserialize, Serialize)]
struct TunnelRequestEnvelope {
    id: String,
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body_b64: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct TunnelResponseEnvelope {
    id: String,
    status: u16,
    headers: HashMap<String, String>,
    body_b64: String,
}

#[allow(deprecated)]
fn ensure_rustls_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

async fn open_http_connect_stream(
    proxy_raw: &str,
    target_host: &str,
    target_port: u16,
) -> Result<TcpStream> {
    let proxy_url = Url::parse(proxy_raw)
        .with_context(|| format!("Invalid proxy URL {proxy_raw:?}"))?;
    let proxy_host = proxy_url
        .host_str()
        .context("Proxy URL missing host")?;
    let proxy_port = proxy_url.port_or_known_default().unwrap_or(8080);

    let mut stream = TcpStream::connect((proxy_host, proxy_port))
        .await
        .with_context(|| format!("Failed connecting to proxy {proxy_host}:{proxy_port}"))?;

    let authority = format!("{target_host}:{target_port}");
    let mut req = format!(
        "CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\nProxy-Connection: keep-alive\r\n"
    );

    if !proxy_url.username().is_empty() || proxy_url.password().is_some() {
        let user = proxy_url.username();
        let pass = proxy_url.password().unwrap_or("");
        let token = B64.encode(format!("{user}:{pass}").as_bytes());
        req.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
    }
    req.push_str("\r\n");

    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut buf = Vec::with_capacity(1024);
    let mut byte = [0u8; 1];
    loop {
        if stream.read_exact(&mut byte).await.is_err() {
            bail!("Proxy closed connection during HTTP CONNECT handshake");
        }
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n\r\n") {
            break;
        }
        if buf.len() > 16 * 1024 {
            bail!("Proxy HTTP CONNECT response headers exceeded 16 KB");
        }
    }

    let head = String::from_utf8_lossy(&buf);
    let status_line = head.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if status_code != 200 {
        bail!("Proxy HTTP CONNECT rejected with: {status_line}");
    }

    Ok(stream)
}

pub async fn connect_ws_via_optional_proxy(
    relay_url: &str,
    relay_secret: &str,
    proxy_url: Option<&str>,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>> {
    ensure_rustls_provider();

    let parsed = Url::parse(relay_url)
        .with_context(|| format!("Invalid RELAY_URL {relay_url:?}"))?;
    let host = parsed.host_str().context("RELAY_URL missing host")?.to_string();
    let port = parsed.port_or_known_default().unwrap_or_else(|| {
        if parsed.scheme() == "wss" { 443 } else { 80 }
    });

    let mut ws_req = relay_url.into_client_request()?;
    let bearer = WsHeaderValue::from_str(&format!("Bearer {relay_secret}"))?;
    ws_req.headers_mut().insert("authorization", bearer);

    let tcp = match proxy_url.map(str::trim).filter(|s| !s.is_empty()) {
        Some(px) => open_http_connect_stream(px, &host, port).await?,
        None => TcpStream::connect((host.as_str(), port))
            .await
            .with_context(|| format!("Failed connecting directly to relay {host}:{port}"))?,
    };

    let (ws, _) = client_async_tls_with_config(ws_req, tcp, None, None)
        .await
        .context("WebSocket handshake with relay failed")?;
    Ok(ws)
}

async fn dispatch_to_router(router: Router, env: TunnelRequestEnvelope) -> TunnelResponseEnvelope {
    let method = Method::from_bytes(env.method.as_bytes()).unwrap_or(Method::GET);
    let body_bytes = B64.decode(env.body_b64.as_bytes()).unwrap_or_default();

    let mut builder = Request::builder().method(method).uri(&env.path);
    for (k, v) in &env.headers {
        let lower = k.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host" | "connection" | "content-length" | "transfer-encoding" | "upgrade"
        ) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    let req = match builder.body(Body::from(body_bytes)) {
        Ok(r) => r,
        Err(e) => {
            return TunnelResponseEnvelope {
                id: env.id,
                status: 400,
                headers: HashMap::from([(
                    "content-type".to_string(),
                    "application/json".to_string(),
                )]),
                body_b64: B64.encode(format!(r#"{{"error":"bad relayed request: {e}"}}"#)),
            };
        }
    };

    let res = match router.oneshot(req).await {
        Ok(r) => r,
        Err(err) => match err {},
    };

    let status = res.status().as_u16();
    let mut out_headers = HashMap::new();
    for (k, v) in res.headers() {
        if let Ok(val) = v.to_str() {
            out_headers.insert(k.as_str().to_string(), val.to_string());
        }
    }
    let collected = res
        .into_body()
        .collect()
        .await
        .map(|b| b.to_bytes().to_vec())
        .unwrap_or_default();

    TunnelResponseEnvelope {
        id: env.id,
        status,
        headers: out_headers,
        body_b64: B64.encode(&collected),
    }
}

pub async fn run_relay_session(
    ws: WebSocketStream<MaybeTlsStream<TcpStream>>,
    router: Router,
) -> Result<()> {
    let (mut sink, mut stream) = ws.split();
    let (tx, mut rx) = mpsc::channel::<Message>(128);

    let writer = tokio::spawn(async move {
        let mut ping_tick = interval(Duration::from_secs(25));
        ping_tick.tick().await;
        loop {
            tokio::select! {
                maybe_msg = rx.recv() => {
                    match maybe_msg {
                        Some(m) => {
                            if sink.send(m).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    }
                }
                _ = ping_tick.tick() => {
                    if sink.send(Message::Text("ping".into())).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    while let Some(item) = stream.next().await {
        let msg = item?;
        match msg {
            Message::Text(txt) => {
                if txt == "pong" {
                    continue;
                }
                let Ok(env) = serde_json::from_str::<TunnelRequestEnvelope>(&txt) else {
                    continue;
                };
                let router_c = router.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    let reply = dispatch_to_router(router_c, env).await;
                    if let Ok(json) = serde_json::to_string(&reply) {
                        let _ = tx_c.send(Message::Text(json.into())).await;
                    }
                });
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    drop(tx);
    let _ = writer.await;
    Ok(())
}

pub fn spawn_relay_loop(
    relay_url: String,
    relay_secret: String,
    relay_proxy: Option<String>,
    router: Router,
) {
    tokio::spawn(async move {
        let mut backoff_secs = 2u64;
        loop {
            match connect_ws_via_optional_proxy(
                &relay_url,
                &relay_secret,
                relay_proxy.as_deref(),
            )
            .await
            {
                Ok(ws) => {
                    info!(
                        "Connected outbound relay tunnel to {} (proxy={})",
                        relay_url,
                        relay_proxy.as_deref().unwrap_or("direct")
                    );
                    backoff_secs = 2;
                    if let Err(e) = run_relay_session(ws, router.clone()).await {
                        warn!("Relay session ended: {e}");
                    } else {
                        warn!("Relay session closed cleanly by remote; reconnecting...");
                    }
                }
                Err(e) => {
                    warn!("Relay connect failed: {e}; retrying in {backoff_secs}s");
                }
            }
            sleep(Duration::from_secs(backoff_secs)).await;
            backoff_secs = (backoff_secs * 2).min(30);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::Json;
    use serde_json::json;
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_hdr_async;
    use tokio_tungstenite::tungstenite::handshake::server::{Request as WsReq, Response as WsResp};

    #[tokio::test]
    async fn test_relay_client_through_mock_http_connect_proxy() {
        // 1. Mock WebSocket relay server
        let ws_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ws_addr = ws_listener.local_addr().unwrap();

        let ws_task = tokio::spawn(async move {
            let (sock, _) = ws_listener.accept().await.unwrap();
            let mut saw_bearer = false;
            let mut ws = accept_hdr_async(sock, |req: &WsReq, resp: WsResp| {
                saw_bearer = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    == Some("Bearer test-tunnel-secret");
                Ok(resp)
            })
            .await
            .unwrap();
            assert!(saw_bearer);

            let env = TunnelRequestEnvelope {
                id: "req-1".to_string(),
                method: "GET".to_string(),
                path: "/health".to_string(),
                headers: HashMap::new(),
                body_b64: String::new(),
            };
            ws.send(Message::Text(serde_json::to_string(&env).unwrap().into()))
                .await
                .unwrap();

            let reply_msg = ws.next().await.unwrap().unwrap();
            let reply_txt = reply_msg.into_text().unwrap();
            let reply: TunnelResponseEnvelope = serde_json::from_str(&reply_txt).unwrap();
            assert_eq!(reply.id, "req-1");
            assert_eq!(reply.status, 200);
            let decoded = String::from_utf8(B64.decode(reply.body_b64).unwrap()).unwrap();
            assert!(decoded.contains("relay-ok"));
            let _ = ws.close(None).await;
        });

        // 2. Mock HTTP CONNECT proxy requiring Basic auth
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let proxy_task = tokio::spawn(async move {
            let (mut client, _) = proxy_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 2048];
            let n = client.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with(&format!("CONNECT 127.0.0.1:{} HTTP/1.1", ws_addr.port())));
            assert!(req.contains("Proxy-Authorization: Basic dXNlcjpwYXNz")); // user:pass

            let mut upstream = TcpStream::connect(ws_addr).await.unwrap();
            client
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .await
                .unwrap();
            let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
        });

        let app = Router::new().route("/health", get(|| async { Json(json!({ "status": "relay-ok" })) }));
        let relay_url = format!("ws://127.0.0.1:{}/_tunnel", ws_addr.port());
        let proxy_url = format!("http://user:pass@127.0.0.1:{}", proxy_addr.port());

        let ws = connect_ws_via_optional_proxy(&relay_url, "test-tunnel-secret", Some(&proxy_url))
            .await
            .expect("connect through mock HTTP proxy");
        run_relay_session(ws, app).await.expect("relay session");

        ws_task.await.unwrap();
        proxy_task.abort();
    }
}
