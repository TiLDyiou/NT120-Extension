use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use subtle::ConstantTimeEq;

use crate::models::now_epoch_secs;

#[derive(Clone)]
pub struct AuthState {
    pub api_key: Arc<String>,
    pub last_activity_secs: Arc<AtomicU64>,
}

pub async fn require_api_key(
    State(auth): State<AuthState>,
    req: Request,
    next: Next,
) -> Response {
    // Allow CORS preflight without API key
    if req.method() == axum::http::Method::OPTIONS {
        return next.run(req).await;
    }

    let provided = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");

    let expected_bytes = auth.api_key.as_bytes();
    let provided_bytes = provided.as_bytes();
    let ok = !provided_bytes.is_empty()
        && expected_bytes.len() == provided_bytes.len()
        && bool::from(expected_bytes.ct_eq(provided_bytes));

    if !ok {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "unauthorized" })),
        )
            .into_response();
    }

    auth.last_activity_secs
        .store(now_epoch_secs(), Ordering::Relaxed);
    next.run(req).await
}
