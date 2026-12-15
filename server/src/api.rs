use anyhow::Result;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderName, Method, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use moka::sync::Cache;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tower_http::cors::{Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;

use crate::auth::{require_api_key, AuthState};
use crate::config::Config;
use crate::models::bamibert::BamiBertManager;
use crate::models::fasttext::FastTextEngine;
use crate::models::oov_worker::{EmbeddingStore, OovStats, OovTracker};
use crate::models::tfidf::TfidfEngine;
use crate::models::{now_epoch_secs, shared_ort_env, ClassifyItem, ModelKind};

#[derive(Clone)]
pub struct AppState {
    pub config: Config,
    pub tfidf: Arc<TfidfEngine>,
    pub fasttext: Arc<FastTextEngine>,
    pub bamibert: Arc<BamiBertManager>,
    pub tracker: Arc<OovTracker>,
    pub emb_store: Arc<RwLock<EmbeddingStore>>,
    pub cache: Cache<(ModelKind, usize, [u8; 32]), ClassifyItem>,
    pub last_activity_secs: Arc<AtomicU64>,
    pub oov_index_available: bool,
}

impl AppState {
    pub fn initialize(config: Config) -> Result<Arc<Self>> {
        let env = shared_ort_env()?;
        let tfidf = Arc::new(TfidfEngine::load(&config.tfidf_dir)?);

        let (tracker, learned_toks, learned_vecs) = OovTracker::init(
            &config.oov_data_dir,
            config.oov_min_freq,
            config.oov_max_learned,
        )?;
        let tracker = Arc::new(tracker);
        let emb_store = Arc::new(RwLock::new(EmbeddingStore::load(
            &config.fasttext_dir,
            &learned_toks,
            &learned_vecs,
        )?));
        let fasttext = Arc::new(FastTextEngine::load(
            &env,
            &config.fasttext_dir,
            Arc::clone(&emb_store),
            Arc::clone(&tracker),
            config.fasttext_threads,
        )?);

        let bamibert = Arc::new(BamiBertManager::new(
            env,
            &config.bamibert_dir,
            &config.bamibert_model_file,
            config.bamibert_enabled,
            config.bamibert_max_batch,
            config.bamibert_threads,
            config.bamibert_idle_secs,
        )?);

        let oov_index_available =
            config.fasttext_bin_path.is_some() && config.fasttext_idx_path.is_some();

        Ok(Arc::new(Self {
            cache: Cache::new(config.cache_capacity),
            config,
            tfidf,
            fasttext,
            bamibert,
            tracker,
            emb_store,
            last_activity_secs: Arc::new(AtomicU64::new(now_epoch_secs())),
            oov_index_available,
        }))
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let auth_state = AuthState {
        api_key: Arc::new(state.config.api_key.clone()),
        last_activity_secs: Arc::clone(&state.last_activity_secs),
    };

    let protected = Router::new()
        .route("/v1/classify", post(classify_handler))
        .route("/v1/assets/tfidf/meta", get(tfidf_meta_handler))
        .route("/v1/assets/tfidf/vocab", get(tfidf_vocab_handler))
        .route("/v1/assets/tfidf/weights", get(tfidf_weights_handler))
        .route_layer(middleware::from_fn_with_state(auth_state, require_api_key));

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            HeaderName::from_static("content-type"),
            HeaderName::from_static("x-api-key"),
        ]);

    Router::new()
        .route("/health", get(health_handler))
        .merge(protected)
        .layer(RequestBodyLimitLayer::new(1024 * 1024))
        .layer(cors)
        .with_state(state)
}

#[derive(Serialize)]
struct HealthModels {
    tfidf: bool,
    fasttext: bool,
    bamibert_available: bool,
    bamibert_loaded: bool,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    models: HealthModels,
    oov: OovStats,
    tfidf_version: String,
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        models: HealthModels {
            tfidf: true,
            fasttext: true,
            bamibert_available: state.bamibert.is_available(),
            bamibert_loaded: state.bamibert.is_loaded(),
        },
        oov: state.tracker.stats(state.oov_index_available),
        tfidf_version: state.tfidf.version().to_string(),
    })
}

#[derive(Deserialize)]
struct ClassifyRequest {
    model: ModelKind,
    texts: Vec<String>,
}

#[derive(Serialize)]
struct ClassifyResponse {
    model: &'static str,
    results: Vec<ClassifyItem>,
    latency_ms: f64,
    cached_count: usize,
}

fn hash_text(text: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    h.finalize().into()
}

async fn classify_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ClassifyRequest>,
) -> Response {
    if req.texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "texts must not be empty" })),
        )
            .into_response();
    }
    if req.texts.len() > state.config.max_texts_per_request {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!(
                    "texts length {} exceeds limit {}",
                    req.texts.len(),
                    state.config.max_texts_per_request
                )
            })),
        )
            .into_response();
    }
    if req.model == ModelKind::Bamibert && !state.bamibert.is_available() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "bamibert is disabled or unavailable on this server" })),
        )
            .into_response();
    }

    let t0 = Instant::now();
    // Tie FastText cache key to learned OOV count so new idle-learned vectors take effect immediately
    let cache_epoch = if req.model == ModelKind::Fasttext {
        state.tracker.stats(state.oov_index_available).learned_count
    } else {
        0
    };

    let mut ordered: Vec<Option<ClassifyItem>> = vec![None; req.texts.len()];
    let mut miss_indices: Vec<usize> = Vec::new();
    let mut miss_texts: Vec<String> = Vec::new();
    let mut miss_keys: Vec<(ModelKind, usize, [u8; 32])> = Vec::new();
    let mut cached_count = 0usize;

    for (idx, txt) in req.texts.iter().enumerate() {
        let key = (req.model, cache_epoch, hash_text(txt));
        if let Some(hit) = state.cache.get(&key) {
            ordered[idx] = Some(hit);
            cached_count += 1;
        } else {
            miss_indices.push(idx);
            miss_texts.push(txt.clone());
            miss_keys.push(key);
        }
    }

    if !miss_texts.is_empty() {
        let computed = match req.model {
            ModelKind::Tfidf => {
                let engine = Arc::clone(&state.tfidf);
                tokio::task::spawn_blocking(move || Ok(engine.predict_batch(&miss_texts)))
                    .await
                    .map_err(|e| anyhow::anyhow!("TF-IDF join error: {e}"))
                    .and_then(|r| r)
            }
            ModelKind::Fasttext => {
                let engine = Arc::clone(&state.fasttext);
                tokio::task::spawn_blocking(move || engine.predict_batch(&miss_texts))
                    .await
                    .map_err(|e| anyhow::anyhow!("FastText join error: {e}"))
                    .and_then(|r| r)
            }
            ModelKind::Bamibert => state.bamibert.predict_batch(&miss_texts).await,
        };

        let items = match computed {
            Ok(items) => items,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("inference failed: {err}") })),
                )
                    .into_response();
            }
        };

        for ((orig_idx, key), item) in miss_indices.into_iter().zip(miss_keys).zip(items) {
            state.cache.insert(key, item.clone());
            ordered[orig_idx] = Some(item);
        }
    }

    let results: Vec<ClassifyItem> = ordered.into_iter().map(|x| x.unwrap()).collect();
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Json(ClassifyResponse {
        model: req.model.as_str(),
        results,
        latency_ms: (latency_ms * 100.0).round() / 100.0,
        cached_count,
    })
    .into_response()
}

async fn tfidf_meta_handler(State(state): State<Arc<AppState>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        state.tfidf.meta_bytes().to_vec(),
    )
        .into_response()
}

async fn serve_bin_file(path: &std::path::Path) -> Response {
    match tokio::fs::read(path).await {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .header(header::CACHE_CONTROL, "public, max-age=86400")
            .body(Body::from(bytes))
            .unwrap(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("failed reading asset: {e}") })),
        )
            .into_response(),
    }
}

async fn tfidf_vocab_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_bin_file(state.tfidf.vocab_path()).await
}

async fn tfidf_weights_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_bin_file(state.tfidf.weights_path()).await
}
