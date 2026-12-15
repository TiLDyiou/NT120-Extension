use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use nt120_api_server::api::{build_router, AppState};
use nt120_api_server::config::Config;
use serde_json::{json, Value};
use std::path::PathBuf;
use tower::ServiceExt;

fn test_config(oov_dir: PathBuf) -> Config {
    Config {
        bind_addr: "127.0.0.1:0".to_string(),
        api_key: "secret-test-key".to_string(),
        tfidf_dir: PathBuf::from("../artifacts_runtime/tfidf"),
        fasttext_dir: PathBuf::from("../artifacts_runtime/fasttext"),
        bamibert_dir: PathBuf::from("../models/exported_model_bamibert"),
        bamibert_model_file: "model.onnx".to_string(),
        bamibert_enabled: true,
        bamibert_idle_secs: 600,
        bamibert_max_batch: 4,
        bamibert_threads: 2,
        fasttext_threads: 2,
        fasttext_bin_path: None,
        fasttext_idx_path: None,
        oov_data_dir: oov_dir,
        oov_idle_secs: 300,
        oov_min_freq: 2,
        oov_max_learned: 50_000,
        max_texts_per_request: 32,
        cache_capacity: 1000,
        relay_url: None,
        relay_secret: None,
        relay_proxy: None,
    }
}

#[tokio::test]
async fn test_api_auth_classify_cache_and_assets() {
    let tmp = tempfile::tempdir().unwrap();
    let state = AppState::initialize(test_config(tmp.path().to_path_buf())).unwrap();
    let app = build_router(state);

    // 1. /health does not require auth
    let res = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["models"]["bamibert_loaded"], false);

    // 2. /v1/classify without X-API-Key -> 401
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/classify")
                .header("content-type", "application/json")
                .body(Body::from(json!({"model": "tfidf", "texts": ["tốt"]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // 3. /v1/assets/tfidf/meta without X-API-Key -> 401
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/assets/tfidf/meta")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // 4. /v1/classify with valid key for tfidf + fasttext + cache hit
    for model in ["tfidf", "fasttext"] {
        let payload = json!({
            "model": model,
            "texts": ["Sản phẩm rất tốt", "Đồ ngu cút đi"]
        })
        .to_string();

        let res1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/classify")
                    .header("content-type", "application/json")
                    .header("x-api-key", "secret-test-key")
                    .body(Body::from(payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res1.status(), StatusCode::OK);
        let j1: Value = serde_json::from_slice(&res1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(j1["cached_count"], 0);
        assert_eq!(j1["results"].as_array().unwrap().len(), 2);

        // Second call -> full LRU cache hit
        let res2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/classify")
                    .header("content-type", "application/json")
                    .header("x-api-key", "secret-test-key")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::OK);
        let j2: Value = serde_json::from_slice(&res2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(j2["cached_count"], 2);
    }

    // 5. /v1/classify with "bamibert" lazy-loads model and /health reports bamibert_loaded = true
    let res_bb = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/classify")
                .header("content-type", "application/json")
                .header("x-api-key", "secret-test-key")
                .body(Body::from(
                    json!({"model": "bamibert", "texts": ["Sản phẩm quá tốt", "Đồ ngu cút đi"]})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_bb.status(), StatusCode::OK);
    let j_bb: Value =
        serde_json::from_slice(&res_bb.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j_bb["model"], "bamibert");
    assert_eq!(j_bb["results"].as_array().unwrap().len(), 2);

    let res_h2 = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_h2.status(), StatusCode::OK);
    let h2: Value =
        serde_json::from_slice(&res_h2.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(h2["models"]["bamibert_loaded"], true);

    // 6. /v1/assets/tfidf/meta with valid key -> 200
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/assets/tfidf/meta")
                .header("x-api-key", "secret-test-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let meta: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(meta["version"], "nt120-tfidf-v1");
}
