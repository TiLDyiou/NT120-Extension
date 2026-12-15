use anyhow::Result;
use nt120_api_server::api::{build_router, AppState};
use nt120_api_server::config::Config;
use nt120_api_server::models::oov_worker::spawn_oov_idle_watcher;
use nt120_api_server::relay_client::spawn_relay_loop;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = Config::from_env()?;
    let bind_addr = config.bind_addr.clone();
    let oov_idle_secs = config.oov_idle_secs;
    let ft_idx = config.fasttext_idx_path.clone();
    let ft_bin = config.fasttext_bin_path.clone();
    let relay_cfg = match (&config.relay_url, &config.relay_secret) {
        (Some(url), Some(secret)) => Some((url.clone(), secret.clone(), config.relay_proxy.clone())),
        _ => None,
    };

    let state = AppState::initialize(config)?;
    info!(
        "Loaded TF-IDF ({}) and FastText (base vocab + {} learned OOV); BamiBERT lazy-load={}",
        state.tfidf.version(),
        state.tracker.stats(state.oov_index_available).learned_count,
        state.bamibert.is_available()
    );

    spawn_oov_idle_watcher(
        ft_idx,
        ft_bin,
        Arc::clone(&state.tracker),
        Arc::clone(&state.emb_store),
        Arc::clone(&state.last_activity_secs),
        oov_idle_secs,
    );
    state.bamibert.spawn_idle_watcher();

    let app = build_router(Arc::clone(&state));
    if let Some((r_url, r_secret, r_proxy)) = relay_cfg {
        info!("Starting outbound WebSocket relay client -> {r_url}");
        spawn_relay_loop(r_url, r_secret, r_proxy, app.clone());
    }

    let listener = TcpListener::bind(&bind_addr).await?;
    info!("NT120 Rust API Server listening on http://{bind_addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    if let Err(e) = state.tracker.flush_pending() {
        warn!("Failed flushing pending OOV stats during shutdown: {e}");
    }
    info!("Server shut down cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
