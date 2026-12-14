mod api;
mod chunker;
mod error;
mod ollama;
mod pdf;
mod rag;
mod vector_store;

use std::sync::Arc;
use tokio::sync::RwLock;
use tracing_subscriber::EnvFilter;

use crate::{ollama::OllamaClient, rag::AppState, vector_store::VectorStore};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("rust_rag_workshop=info,tower_http=info")),
        )
        .init();

    let store_path =
        std::env::var("VECTOR_STORE_PATH").unwrap_or_else(|_| "data/vector_store.json".to_string());
    let port = std::env::var("PORT").unwrap_or_else(|_| "3000".to_string());
    let addr = format!("0.0.0.0:{port}");

    let store = VectorStore::load_or_new(&store_path).expect("Failed to initialize vector store");
    let ollama = OllamaClient::from_env();

    tracing::info!(
        embed_model = %ollama.embed_model,
        chat_model = %ollama.chat_model,
        store_path = %store_path,
        "Starting Rust RAG Workshop server"
    );

    let state = AppState {
        ollama,
        store: Arc::new(RwLock::new(store)),
    };

    let app = api::build_router(state);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("Failed to bind TCP listener");

    tracing::info!("Web UI available at http://localhost:{port}");

    axum::serve(listener, app)
        .await
        .expect("Server exited unexpectedly");
}
