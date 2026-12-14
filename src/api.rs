use axum::{
    extract::{DefaultBodyLimit, Multipart, Path, State},
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tower_http::{services::ServeDir, trace::TraceLayer};

use crate::{
    error::AppError,
    ollama::HealthStatus,
    rag::{self, AppState, ChatAnswerResponse, IngestResponse},
    vector_store::DocumentInfo,
};

const MAX_UPLOAD_BYTES: usize = 50 * 1024 * 1024; // 50 MB

#[derive(Deserialize)]
pub struct ChatRequest {
    pub question: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    pub doc_id: Option<String>,
}

fn default_top_k() -> usize {
    4
}

#[derive(Serialize)]
struct DeleteResponse {
    deleted: bool,
    id: String,
}

pub fn build_router(state: AppState) -> Router {
    let api_routes = Router::new()
        .route("/health", get(health_handler))
        .route("/documents", get(list_documents_handler).post(upload_document_handler))
        .route("/documents/{id}", delete(delete_document_handler))
        .route("/chat", post(chat_handler))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES));

    Router::new()
        .nest("/api", api_routes)
        .fallback_service(ServeDir::new("static"))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthStatus> {
    Json(state.ollama.health_check().await)
}

async fn list_documents_handler(State(state): State<AppState>) -> Json<Vec<DocumentInfo>> {
    let store = state.store.read().await;
    Json(store.list_documents())
}

async fn upload_document_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<IngestResponse>, AppError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("Invalid multipart upload: {e}")))?
    {
        let field_name = field.name().unwrap_or_default().to_string();
        if field_name != "file" {
            continue;
        }

        let filename = field
            .file_name()
            .map(|s| s.to_string())
            .unwrap_or_else(|| "document.pdf".to_string());

        if !filename.to_lowercase().ends_with(".pdf") {
            return Err(AppError::BadRequest(
                "Only .pdf files are supported.".to_string(),
            ));
        }

        let bytes = field
            .bytes()
            .await
            .map_err(|e| AppError::BadRequest(format!("Failed to read uploaded file: {e}")))?;

        if bytes.is_empty() {
            return Err(AppError::BadRequest("Uploaded file is empty.".to_string()));
        }

        let result = rag::ingest_pdf(&state, filename, &bytes).await?;
        return Ok(Json(result));
    }

    Err(AppError::BadRequest(
        "Missing 'file' field in multipart form.".to_string(),
    ))
}

async fn delete_document_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<DeleteResponse>, AppError> {
    let mut store = state.store.write().await;
    let deleted = store.delete_document(&id)?;
    if !deleted {
        return Err(AppError::NotFound(format!("Document '{id}' not found.")));
    }

    Ok(Json(DeleteResponse { deleted, id }))
}

async fn chat_handler(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> Result<Json<ChatAnswerResponse>, AppError> {
    let answer = rag::ask_question(
        &state,
        &payload.question,
        payload.top_k,
        payload.doc_id.as_deref(),
    )
    .await?;

    Ok(Json(answer))
}
