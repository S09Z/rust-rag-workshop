use std::sync::Arc;

use serde::Serialize;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::{
    chunker,
    error::AppError,
    ollama::OllamaClient,
    pdf,
    vector_store::{ChunkRecord, DocumentInfo, SearchResult, VectorStore},
};

const DEFAULT_CHUNK_SIZE: usize = 500;
const DEFAULT_CHUNK_OVERLAP: usize = 100;

/// Shared application state passed to Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub ollama: OllamaClient,
    pub store: Arc<RwLock<VectorStore>>,
}

#[derive(Debug, Serialize)]
pub struct IngestResponse {
    pub document: DocumentInfo,
    pub extracted_chars: usize,
}

#[derive(Debug, Serialize)]
pub struct ChatAnswerResponse {
    pub answer: String,
    pub sources: Vec<SearchResult>,
}

/// Full PDF Ingestion Pipeline:
/// 1. Extract text from PDF bytes
/// 2. Split text into overlapping chunks
/// 3. Embed each chunk via Ollama
/// 4. Store chunks + vectors in the VectorStore (and persist to JSON)
pub async fn ingest_pdf(
    state: &AppState,
    filename: String,
    bytes: &[u8],
) -> Result<IngestResponse, AppError> {
    tracing::info!(filename = %filename, size = bytes.len(), "Starting PDF ingestion");

    let text = pdf::extract_text(bytes)?;
    let extracted_chars = text.chars().count();

    let chunks = chunker::chunk_text(&text, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP);
    if chunks.is_empty() {
        return Err(AppError::PdfExtraction(
            "PDF produced zero text chunks.".to_string(),
        ));
    }

    tracing::info!(filename = %filename, chunk_count = chunks.len(), "Chunked PDF text");

    let doc_id = Uuid::new_v4().to_string();
    let mut records = Vec::with_capacity(chunks.len());

    for (idx, chunk_text) in chunks.into_iter().enumerate() {
        let embedding = state.ollama.embed(&chunk_text).await?;
        records.push(ChunkRecord {
            id: Uuid::new_v4().to_string(),
            doc_id: doc_id.clone(),
            filename: filename.clone(),
            chunk_index: idx,
            text: chunk_text,
            embedding,
        });
    }

    let doc_info = DocumentInfo {
        id: doc_id,
        filename,
        chunk_count: records.len(),
    };

    {
        let mut store = state.store.write().await;
        store.add_document(doc_info.clone(), records)?;
    }

    tracing::info!(doc_id = %doc_info.id, chunks = doc_info.chunk_count, "PDF indexed successfully");

    Ok(IngestResponse {
        document: doc_info,
        extracted_chars,
    })
}

/// Full RAG Query Pipeline:
/// 1. Embed the user's question
/// 2. Search the VectorStore for the top-K most similar chunks
/// 3. Build a grounded prompt containing the retrieved context
/// 4. Call Ollama chat to generate the answer
pub async fn ask_question(
    state: &AppState,
    question: &str,
    top_k: usize,
    doc_id_filter: Option<&str>,
) -> Result<ChatAnswerResponse, AppError> {
    let trimmed = question.trim();
    if trimmed.is_empty() {
        return Err(AppError::BadRequest("Question cannot be empty.".to_string()));
    }

    let k = top_k.clamp(1, 10);

    // 1. Embed the question
    let query_embedding = state.ollama.embed(trimmed).await?;

    // 2. Retrieve top-K matching chunks
    let sources = {
        let store = state.store.read().await;
        store.search(&query_embedding, k, doc_id_filter)
    };

    if sources.is_empty() {
        return Ok(ChatAnswerResponse {
            answer: "No documents are indexed yet. Please upload a PDF file first.".to_string(),
            sources: Vec::new(),
        });
    }

    // 3. Build grounded context block
    let context_block = sources
        .iter()
        .enumerate()
        .map(|(i, s)| {
            format!(
                "[Source {}: {} (chunk #{}, similarity: {:.3})]\n{}",
                i + 1,
                s.filename,
                s.chunk_index + 1,
                s.score,
                s.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n---\n\n");

    let system_prompt = "You are a helpful document assistant for a RAG workshop. \
        Answer the user's question using ONLY the provided document context. \
        Cite sources like [Source 1] when referencing facts. \
        If the answer is not in the context, clearly say you could not find it in the uploaded documents.";

    let user_prompt = format!(
        "Context:\n{context_block}\n\nQuestion: {trimmed}\n\nAnswer:"
    );

    // 4. Generate grounded answer
    let answer = state.ollama.chat(system_prompt, &user_prompt).await?;

    Ok(ChatAnswerResponse { answer, sources })
}
