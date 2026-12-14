use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::AppError;

/// A single text chunk and its embedding vector stored in the local index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub id: String,
    pub doc_id: String,
    pub filename: String,
    pub chunk_index: usize,
    pub text: String,
    pub embedding: Vec<f32>,
}

/// Summary metadata for an uploaded PDF document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentInfo {
    pub id: String,
    pub filename: String,
    pub chunk_count: usize,
}

/// A retrieved chunk paired with its cosine similarity score.
#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub chunk_id: String,
    pub doc_id: String,
    pub filename: String,
    pub chunk_index: usize,
    pub text: String,
    pub score: f32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedData {
    documents: Vec<DocumentInfo>,
    chunks: Vec<ChunkRecord>,
}

/// In-memory vector store with JSON file persistence.
///
/// Designed for workshops so learners can inspect how similarity search works
/// without needing to install or configure an external vector database.
pub struct VectorStore {
    storage_path: PathBuf,
    documents: Vec<DocumentInfo>,
    chunks: Vec<ChunkRecord>,
}

impl VectorStore {
    pub fn load_or_new(storage_path: impl AsRef<Path>) -> Result<Self, AppError> {
        let path = storage_path.as_ref().to_path_buf();

        if path.exists() {
            let content = std::fs::read_to_string(&path)
                .map_err(|e| AppError::Storage(format!("Failed to read {}: {e}", path.display())))?;
            let data: PersistedData = serde_json::from_str(&content).map_err(|e| {
                AppError::Storage(format!("Failed to parse {}: {e}", path.display()))
            })?;
            return Ok(Self {
                storage_path: path,
                documents: data.documents,
                chunks: data.chunks,
            });
        }

        Ok(Self {
            storage_path: path,
            documents: Vec::new(),
            chunks: Vec::new(),
        })
    }

    pub fn save(&self) -> Result<(), AppError> {
        if let Some(parent) = self.storage_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                AppError::Storage(format!("Failed to create directory {}: {e}", parent.display()))
            })?;
        }

        let data = PersistedData {
            documents: self.documents.clone(),
            chunks: self.chunks.clone(),
        };

        let json = serde_json::to_string_pretty(&data)
            .map_err(|e| AppError::Storage(format!("Failed to serialize store: {e}")))?;

        std::fs::write(&self.storage_path, json).map_err(|e| {
            AppError::Storage(format!(
                "Failed to write {}: {e}",
                self.storage_path.display()
            ))
        })?;

        Ok(())
    }

    pub fn add_document(&mut self, doc: DocumentInfo, mut new_chunks: Vec<ChunkRecord>) -> Result<(), AppError> {
        self.documents.push(doc);
        self.chunks.append(&mut new_chunks);
        self.save()
    }

    pub fn list_documents(&self) -> Vec<DocumentInfo> {
        self.documents.clone()
    }

    pub fn delete_document(&mut self, doc_id: &str) -> Result<bool, AppError> {
        let before = self.documents.len();
        self.documents.retain(|d| d.id != doc_id);
        self.chunks.retain(|c| c.doc_id != doc_id);

        if self.documents.len() == before {
            return Ok(false);
        }

        self.save()?;
        Ok(true)
    }

    /// Step 4 of RAG: Find the `top_k` most similar chunks using cosine similarity.
    pub fn search(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        doc_id_filter: Option<&str>,
    ) -> Vec<SearchResult> {
        let mut scored: Vec<SearchResult> = self
            .chunks
            .iter()
            .filter(|chunk| match doc_id_filter {
                Some(filter_id) if !filter_id.is_empty() => chunk.doc_id == filter_id,
                _ => true,
            })
            .map(|chunk| SearchResult {
                chunk_id: chunk.id.clone(),
                doc_id: chunk.doc_id.clone(),
                filename: chunk.filename.clone(),
                chunk_index: chunk.chunk_index,
                text: chunk.text.clone(),
                score: cosine_similarity(query_embedding, &chunk.embedding),
            })
            .collect();

        // Sort descending by similarity score (NaN-safe).
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(top_k);
        scored
    }
}

/// Cosine similarity between two vectors: (A · B) / (||A|| * ||B||).
/// Returns a value in [-1.0, 1.0], where 1.0 means identical direction.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;

    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_identical_and_orthogonal() {
        let a = [1.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];

        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).abs() < 1e-6);
    }

    #[test]
    fn search_ranks_most_similar_chunk_first() {
        let mut store = VectorStore {
            storage_path: PathBuf::from("/tmp/unused_test_store.json"),
            documents: vec![DocumentInfo {
                id: "doc1".into(),
                filename: "guide.pdf".into(),
                chunk_count: 2,
            }],
            chunks: vec![
                ChunkRecord {
                    id: "c1".into(),
                    doc_id: "doc1".into(),
                    filename: "guide.pdf".into(),
                    chunk_index: 0,
                    text: "Unrelated topic about gardening".into(),
                    embedding: vec![0.0, 1.0],
                },
                ChunkRecord {
                    id: "c2".into(),
                    doc_id: "doc1".into(),
                    filename: "guide.pdf".into(),
                    chunk_index: 1,
                    text: "Rust ownership and borrowing rules".into(),
                    embedding: vec![1.0, 0.0],
                },
            ],
        };

        let results = store.search(&[0.95, 0.05], 1, None);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].chunk_id, "c2");
        assert!(results[0].score > 0.9);

        // Ensure mutability check isn't unused
        store.chunks.clear();
    }
}
