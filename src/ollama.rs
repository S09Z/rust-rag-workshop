use serde::{Deserialize, Serialize};

use crate::error::AppError;

/// Client for communicating with a local Ollama instance.
///
/// Default endpoints used:
/// - `GET  /api/tags`  -> Check connectivity & list pulled models
/// - `POST /api/embed` -> Generate vector embeddings for text
/// - `POST /api/chat`  -> Generate grounded LLM responses
#[derive(Clone)]
pub struct OllamaClient {
    http: reqwest::Client,
    base_url: String,
    pub embed_model: String,
    pub chat_model: String,
}

#[derive(Debug, Serialize)]
pub struct HealthStatus {
    pub ollama_reachable: bool,
    pub base_url: String,
    pub embed_model: String,
    pub chat_model: String,
    pub available_models: Vec<String>,
    pub error: Option<String>,
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    name: String,
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a str,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    stream: bool,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatMessageResponse,
}

#[derive(Deserialize)]
struct ChatMessageResponse {
    content: String,
}

impl OllamaClient {
    pub fn from_env() -> Self {
        let base_url = std::env::var("OLLAMA_BASE_URL")
            .unwrap_or_else(|_| "http://localhost:11434".to_string())
            .trim_end_matches('/')
            .to_string();

        let embed_model = std::env::var("OLLAMA_EMBED_MODEL")
            .unwrap_or_else(|_| "nomic-embed-text".to_string());

        let chat_model =
            std::env::var("OLLAMA_CHAT_MODEL").unwrap_or_else(|_| "llama3.2".to_string());

        Self {
            http: reqwest::Client::new(),
            base_url,
            embed_model,
            chat_model,
        }
    }

    pub async fn health_check(&self) -> HealthStatus {
        let url = format!("{}/api/tags", self.base_url);
        match self.http.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => match resp.json::<TagsResponse>().await {
                Ok(tags) => HealthStatus {
                    ollama_reachable: true,
                    base_url: self.base_url.clone(),
                    embed_model: self.embed_model.clone(),
                    chat_model: self.chat_model.clone(),
                    available_models: tags.models.into_iter().map(|m| m.name).collect(),
                    error: None,
                },
                Err(e) => HealthStatus {
                    ollama_reachable: false,
                    base_url: self.base_url.clone(),
                    embed_model: self.embed_model.clone(),
                    chat_model: self.chat_model.clone(),
                    available_models: Vec::new(),
                    error: Some(format!("Invalid response from Ollama: {e}")),
                },
            },
            Ok(resp) => HealthStatus {
                ollama_reachable: false,
                base_url: self.base_url.clone(),
                embed_model: self.embed_model.clone(),
                chat_model: self.chat_model.clone(),
                available_models: Vec::new(),
                error: Some(format!("Ollama returned HTTP {}", resp.status())),
            },
            Err(e) => HealthStatus {
                ollama_reachable: false,
                base_url: self.base_url.clone(),
                embed_model: self.embed_model.clone(),
                chat_model: self.chat_model.clone(),
                available_models: Vec::new(),
                error: Some(format!(
                    "Cannot reach Ollama at {} ({e}). Run `ollama serve`.",
                    self.base_url
                )),
            },
        }
    }

    /// Step 3 of RAG: Turn a text chunk or user question into a dense vector.
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>, AppError> {
        let url = format!("{}/api/embed", self.base_url);
        let payload = EmbedRequest {
            model: &self.embed_model,
            input: text,
        };

        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                AppError::Ollama(format!(
                    "Failed to connect to Ollama at {}: {e}",
                    self.base_url
                ))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(AppError::Ollama(format!(
                "Embed failed (HTTP {status}) for model '{}': {body}. Try: `ollama pull {}`",
                self.embed_model, self.embed_model
            )));
        }

        let parsed: EmbedResponse = resp
            .json()
            .await
            .map_err(|e| AppError::Ollama(format!("Failed to parse embed response: {e}")))?;

        parsed.embeddings.into_iter().next().ok_or_else(|| {
            AppError::Ollama("Ollama returned an empty embeddings array".to_string())
        })
    }

    /// Step 5 of RAG: Ask the chat model to answer using only the retrieved context.
    pub async fn chat(&self, system_prompt: &str, user_prompt: &str) -> Result<String, AppError> {
        let url = format!("{}/api/chat", self.base_url);
        let payload = ChatRequest {
            model: &self.chat_model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt,
                },
            ],
            stream: false,
        };

        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                AppError::Ollama(format!(
                    "Failed to connect to Ollama at {}: {e}",
                    self.base_url
                ))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(AppError::Ollama(format!(
                "Chat failed (HTTP {status}) for model '{}': {body}. Try: `ollama pull {}`",
                self.chat_model, self.chat_model
            )));
        }

        let parsed: ChatResponse = resp
            .json()
            .await
            .map_err(|e| AppError::Ollama(format!("Failed to parse chat response: {e}")))?;

        Ok(parsed.message.content)
    }
}
