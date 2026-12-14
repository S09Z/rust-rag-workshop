use crate::error::AppError;

/// Step 1 of RAG Ingestion: Extract plain text from a PDF byte buffer.
///
/// Uses `pdf_extract` (pure Rust, no external poppler dependency required).
/// Normalizes excessive whitespace so chunks stay clean and readable.
pub fn extract_text(bytes: &[u8]) -> Result<String, AppError> {
    let raw = pdf_extract::extract_text_from_mem(bytes)
        .map_err(|e| AppError::PdfExtraction(format!("Could not parse PDF: {e}")))?;

    // Collapse runs of whitespace into single spaces/newlines while preserving paragraphs.
    let normalized = normalize_whitespace(&raw);

    if normalized.is_empty() {
        return Err(AppError::PdfExtraction(
            "No extractable text found in PDF (it may be scanned or image-only).".to_string(),
        ));
    }

    Ok(normalized)
}

fn normalize_whitespace(input: &str) -> String {
    let mut lines = Vec::new();
    for line in input.lines() {
        let collapsed: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    lines.join("\n")
}
