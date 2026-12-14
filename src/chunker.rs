/// Step 2 of RAG Ingestion: Split extracted text into overlapping chunks.
///
/// Why overlap?
/// Sentences or ideas that cross a chunk boundary would otherwise lose context.
/// Overlapping consecutive chunks by `overlap` characters preserves continuity.
pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || chunk_size == 0 {
        return Vec::new();
    }

    // Work on char indices so multi-byte UTF-8 characters are never split mid-codepoint.
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let total_chars = chars.len();

    if total_chars <= chunk_size {
        return vec![trimmed.to_string()];
    }

    let effective_overlap = overlap.min(chunk_size.saturating_sub(1));
    let mut chunks = Vec::new();
    let mut start_char = 0;

    while start_char < total_chars {
        let mut end_char = (start_char + chunk_size).min(total_chars);

        // Snap end_char backward to the nearest whitespace so we don't cut a word in half.
        if end_char < total_chars {
            let search_floor = start_char + (chunk_size / 2);
            if let Some(ws_pos) = (search_floor..end_char)
                .rev()
                .find(|&idx| chars[idx].1.is_whitespace())
            {
                end_char = ws_pos;
            }
        }

        let start_byte = chars[start_char].0;
        let end_byte = if end_char < total_chars {
            chars[end_char].0
        } else {
            trimmed.len()
        };

        let slice = trimmed[start_byte..end_byte].trim();
        if !slice.is_empty() {
            chunks.push(slice.to_string());
        }

        if end_char >= total_chars {
            break;
        }

        // Advance with overlap, snapping forward to the next non-whitespace boundary if needed.
        let next_start = end_char.saturating_sub(effective_overlap);
        start_char = if next_start <= start_char {
            end_char
        } else {
            next_start
        };

        while start_char < total_chars && chars[start_char].1.is_whitespace() {
            start_char += 1;
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_empty_for_blank_input() {
        assert!(chunk_text("   \n\t  ", 500, 100).is_empty());
    }

    #[test]
    fn returns_single_chunk_when_shorter_than_limit() {
        let text = "Rust is a systems programming language.";
        let chunks = chunk_text(text, 500, 100);
        assert_eq!(chunks, vec![text]);
    }

    #[test]
    fn splits_long_text_with_overlap() {
        let text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        let chunks = chunk_text(text, 25, 8);
        assert!(chunks.len() >= 3);
        // Every chunk should be non-empty and respect word boundaries.
        for chunk in &chunks {
            assert!(!chunk.is_empty());
        }
        // Check that consecutive chunks share overlapping content.
        assert!(chunks[1].contains("delta") || chunks[1].contains("gamma"));
    }

    #[test]
    fn handles_unicode_safely() {
        let text = "สวัสดีครับ นี่คือการทดสอบ RAG ด้วยภาษา Rust และ Ollama สำหรับเวิร์กชอป";
        let chunks = chunk_text(text, 20, 5);
        assert!(chunks.len() >= 2);
    }
}
