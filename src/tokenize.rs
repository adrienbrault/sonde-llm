//! Optional local HuggingFace tokenizer (`tokenizer.json`) for servers without `/tokenize`.
//!
//! A local tokenizer does not apply the server's chat template, so its counts size prompts and its IDs look
//! for a canary; it never proves what the server rendered.

use std::path::Path;

#[cfg(feature = "tokenizer")]
mod imp {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, OnceLock};

    fn cache() -> &'static Mutex<HashMap<PathBuf, Arc<tokenizers::Tokenizer>>> {
        static C: OnceLock<Mutex<HashMap<PathBuf, Arc<tokenizers::Tokenizer>>>> = OnceLock::new();
        C.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn load(path: &Path) -> Option<Arc<tokenizers::Tokenizer>> {
        let mut c = cache().lock().ok()?;
        if let Some(t) = c.get(path) {
            return Some(t.clone());
        }
        let t = Arc::new(tokenizers::Tokenizer::from_file(path).ok()?);
        c.insert(path.to_path_buf(), t.clone());
        Some(t)
    }

    pub fn encode(path: &Path, text: &str) -> Option<Vec<u64>> {
        let t = load(path)?;
        let e = t.encode(text, false).ok()?;
        Some(e.get_ids().iter().map(|&x| x as u64).collect())
    }
}

/// Token IDs of `text` (no special tokens), or None without the feature or a readable tokenizer.json.
pub fn encode(path: &Path, text: &str) -> Option<Vec<u64>> {
    #[cfg(feature = "tokenizer")]
    {
        imp::encode(path, text)
    }
    #[cfg(not(feature = "tokenizer"))]
    {
        let _ = (path, text);
        None
    }
}

/// Whether a tokenizer.json at `path` loads.
pub fn loads(path: &Path) -> bool {
    #[cfg(feature = "tokenizer")]
    {
        imp::load(path).is_some()
    }
    #[cfg(not(feature = "tokenizer"))]
    {
        let _ = path;
        false
    }
}
