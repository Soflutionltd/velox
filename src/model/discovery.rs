// Model auto-discovery from directory
// Reference: /tmp/omlx-install/omlx/model_discovery.py (813 lines)
// Scans model directory for MLX and GGUF models

use std::path::{Path, PathBuf};
use crate::backend::traits::ModelType;

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub model_type: ModelType,
    pub format: ModelFormat,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub enum ModelFormat {
    Mlx,      // MLX safetensors format
    Gguf,     // llama.cpp GGUF format
    Unknown,
}

/// Scan a directory for available models.
/// Recurses up to 4 levels deep to support both flat layouts and the
/// HuggingFace cache layout (`models--<org>--<repo>/snapshots/<commit>/`).
pub fn discover_models(model_dir: &Path) -> Vec<DiscoveredModel> {
    let mut models = Vec::new();
    if !model_dir.exists() {
        return models;
    }
    walk(model_dir, model_dir, 0, 4, &mut models);
    tracing::info!("Discovered {} models in {:?}", models.len(), model_dir);
    models
}

fn walk(
    root: &Path,
    path: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<DiscoveredModel>,
) {
    if let Some(model) = detect_model(root, path) {
        out.push(model);
        return;
    }
    out.extend(gguf_models(path));
    if depth >= max_depth {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(root, &p, depth + 1, max_depth, out);
            }
        }
    }
}

fn detect_model(root: &Path, path: &Path) -> Option<DiscoveredModel> {
    // Resolve symlinks (HF cache uses snapshots/<commit>/ -> blobs/<sha>)
    let real_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

    // Check for MLX model: config.json + at least one *.safetensors
    let has_config = real_path.join("config.json").exists();
    let has_safetensors = std::fs::read_dir(&real_path).ok()?.flatten().any(|e| {
        let p = std::fs::canonicalize(e.path()).unwrap_or(e.path());
        p.extension().map_or(false, |ext| ext == "safetensors")
            || e.file_name()
                .to_string_lossy()
                .ends_with(".safetensors")
    });

    if has_config && has_safetensors {
        let name = friendly_name(root, path);
        return Some(DiscoveredModel {
            name,
            path: path.to_path_buf(),
            model_type: ModelType::Llm,
            format: ModelFormat::Mlx,
            size_bytes: dir_size(&real_path),
        });
    }

    None
}

/// GGUF models lying directly in `path`, split ones counted once.
fn gguf_models(path: &Path) -> Vec<DiscoveredModel> {
    let Ok(entries) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let files: Vec<(String, u64)> = entries
        .flatten()
        .filter_map(|entry| {
            let size = std::fs::metadata(entry.path()).ok()?.len();
            Some((entry.file_name().to_str()?.to_owned(), size))
        })
        .collect();
    files
        .iter()
        .filter_map(|(file, size)| {
            let name = gguf_model_name(file)?;
            let size_bytes = match file.split_once("-00001-of-") {
                Some((stem, _)) => files
                    .iter()
                    .filter(|(other, _)| other.starts_with(&format!("{stem}-0")))
                    .map(|(_, size)| size)
                    .sum(),
                None => *size,
            };
            Some(DiscoveredModel {
                name: name.to_owned(),
                path: path.join(file),
                model_type: ModelType::Llm,
                format: ModelFormat::Gguf,
                size_bytes,
            })
        })
        .collect()
}

/// Model name of a GGUF file: its stem without the part number. `None` for the files that go
/// with a model without being one, and for every part after the first.
fn gguf_model_name(file: &str) -> Option<&str> {
    let stem = file.strip_suffix(".gguf")?;
    let lower = stem.to_ascii_lowercase();
    if ["mmproj", "imatrix", "lora"].iter().any(|part| lower.contains(part)) {
        return None;
    }
    match stem.split_once("-00001-of-") {
        Some((name, _)) => Some(name),
        None => (!lower.contains("-of-0")).then_some(stem),
    }
}

/// Build a human-friendly model name from the path.
/// For HF cache layout `models--mlx-community--Qwen3-0.6B-4bit/snapshots/<sha>/`
/// returns `Qwen3-0.6B-4bit`.
fn friendly_name(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    for component in rel.components() {
        let s = component.as_os_str().to_string_lossy();
        if let Some(rest) = s.strip_prefix("models--") {
            // models--<org>--<repo>
            if let Some((_, repo)) = rest.rsplit_once("--") {
                return repo.to_string();
            }
            return rest.to_string();
        }
    }
    path.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn dir_size(path: &Path) -> u64 {
    std::fs::read_dir(path).ok().map_or(0, |entries| {
        entries.flatten().map(|e| e.metadata().ok().map_or(0, |m| m.len())).sum()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_models_are_named_after_their_file() {
        assert_eq!(gguf_model_name("Big-Q4-00001-of-00002.gguf"), Some("Big-Q4"));
        assert_eq!(gguf_model_name("Big-Q4-00002-of-00002.gguf"), None);
        assert_eq!(gguf_model_name("Small-Q8_0.gguf"), Some("Small-Q8_0"));
        assert_eq!(gguf_model_name("mmproj-Big-F16.gguf"), None);
        assert_eq!(gguf_model_name("README.md"), None);
    }
}
