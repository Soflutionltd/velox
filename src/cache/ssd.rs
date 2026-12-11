//! SSD cold tier: persisted KV blocks in safetensors format with atomic writes
//! and LRU eviction bounded by `max_size_bytes`.
//!
//! Blocks evicted from hot RAM cache are written to SSD. On the next request
//! with a matching prefix hash, blocks can be restored from SSD in milliseconds
//! instead of recomputing prefill from scratch, and persist across restarts.

use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// A named tensor payload persisted inside a KV block `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvTensorPayload {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Statistics for the on-disk SSD KV cache.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SsdCacheStats {
    pub block_count: usize,
    pub total_bytes: u64,
    pub max_size_bytes: u64,
}

pub struct SsdCache {
    cache_dir: PathBuf,
    max_size_bytes: u64,
}

impl SsdCache {
    pub fn new(cache_dir: impl AsRef<Path>, max_size_bytes: u64) -> std::io::Result<Self> {
        let dir = cache_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            cache_dir: dir,
            max_size_bytes,
        })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn max_size_bytes(&self) -> u64 {
        self.max_size_bytes
    }

    /// Store raw bytes as a single `kv_raw` U8 safetensors block, atomically,
    /// enforcing the LRU size budget.
    pub fn store(&self, block_id: u64, data: &[u8]) -> std::io::Result<()> {
        let tensor = KvTensorPayload {
            name: "kv_raw".to_string(),
            dtype: Dtype::U8,
            shape: vec![data.len()],
            data: data.to_vec(),
        };
        self.store_tensors(block_id, &[tensor])
    }

    /// Store structured KV tensors (e.g. per-layer K and V buffers) in a real
    /// `.safetensors` file using atomic write-then-rename.
    pub fn store_tensors(
        &self,
        block_id: u64,
        tensors: &[KvTensorPayload],
    ) -> std::io::Result<()> {
        let mut views: HashMap<&str, TensorView<'_>> = HashMap::with_capacity(tensors.len());
        for t in tensors {
            let view = TensorView::new(t.dtype, t.shape.clone(), &t.data).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid safetensor '{}': {e}", t.name),
                )
            })?;
            views.insert(t.name.as_str(), view);
        }

        let serialized = safetensors::serialize(&views, &None).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("safetensors serialize failed: {e}"),
            )
        })?;

        let path = self.block_path(block_id);
        let tmp_path = self.cache_dir.join(format!(
            ".kv_block_{block_id}.{}.tmp",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::write(&tmp_path, &serialized)?;
        std::fs::rename(&tmp_path, &path)?;

        self.evict_if_needed(Some(block_id))?;
        Ok(())
    }

    /// Restore a raw `kv_raw` block stored via [`SsdCache::store`].
    pub fn restore(&self, block_id: u64) -> std::io::Result<Vec<u8>> {
        let tensors = self.restore_tensors(block_id)?;
        tensors
            .into_iter()
            .find(|t| t.name == "kv_raw")
            .map(|t| t.data)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("block {block_id} missing 'kv_raw' tensor"),
                )
            })
    }

    /// Restore all named KV tensors from a persisted `.safetensors` block.
    pub fn restore_tensors(&self, block_id: u64) -> std::io::Result<Vec<KvTensorPayload>> {
        let path = self.block_path(block_id);
        let bytes = std::fs::read(&path)?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("corrupt safetensors block {block_id}: {e}"),
            )
        })?;

        let mut out = Vec::new();
        for (name, view) in st.tensors() {
            out.push(KvTensorPayload {
                name,
                dtype: view.dtype(),
                shape: view.shape().to_vec(),
                data: view.data().to_vec(),
            });
        }
        Ok(out)
    }

    /// Check if a block exists on SSD.
    pub fn contains(&self, block_id: u64) -> bool {
        self.block_path(block_id).is_file()
    }

    /// Delete a block from SSD.
    pub fn delete(&self, block_id: u64) -> std::io::Result<()> {
        let path = self.block_path(block_id);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Total bytes occupied by persisted `.safetensors` blocks in `cache_dir`.
    pub fn total_size(&self) -> u64 {
        self.stats().total_bytes
    }

    /// Return current block count and disk usage.
    pub fn stats(&self) -> SsdCacheStats {
        let mut total_bytes = 0u64;
        let mut block_count = 0usize;
        if let Ok(entries) = std::fs::read_dir(&self.cache_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    if let Ok(meta) = entry.metadata() {
                        total_bytes = total_bytes.saturating_add(meta.len());
                        block_count += 1;
                    }
                }
            }
        }
        SsdCacheStats {
            block_count,
            total_bytes,
            max_size_bytes: self.max_size_bytes,
        }
    }

    /// Evict oldest `.safetensors` blocks until disk usage is within `max_size_bytes`.
    fn evict_if_needed(&self, protect_block: Option<u64>) -> std::io::Result<()> {
        if self.max_size_bytes == 0 {
            return Ok(());
        }
        let protected_name = protect_block.map(|id| format!("kv_block_{id}.safetensors"));
        let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total = 0u64;

        for entry in std::fs::read_dir(&self.cache_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
                continue;
            }
            let meta = entry.metadata()?;
            let size = meta.len();
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            total = total.saturating_add(size);
            files.push((path, size, modified));
        }

        if total <= self.max_size_bytes {
            return Ok(());
        }

        // Oldest first.
        files.sort_by_key(|(_, _, mtime)| *mtime);
        for (path, size, _) in files {
            if total <= self.max_size_bytes {
                break;
            }
            if protected_name
                .as_deref()
                .is_some_and(|p| path.file_name().and_then(|f| f.to_str()) == Some(p))
            {
                continue;
            }
            if std::fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(size);
            }
        }
        Ok(())
    }

    fn block_path(&self, block_id: u64) -> PathBuf {
        self.cache_dir
            .join(format!("kv_block_{block_id}.safetensors"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    fn temp_cache_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("velox-ssd-cache-{label}-{nonce}"))
    }

    #[test]
    fn store_and_restore_safetensors_roundtrip() {
        let dir = temp_cache_dir("roundtrip");
        let cache = SsdCache::new(&dir, 1024 * 1024).unwrap();

        let payload = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        cache.store(42, &payload).unwrap();

        assert!(cache.contains(42));
        assert!(cache.total_size() > payload.len() as u64);
        assert_eq!(cache.restore(42).unwrap(), payload);

        cache.delete(42).unwrap();
        assert!(!cache.contains(42));
        assert_eq!(cache.total_size(), 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn store_and_restore_named_kv_tensors() {
        let dir = temp_cache_dir("tensors");
        let cache = SsdCache::new(&dir, 1024 * 1024).unwrap();

        let k = KvTensorPayload {
            name: "layer_0.k".into(),
            dtype: Dtype::F16,
            shape: vec![2, 4],
            data: vec![0u8; 16],
        };
        let v = KvTensorPayload {
            name: "layer_0.v".into(),
            dtype: Dtype::F16,
            shape: vec![2, 4],
            data: vec![7u8; 16],
        };
        cache.store_tensors(9, &[k.clone(), v.clone()]).unwrap();

        let mut restored = cache.restore_tensors(9).unwrap();
        restored.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(restored, vec![k, v]);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn evicts_oldest_blocks_when_over_budget() {
        let dir = temp_cache_dir("evict");
        // Budget fits roughly 1 block (~280 bytes) but not 2.
        let cache = SsdCache::new(&dir, 320).unwrap();

        cache.store(1, &[0xAAu8; 200]).unwrap();
        std::thread::sleep(Duration::from_millis(15));
        cache.store(2, &[0xBBu8; 200]).unwrap();

        assert!(!cache.contains(1), "oldest block should be evicted");
        assert!(cache.contains(2), "newest block should survive");
        assert!(cache.total_size() <= 320);

        let _ = std::fs::remove_dir_all(dir);
    }
}
