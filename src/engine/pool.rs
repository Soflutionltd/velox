// Engine pool: multi-model serving with LRU eviction, TTL, memory limits
// Reference: /tmp/omlx-install/omlx/engine_pool.py (921 lines)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use parking_lot::RwLock;
use crate::backend::traits::*;
use crate::model::discovery::{DiscoveredModel, ModelFormat};

struct LoadedModel {
    handle: ModelHandle,
    last_used: std::time::Instant,
    pinned: bool,
    size_bytes: u64,
}

pub struct EnginePool {
    models: RwLock<HashMap<String, LoadedModel>>,
    discovered: RwLock<Vec<DiscoveredModel>>,
    backend: Arc<dyn InferenceBackend>,
    max_memory_bytes: u64,
    model_dir: PathBuf,
    /// Held while a model loads: a second request for it must wait, not read 30 GB again.
    loading: tokio::sync::Mutex<()>,
}

impl EnginePool {
    pub fn backend_ref(&self) -> &dyn InferenceBackend {
        &*self.backend
    }

    pub fn backend_arc(&self) -> std::sync::Arc<dyn InferenceBackend> {
        self.backend.clone()
    }

    pub fn new(backend: Arc<dyn InferenceBackend>, model_dir: PathBuf, max_memory_bytes: u64) -> Self {
        let discovered = crate::model::discovery::discover_models(&model_dir);
        tracing::info!("Engine pool: discovered {} models", discovered.len());
        Self {
            models: RwLock::new(HashMap::new()),
            discovered: RwLock::new(discovered),
            backend,
            max_memory_bytes,
            model_dir,
            loading: tokio::sync::Mutex::new(()),
        }
    }

    fn loaded_handle(&self, name: &str) -> Option<ModelHandle> {
        let mut models = self.models.write();
        let loaded = models.get_mut(name)?;
        loaded.last_used = std::time::Instant::now();
        Some(ModelHandle {
            id: loaded.handle.id.clone(),
            path: loaded.handle.path.clone(),
            model_type: loaded.handle.model_type.clone(),
            params_total: loaded.handle.params_total,
            params_active: loaded.handle.params_active,
        })
    }

    /// Get or load a model by name
    pub async fn get_model(&self, name: &str) -> anyhow::Result<ModelHandle> {
        // Find in discovered models
        let model_info = {
            let disc = self.discovered.read();
            disc.iter()
                .find(|m| m.name == name)
                .or_else(|| disc.iter().find(|m| m.name.contains(name)))
                .cloned()
        };
        let info = model_info.ok_or_else(|| anyhow::anyhow!("Model '{}' not found", name))?;

        if let Some(handle) = self.loaded_handle(&info.name) {
            return Ok(handle);
        }
        let _loading = self.loading.lock().await;
        if let Some(handle) = self.loaded_handle(&info.name) {
            return Ok(handle);
        }

        // Evict LRU if needed
        self.evict_if_needed(info.size_bytes).await;

        // Load the model
        tracing::info!("Loading model: {} ({:?})", info.name, info.format);
        let handle = self.backend.load_model(&info.path).await?;
        let loaded = LoadedModel {
            handle: ModelHandle {
                id: handle.id.clone(),
                path: handle.path.clone(),
                model_type: handle.model_type.clone(),
                params_total: handle.params_total,
                params_active: handle.params_active,
            },
            last_used: std::time::Instant::now(),
            pinned: false,
            size_bytes: info.size_bytes,
        };
        self.models.write().insert(info.name.clone(), loaded);
        Ok(handle)
    }

    /// Frees the models that received no request for `idle`. A running answer keeps its own
    /// reference to the model and finishes normally.
    pub async fn unload_idle(&self, idle: std::time::Duration) {
        let expired: Vec<(String, ModelHandle)> = {
            let mut models = self.models.write();
            let names: Vec<String> = models
                .iter()
                .filter(|(_, m)| !m.pinned && m.last_used.elapsed() >= idle)
                .map(|(name, _)| name.clone())
                .collect();
            names
                .into_iter()
                .filter_map(|name| models.remove(&name).map(|m| (name, m.handle)))
                .collect()
        };
        for (name, handle) in expired {
            tracing::info!("Unloading model: {} (idle)", name);
            if let Err(e) = self.backend.unload_model(&handle).await {
                tracing::error!("Could not unload {name}: {e:#}");
            }
        }
    }

    async fn evict_if_needed(&self, needed_bytes: u64) {
        // Phase 1: figure out what to evict while holding the lock briefly,
        // then release before awaiting backend.unload_model to keep the
        // surrounding future Send.
        let to_evict: Vec<(String, ModelHandle)> = {
            let models = self.models.read();
            let current: u64 = models.values().map(|m| m.size_bytes).sum();
            if current + needed_bytes <= self.max_memory_bytes {
                return;
            }
            let mut candidates: Vec<(String, std::time::Instant, u64)> = models
                .iter()
                .filter(|(_, m)| !m.pinned)
                .map(|(k, m)| (k.clone(), m.last_used, m.size_bytes))
                .collect();
            candidates.sort_by_key(|(_, t, _)| *t);

            let mut planned: Vec<(String, ModelHandle)> = Vec::new();
            let mut freed: u64 = 0;
            for (name, _, size) in candidates {
                if current + needed_bytes <= self.max_memory_bytes + freed {
                    break;
                }
                if let Some(loaded) = models.get(&name) {
                    planned.push((
                        name.clone(),
                        ModelHandle {
                            id: loaded.handle.id.clone(),
                            path: loaded.handle.path.clone(),
                            model_type: loaded.handle.model_type.clone(),
                            params_total: loaded.handle.params_total,
                            params_active: loaded.handle.params_active,
                        },
                    ));
                    freed += size;
                }
            }
            planned
        };

        for (name, handle) in to_evict {
            // Remove from map (short critical section, no await held)
            self.models.write().remove(&name);
            tracing::info!("Evicting model: {} (LRU)", name);
            let _ = self.backend.unload_model(&handle).await;
        }
    }

    pub fn list_models(&self) -> Vec<String> {
        let disc = self.discovered.read();
        disc.iter().map(|m| m.name.clone()).collect()
    }

    pub fn loaded_models(&self) -> Vec<String> {
        self.models.read().keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct SlowBackend {
        loads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl InferenceBackend for SlowBackend {
        async fn load_model(&self, path: &Path) -> anyhow::Result<ModelHandle> {
            self.loads.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            Ok(ModelHandle {
                id: "big".into(),
                path: path.display().to_string(),
                model_type: ModelType::Llm,
                params_total: 0,
                params_active: 0,
            })
        }
        async fn unload_model(&self, _: &ModelHandle) -> anyhow::Result<()> {
            Ok(())
        }
        async fn generate(
            &self,
            _: &ModelHandle,
            _: &GenerateRequest,
        ) -> anyhow::Result<GenerateResult> {
            anyhow::bail!("not used")
        }
        async fn prefill(&self, _: &ModelHandle, _: &[u32]) -> anyhow::Result<PrefillResult> {
            anyhow::bail!("not used")
        }
        async fn embed(&self, _: &ModelHandle, _: &str) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("not used")
        }
        fn backend_name(&self) -> &str {
            "slow"
        }
        fn available() -> bool {
            true
        }
    }

    #[tokio::test]
    async fn requests_arriving_together_load_the_model_once() {
        let backend = Arc::new(SlowBackend::default());
        let pool = EnginePool::new(backend.clone(), PathBuf::from("/nonexistent"), u64::MAX);
        pool.discovered.write().push(DiscoveredModel {
            name: "big-model".into(),
            path: PathBuf::from("/nonexistent/big-model"),
            model_type: ModelType::Llm,
            format: ModelFormat::Mlx,
            size_bytes: 1,
        });
        let (first, second, partial) = tokio::join!(
            pool.get_model("big-model"),
            pool.get_model("big-model"),
            pool.get_model("big")
        );
        assert!(first.is_ok() && second.is_ok() && partial.is_ok());
        assert_eq!(backend.loads.load(Ordering::SeqCst), 1);
    }
}
