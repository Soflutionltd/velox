//! Backend-agnostic MTPLX speculative sampling primitives.
//!
//! These functions mirror the acceptance contract used by MTPLX:
//! accept a draft token with `min(1, p_target / q_draft)`, otherwise sample
//! from the normalized positive residual `(p_target - q_draft)+`.

use anyhow::{bail, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct SamplerContract {
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct DraftLmHeadContract {
    pub bits: u32,
    pub group_size: u32,
    pub mode: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RuntimeContract {
    pub arch_id: String,
    pub mtp_depth_max: u32,
    pub sampler: Option<SamplerContract>,
    pub recommended_draft_sampler: Option<SamplerContract>,
    pub recommended_draft_lm_head: Option<DraftLmHeadContract>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelMtpSupport {
    pub model_dir: PathBuf,
    pub contract_path: PathBuf,
    pub mtp_path: PathBuf,
    pub runtime: RuntimeContract,
}

pub fn inspect_model_dir(model_path: impl AsRef<Path>) -> Result<Option<ModelMtpSupport>> {
    let model_path = model_path.as_ref();
    let model_dir = if model_path.is_file() {
        model_path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("model file has no parent directory"))?
    } else {
        model_path
    };

    let contract_path = model_dir.join("mtplx_runtime.json");
    let mtp_path = model_dir.join("mtp.safetensors");
    if !contract_path.exists() || !mtp_path.exists() {
        return Ok(None);
    }

    let text = std::fs::read_to_string(&contract_path)?;
    let runtime: RuntimeContract = serde_json::from_str(&text)?;
    Ok(Some(ModelMtpSupport {
        model_dir: model_dir.to_path_buf(),
        contract_path,
        mtp_path,
        runtime,
    }))
}

pub fn acceptance_probability(target_probability: f64, draft_probability: f64) -> f64 {
    if draft_probability <= 0.0 {
        if target_probability > 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (target_probability / draft_probability).min(1.0)
    }
}

pub fn residual_distribution(target: &[f64], draft: &[f64]) -> Result<Vec<f64>> {
    if target.len() != draft.len() {
        bail!(
            "target/draft vocab mismatch: target={}, draft={}",
            target.len(),
            draft.len()
        );
    }
    if target.is_empty() {
        bail!("cannot build residual distribution from empty vocab");
    }

    let mut residual: Vec<f64> = target
        .iter()
        .zip(draft)
        .map(|(p, q)| (p - q).max(0.0))
        .collect();
    let mut total: f64 = residual.iter().sum();

    if total <= 0.0 {
        residual.copy_from_slice(target);
        total = residual.iter().sum();
    }
    if total <= 0.0 || !total.is_finite() {
        bail!("cannot normalize residual distribution");
    }

    for probability in &mut residual {
        *probability /= total;
    }
    Ok(residual)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn acceptance_probability_caps_at_one() {
        assert_eq!(acceptance_probability(0.8, 0.4), 1.0);
        assert!((acceptance_probability(0.2, 0.6) - (1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn residual_distribution_uses_positive_target_minus_draft_mass() {
        let residual = residual_distribution(&[0.6, 0.3, 0.1], &[0.2, 0.5, 0.3]).unwrap();

        assert!((residual.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(residual[0], 1.0);
        assert_eq!(residual[1], 0.0);
        assert_eq!(residual[2], 0.0);
    }

    #[test]
    fn inspect_model_dir_reads_mtplx_contract_when_sidecar_exists() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("velox-mtplx-test-{nonce}"));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("mtp.safetensors"), b"stub").unwrap();
        std::fs::write(
            dir.join("mtplx_runtime.json"),
            r#"{
              "arch_id": "qwen3-next-mtp",
              "mtp_depth_max": 3,
              "sampler": {"temperature": 0.6, "top_k": 20, "top_p": 0.95},
              "recommended_draft_sampler": {"temperature": 0.7, "top_k": 20, "top_p": 0.95},
              "recommended_draft_lm_head": {"bits": 3, "group_size": 64, "mode": "affine"}
            }"#,
        )
        .unwrap();

        let support = inspect_model_dir(&dir).unwrap().unwrap();

        assert_eq!(support.runtime.arch_id, "qwen3-next-mtp");
        assert_eq!(support.runtime.mtp_depth_max, 3);
        assert_eq!(
            support.runtime.recommended_draft_lm_head.unwrap(),
            DraftLmHeadContract {
                bits: 3,
                group_size: 64,
                mode: "affine".to_string(),
            }
        );

        std::fs::remove_dir_all(dir).unwrap();
    }
}
