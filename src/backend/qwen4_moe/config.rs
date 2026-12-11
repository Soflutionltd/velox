//! Configuration and per-layer quantization parser for `qwen4_moe` checkpoints.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct QuantSpec {
    #[serde(default = "default_bits")]
    pub bits: i32,
    #[serde(default = "default_group_size")]
    pub group_size: i32,
}

fn default_bits() -> i32 {
    4
}
fn default_group_size() -> i32 {
    64
}

impl Default for QuantSpec {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub output_gate_type: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub eos_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub text: Qwen4TextConfig,
    pub default_quant: QuantSpec,
    pub per_layer_quant: HashMap<String, QuantSpec>,
}

impl Qwen4Config {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let raw_text = std::fs::read_to_string(model_dir.join("config.json"))
            .with_context(|| format!("read config.json in {:?}", model_dir))?;
        let root: serde_json::Value = serde_json::from_str(&raw_text)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_usize = |k: &str, default: usize| -> usize {
            tc.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let get_f32 = |k: &str, default: f32| -> f32 {
            tc.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(default)
        };

        let layer_types: Vec<String> = tc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let ple_layer_ids: Vec<usize> = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();

        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| tc.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10_000_000.0) as f32;

        let eos_token_id = match tc.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(248044) as u32,
            Some(serde_json::Value::Array(arr)) => arr
                .first()
                .and_then(|v| v.as_u64())
                .unwrap_or(248044) as u32,
            _ => 248044,
        };

        let text = Qwen4TextConfig {
            vocab_size: get_usize("vocab_size", 248320),
            hidden_size: get_usize("hidden_size", 2048),
            num_hidden_layers: get_usize("num_hidden_layers", 40),
            num_attention_heads: get_usize("num_attention_heads", 16),
            num_key_value_heads: get_usize("num_key_value_heads", 2),
            head_dim: get_usize("head_dim", 256),
            hc_count: get_usize("hc_count", 4),
            hc_lowrank: get_usize("hc_lowrank", 256),
            rms_norm_eps: get_f32("rms_norm_eps", 1e-6),
            partial_rotary_factor: get_f32("partial_rotary_factor", 0.25),
            rope_theta,
            layer_types,
            linear_conv_kernel_dim: get_usize("linear_conv_kernel_dim", 4),
            linear_key_head_dim: get_usize("linear_key_head_dim", 128),
            linear_num_key_heads: get_usize("linear_num_key_heads", 16),
            linear_num_value_heads: get_usize("linear_num_value_heads", 32),
            linear_value_head_dim: get_usize("linear_value_head_dim", 128),
            output_gate_type: tc
                .get("output_gate_type")
                .and_then(|v| v.as_str())
                .unwrap_or("sigmoid")
                .to_string(),
            num_experts: get_usize("num_experts", 256),
            num_experts_per_tok: get_usize("num_experts_per_tok", 8),
            moe_intermediate_size: get_usize("moe_intermediate_size", 512),
            shared_expert_intermediate_size: get_usize("shared_expert_intermediate_size", 512),
            ple_layer_ids,
            ple_embed_dim: get_usize("ple_embed_dim", 2048),
            ple_conv_kernel_size: get_usize("ple_conv_kernel_size", 4),
            ngram_size: get_usize("ngram_size", 3),
            heads_per_ngram: get_usize("heads_per_ngram", 8),
            split_ngram_parts: get_usize("split_ngram_parts", 128),
            indexer_n_heads: get_usize("indexer_n_heads", 4),
            indexer_kv_heads: get_usize("indexer_kv_heads", 1),
            indexer_head_dim: get_usize("indexer_head_dim", 128),
            indexer_budget: get_usize("indexer_budget", 2048),
            indexer_compress_ratio: get_usize("indexer_compress_ratio", 4),
            eos_token_id,
        };

        let mut default_quant = QuantSpec::default();
        let mut per_layer_quant = HashMap::new();
        if let Some(qobj) = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .and_then(|v| v.as_object())
        {
            if let Some(b) = qobj.get("bits").and_then(|v| v.as_i64()) {
                default_quant.bits = b as i32;
            }
            if let Some(g) = qobj.get("group_size").and_then(|v| v.as_i64()) {
                default_quant.group_size = g as i32;
            }
            for (k, v) in qobj {
                if let Some(obj) = v.as_object() {
                    let bits = obj
                        .get("bits")
                        .and_then(|x| x.as_i64())
                        .map(|x| x as i32)
                        .unwrap_or(default_quant.bits);
                    let group_size = obj
                        .get("group_size")
                        .and_then(|x| x.as_i64())
                        .map(|x| x as i32)
                        .unwrap_or(default_quant.group_size);
                    per_layer_quant.insert(k.clone(), QuantSpec { bits, group_size });
                }
            }
        }

        Ok(Self {
            text,
            default_quant,
            per_layer_quant,
        })
    }

    pub fn quant_for(&self, prefix: &str) -> QuantSpec {
        self.per_layer_quant
            .get(prefix)
            .copied()
            .unwrap_or(self.default_quant)
    }

    pub fn rope_dims(&self) -> i32 {
        ((self.text.head_dim as f32) * self.text.partial_rotary_factor).round() as i32
    }
}
