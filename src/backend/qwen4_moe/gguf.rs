//! Qwen4-MoE checkpoints stored as GGUF (`general.architecture = qwen4exp`).
//!
//! The file holds the tensors of the original checkpoint under other names, with a few
//! layout changes undone here: value heads listed in another order, projections that share
//! an input merged into one tensor, and norm weights stored with their 1.0 added.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Result};
use half::bf16;
use mlx_rs::Array;

use super::config::{QuantSpec, Qwen4Config, Qwen4TextConfig};
use crate::backend::gguf::{GgufFile, Value, GROUP};

const ARCHITECTURE: &str = "qwen4exp";
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Everything the model needs from a GGUF checkpoint.
pub(super) struct GgufCheckpoint {
    pub config: Qwen4Config,
    /// Tensors under the names of the original checkpoint.
    pub weights: HashMap<String, Array>,
    pub ngrams: Option<NgramTable>,
}

/// The n-gram embedding table, read row by row from the mapped file: macOS keeps the rows in
/// use in memory and drops the others, so its 13 GB never count as memory of the model.
pub(super) struct NgramTable {
    file: Arc<GgufFile>,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
}

impl NgramTable {
    /// Rows `indices` as BF16, `[indices, row length]`.
    pub fn rows(&self, indices: &[i64]) -> Result<Array> {
        let table = self.file.tensor(NGRAM_TABLE)?;
        let rows = indices
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .ok()
                    .filter(|&row| row < table.rows)
                    .ok_or_else(|| anyhow!("n-gram row {index} is outside of the table"))
            })
            .collect::<Result<Vec<_>>>()?;
        // A page missing from memory blocks its reader: several readers keep the disk busy.
        let per_reader = rows.len().div_ceil(16).max(64);
        let parts = std::thread::scope(|scope| {
            let readers: Vec<_> = rows
                .chunks(per_reader)
                .map(|chunk| scope.spawn(move || table.floats(chunk.iter().copied())))
                .collect();
            readers
                .into_iter()
                .map(|reader| reader.join().map_err(|_| anyhow!("n-gram reader failed"))?)
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(bf16_array(
            &parts.concat(),
            &[rows.len() as i32, table.row_len as i32],
        ))
    }
}

pub fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

/// Refuse a model family this engine has no code for, before reading its weights.
pub(super) fn open(path: &Path) -> Result<GgufFile> {
    let file = GgufFile::open(path)?;
    let architecture = file.text("general.architecture")?;
    ensure!(
        architecture == ARCHITECTURE,
        "Velox reads GGUF models of the Qwen4 family only for now; this one is `{architecture}`"
    );
    Ok(file)
}

/// `(token bytes, is ordinary text)` of each id, undoing the GPT-2 byte-to-character table.
pub(super) fn vocabulary(file: &GgufFile) -> Result<Vec<(Vec<u8>, bool)>> {
    const ORDINARY: i64 = 1;
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut bytes: HashMap<char, u8> = HashMap::with_capacity(256);
    let mut shifted = 256u32;
    for byte in 0..=u8::MAX {
        let character = if printable(byte) {
            char::from(byte)
        } else {
            shifted += 1;
            char::from_u32(shifted - 1).ok_or_else(|| anyhow!("invalid byte table"))?
        };
        bytes.insert(character, byte);
    }
    let tokens = file.list("tokenizer.ggml.tokens")?;
    let types = file.ints("tokenizer.ggml.token_type")?;
    ensure!(tokens.len() == types.len(), "the GGUF vocabulary is incomplete");
    tokens
        .iter()
        .zip(types)
        .map(|(token, kind)| {
            let Value::Text(text) = token else {
                bail!("the GGUF vocabulary holds something else than text");
            };
            if kind != ORDINARY {
                return Ok((text.clone().into_bytes(), false));
            }
            let token = text
                .chars()
                .map(|character| bytes.get(&character).copied())
                .collect::<Option<Vec<u8>>>()
                .ok_or_else(|| anyhow!("unexpected character in GGUF token `{text}`"))?;
            Ok((token, true))
        })
        .collect()
}

fn read_config(file: &GgufFile) -> Result<Qwen4Config> {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    let size = |name: &str| file.size(&key(name));
    let recurrent = file.ints(&key("attention.recurrent_layers"))?;
    let drafting_layers = size("nextn_predict_layers").unwrap_or(0);
    let num_hidden_layers = size("block_count")?
        .checked_sub(drafting_layers)
        .filter(|&layers| layers <= recurrent.len())
        .ok_or_else(|| anyhow!("the GGUF layer counts do not match"))?;
    let ratios = file.ints(&key("attention.compress_ratios"))?;
    let head_dim = size("attention.key_length")?;
    let ple_layers = file.ints(&key("ple.layers")).unwrap_or_default();
    let heads_per_ngram = size("ple.heads_per_ngram").unwrap_or(0);
    let ngram_size = size("ple.ngram_size").unwrap_or(0);
    Ok(Qwen4Config {
        text: Qwen4TextConfig {
            vocab_size: file.tensor("token_embd.weight")?.rows,
            hidden_size: size("embedding_length")?,
            num_hidden_layers,
            num_attention_heads: size("attention.head_count")?,
            num_key_value_heads: size("attention.head_count_kv")?,
            head_dim,
            hc_count: size("hyper_connection.count")?,
            hc_lowrank: size("hyper_connection.low_rank")?,
            rms_norm_eps: file.float(&key("attention.layer_norm_rms_epsilon"))? as f32,
            partial_rotary_factor: size("rope.dimension_count")? as f32 / head_dim as f32,
            rope_theta: file.float(&key("rope.freq_base"))? as f32,
            layer_types: recurrent[..num_hidden_layers]
                .iter()
                .map(|&linear| if linear != 0 { "linear_attention" } else { "full_attention" })
                .map(String::from)
                .collect(),
            linear_conv_kernel_dim: size("ssm.conv_kernel")?,
            linear_key_head_dim: size("ssm.state_size")?,
            linear_num_key_heads: size("ssm.group_count")?,
            linear_num_value_heads: size("ssm.time_step_rank")?,
            linear_value_head_dim: size("ssm.inner_size")? / size("ssm.time_step_rank")?.max(1),
            output_gate_type: "sigmoid".to_owned(),
            num_experts_per_tok: size("expert_used_count")?,
            // One-based in the original checkpoint.
            ple_layer_ids: ple_layers.iter().map(|&layer| layer as usize + 1).collect(),
            ple_embed_dim: size("embedding_length_per_layer_input").unwrap_or(0)
                * heads_per_ngram
                * ngram_size.saturating_sub(1),
            ple_conv_kernel_size: size("ple.conv_kernel").unwrap_or(0),
            ngram_size,
            heads_per_ngram,
            split_ngram_parts: 1,
            indexer_n_heads: size("attention.indexer.head_count")?,
            indexer_kv_heads: 1,
            indexer_head_dim: size("attention.indexer.key_length")?,
            indexer_budget: size("attention.indexer.top_k")?,
            indexer_compress_ratio: ratios.iter().copied().max().unwrap_or(0) as usize,
            eos_token_id: u32::try_from(file.int(&key("ple.eos_token_id")).unwrap_or(248_044))?,
        },
        default_quant: QuantSpec::default(),
        per_layer_quant: HashMap::new(),
    })
}

fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
    let values: Vec<bf16> = values.iter().map(|&value| bf16::from_f32(value)).collect();
    Array::from_slice(&values, shape)
}

/// Position in the file of each value head of the original checkpoint: the file lists the
/// first value head of every key head, then the second ones.
fn value_heads(text: &Qwen4TextConfig) -> Vec<usize> {
    let (keys, values) = (text.linear_num_key_heads, text.linear_num_value_heads);
    let per_key = values / keys;
    (0..values)
        .map(|head| head % per_key * keys + head / per_key)
        .collect()
}

/// `width` consecutive positions for each listed block.
fn spread(blocks: &[usize], width: usize) -> impl Iterator<Item = usize> + '_ {
    blocks
        .iter()
        .flat_map(move |&block| block * width..(block + 1) * width)
}

struct Loader<'a> {
    file: &'a GgufFile,
    config: Qwen4Config,
    weights: HashMap<String, Array>,
    heads: Vec<usize>,
}

impl Loader<'_> {
    /// `rows` and column `groups` of a tensor as the projection `name`, quantized when the
    /// file quantizes it.
    fn projection(
        &mut self,
        name: String,
        source: &str,
        rows: &[usize],
        groups: Option<&[usize]>,
        experts: Option<usize>,
    ) -> Result<()> {
        let tensor = self.file.tensor(source)?;
        let shape = |columns: usize| -> Vec<i32> {
            match experts {
                Some(experts) => vec![experts, rows.len() / experts, columns],
                None => vec![rows.len(), columns],
            }
            .into_iter()
            .map(|dim| dim as i32)
            .collect()
        };
        if tensor.kind.affine_bits().is_none() {
            ensure!(groups.is_none(), "`{source}` must be quantized to be split by columns");
            let values = tensor.floats(rows.iter().copied())?;
            self.weights
                .insert(format!("{name}.weight"), bf16_array(&values, &shape(tensor.row_len)));
            return Ok(());
        }
        let all: Vec<usize>;
        let groups = match groups {
            Some(groups) => groups,
            None => {
                all = (0..tensor.row_len / GROUP).collect();
                &all
            }
        };
        let packed = tensor.affine(rows, groups)?;
        let scales_shape = shape(groups.len());
        self.weights.insert(
            format!("{name}.weight"),
            Array::from_slice(&packed.weight, &shape(groups.len() * packed.bits)),
        );
        self.weights.insert(
            format!("{name}.scales"),
            Array::from_slice(&packed.scales, &scales_shape),
        );
        self.weights.insert(
            format!("{name}.biases"),
            Array::from_slice(&packed.biases, &scales_shape),
        );
        self.config.per_layer_quant.insert(
            name,
            QuantSpec { bits: packed.bits as i32, group_size: GROUP as i32 },
        );
        Ok(())
    }

    fn whole(&mut self, name: String, source: &str) -> Result<()> {
        let rows: Vec<usize> = (0..self.file.tensor(source)?.rows).collect();
        self.projection(name, source, &rows, None, None)
    }

    /// A plain tensor, with `undo` applied to each value.
    fn plain(
        &mut self,
        name: String,
        source: &str,
        shape: &[i32],
        rows: &[usize],
        undo: fn(f32) -> f32,
    ) -> Result<()> {
        let tensor = self.file.tensor(source)?;
        ensure!(tensor.kind.affine_bits().is_none(), "`{source}` must not be quantized");
        let values: Vec<f32> = tensor
            .floats(rows.iter().copied())?
            .into_iter()
            .map(undo)
            .collect();
        ensure!(
            values.len() as i64 == shape.iter().map(|&dim| i64::from(dim)).product::<i64>(),
            "unexpected size of `{source}`"
        );
        self.weights.insert(name, bf16_array(&values, shape));
        Ok(())
    }

    /// Norm weight, stored in the file with its 1.0 added.
    fn norm(&mut self, name: String, source: &str) -> Result<()> {
        let len = self.file.tensor(source)?.row_len as i32;
        self.plain(format!("{name}.weight"), source, &[len], &[0], |value| value - 1.0)
    }

    fn hyper_connection(&mut self, name: &str, source: &str) -> Result<()> {
        let low_rank = self.config.text.hc_lowrank;
        let streams = self.config.text.hc_count;
        let down: Vec<usize> = (0..low_rank).collect();
        let inject: Vec<usize> = (low_rank..low_rank + streams).collect();
        let merged = format!("{source}_down_inject.weight");
        self.norm(format!("{name}.hc_norm"), &format!("{source}_norm.weight"))?;
        self.projection(format!("{name}.input_mix_weight_down"), &merged, &down, None, None)?;
        self.projection(format!("{name}.block_inject_weight"), &merged, &inject, None, None)?;
        self.whole(format!("{name}.input_mix_weight_up"), &format!("{source}_up.weight"))
    }

    fn mixer(&mut self, name: &str, source: &str) -> Result<()> {
        self.norm(format!("{name}.hc_norm"), &format!("{source}_norm.weight"))?;
        self.whole(format!("{name}.input_mix_weight_down"), &format!("{source}_down.weight"))?;
        self.whole(format!("{name}.input_mix_weight_up"), &format!("{source}_up.weight"))
    }

    fn experts(&mut self, name: &str, source: &str) -> Result<()> {
        for side in ["gate", "up", "down"] {
            let tensor = format!("{source}.ffn_{side}_exps.weight");
            let rows: Vec<usize> = (0..self.file.tensor(&tensor)?.rows).collect();
            self.projection(
                format!("{name}.switch_mlp.{side}_proj"),
                &tensor,
                &rows,
                None,
                Some(self.file.tensor(&format!("{source}.ffn_gate_inp.weight"))?.rows),
            )?;
            self.whole(
                format!("{name}.shared_expert.{side}_proj"),
                &format!("{source}.ffn_{side}_shexp.weight"),
            )?;
        }
        self.whole(format!("{name}.gate"), &format!("{source}.ffn_gate_inp.weight"))?;
        self.whole(
            format!("{name}.shared_expert_gate"),
            &format!("{source}.ffn_gate_inp_shexp.weight"),
        )
    }

    fn full_attention(&mut self, name: &str, source: &str) -> Result<()> {
        for (part, tensor) in [("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")] {
            self.whole(format!("{name}.{part}_proj"), &format!("{source}.attn_{tensor}.weight"))?;
        }
        for side in ["q", "k"] {
            self.norm(format!("{name}.{side}_norm"), &format!("{source}.attn_{side}_norm.weight"))?;
            self.norm(
                format!("{name}.indexer.{side}_layernorm"),
                &format!("{source}.indexer.{side}_norm.weight"),
            )?;
        }
        let mut index = Vec::new();
        let mut columns = 0;
        for side in ["q", "k"] {
            let tensor = self.file.tensor(&format!("{source}.indexer.{side}_proj.weight"))?;
            columns = tensor.row_len;
            index.extend(tensor.floats(0..tensor.rows)?);
        }
        let shape = [(index.len() / columns) as i32, columns as i32];
        self.weights.insert(
            format!("{name}.indexer.index_qk_proj.weight"),
            bf16_array(&index, &shape),
        );
        Ok(())
    }

    fn linear_attention(&mut self, name: &str, source: &str) -> Result<()> {
        let text = &self.config.text;
        let heads = self.heads.clone();
        let head_dim = text.linear_value_head_dim;
        let width = heads.len() * head_dim;
        let qk_rows = 2 * text.linear_num_key_heads * text.linear_key_head_dim;
        let kernel = text.linear_conv_kernel_dim as i32;
        let qkv: Vec<usize> = (0..qk_rows)
            .chain(spread(&heads, head_dim).map(|row| qk_rows + row))
            .collect();
        let z: Vec<usize> = spread(&heads, head_dim)
            .map(|row| qk_rows + width + row)
            .collect();
        let alpha: Vec<usize> = heads.iter().map(|&head| heads.len() + head).collect();
        let columns: Vec<usize> = spread(&heads, head_dim / GROUP).collect();

        let merged = format!("{source}.attn_qkv_gate.weight");
        self.projection(format!("{name}.in_proj_qkv"), &merged, &qkv, None, None)?;
        self.projection(format!("{name}.in_proj_z"), &merged, &z, None, None)?;
        let merged = format!("{source}.ssm_beta_alpha.weight");
        self.projection(format!("{name}.in_proj_b"), &merged, &heads, None, None)?;
        self.projection(format!("{name}.in_proj_a"), &merged, &alpha, None, None)?;
        let out = format!("{source}.ssm_out.weight");
        let rows: Vec<usize> = (0..self.file.tensor(&out)?.rows).collect();
        self.projection(format!("{name}.out_proj"), &out, &rows, Some(&columns), None)?;
        self.plain(
            format!("{name}.conv1d.weight"),
            &format!("{source}.ssm_conv1d.weight"),
            &[qkv.len() as i32, kernel, 1],
            &qkv,
            |value| value,
        )?;
        let norm_len = [head_dim as i32];
        self.plain(
            format!("{name}.norm.weight"),
            &format!("{source}.ssm_norm.weight"),
            &norm_len,
            &[0],
            |value| value,
        )?;
        // One value per head, all in the same row.
        let per_head = |tensor: &str, undo: fn(f32) -> f32| -> Result<Array> {
            let values = self.file.tensor(tensor)?.floats([0])?;
            ensure!(values.len() == heads.len(), "unexpected size of `{tensor}`");
            let ordered: Vec<f32> = heads.iter().map(|&head| undo(values[head])).collect();
            Ok(bf16_array(&ordered, &[heads.len() as i32]))
        };
        let a_log = per_head(&format!("{source}.ssm_a"), |value| (-value).ln())?;
        let dt_bias = per_head(&format!("{source}.ssm_dt.bias"), |value| value)?;
        self.weights.insert(format!("{name}.A_log"), a_log);
        self.weights.insert(format!("{name}.dt_bias"), dt_bias);
        Ok(())
    }

    fn ngram_layer(&mut self, name: &str, source: &str) -> Result<()> {
        for side in ["key", "value"] {
            self.whole(format!("{name}.{side}_proj"), &format!("{source}.ple_{side}.weight"))?;
        }
        for norm in ["key", "query", "conv"] {
            self.norm(format!("{name}.norm_{norm}"), &format!("{source}.ple_norm_{norm}.weight"))?;
        }
        let conv = format!("{source}.ple_conv1d.weight");
        let tensor = self.file.tensor(&conv)?;
        let rows: Vec<usize> = (0..tensor.rows).collect();
        let shape = [tensor.rows as i32, tensor.row_len as i32, 1];
        self.plain(format!("{name}.conv1d.weight"), &conv, &shape, &rows, |value| value)
    }

    fn drafting_head(&mut self, source: &str) -> Result<()> {
        self.hyper_connection("mtp.layers.0.attn_hyper_connection", &format!("{source}.hc_attn"))?;
        self.hyper_connection("mtp.layers.0.mlp_hyper_connection", &format!("{source}.hc_ffn"))?;
        self.full_attention("mtp.layers.0.self_attn", source)?;
        self.experts("mtp.layers.0.mlp", source)?;
        self.norm("mtp.pre_fc_norm_embedding".into(), &format!("{source}.nextn.enorm.weight"))?;
        self.norm("mtp.pre_fc_norm_hidden".into(), &format!("{source}.nextn.hnorm.weight"))?;
        self.mixer("mtp.hyper_connection_mixer", &format!("{source}.nextn.hc_head"))?;
        // `[embedding | hidden]` along the input.
        let merged = format!("{source}.nextn.eh_proj.weight");
        let tensor = self.file.tensor(&merged)?;
        let rows: Vec<usize> = (0..tensor.rows).collect();
        let columns: Vec<usize> = (0..tensor.row_len / GROUP).collect();
        let (embedding, hidden) = columns.split_at(columns.len() / 2);
        self.projection("mtp.fc_embedding".into(), &merged, &rows, Some(embedding), None)?;
        self.projection("mtp.fc_hidden".into(), &merged, &rows, Some(hidden), None)
    }
}

pub(super) fn load(path: &Path) -> Result<GgufCheckpoint> {
    let file = Arc::new(open(path)?);
    let config = read_config(&file)?;
    super::exact::check_layout(&config.text)?;
    let ple_layer = config.text.ple_layer_ids.first().map(|&layer| layer - 1);
    let ngrams = ple_layer
        .map(|_| -> Result<NgramTable> {
            let values = |name: &str| file.ints(&format!("{ARCHITECTURE}.ple.{name}"));
            file.read_ahead(NGRAM_TABLE)?;
            Ok(NgramTable {
                file: file.clone(),
                multipliers: values("layer_multipliers")?,
                head_vocab_sizes: values("head_vocab_sizes")?,
                head_offsets: values("head_offsets")?,
            })
        })
        .transpose()?;
    let mut loader = Loader {
        heads: value_heads(&config.text),
        file: &file,
        config,
        weights: HashMap::with_capacity(3200),
    };

    let root = "language_model.model";
    let layers = loader.config.text.num_hidden_layers;
    for index in 0..layers {
        let (name, source) = (format!("{root}.layers.{index}"), format!("blk.{index}"));
        loader.hyper_connection(&format!("{name}.attn_hyper_connection"), &format!("{source}.hc_attn"))?;
        loader.hyper_connection(&format!("{name}.mlp_hyper_connection"), &format!("{source}.hc_ffn"))?;
        if loader.config.text.layer_types[index] == "linear_attention" {
            loader.linear_attention(&format!("{name}.linear_attn"), &source)?;
        } else {
            loader.full_attention(&format!("{name}.self_attn"), &source)?;
        }
        loader.experts(&format!("{name}.mlp"), &source)?;
        if ple_layer == Some(index) {
            loader.ngram_layer(&format!("{name}.ple"), &source)?;
        }
    }
    loader.whole(format!("{root}.embed_tokens"), "token_embd.weight")?;
    loader.whole("language_model.lm_head".into(), "output.weight")?;
    loader.mixer(&format!("{root}.hyper_connection_mixer"), "output_hc")?;
    let drafting = format!("blk.{layers}");
    if file.has_tensor(&format!("{drafting}.nextn.eh_proj.weight")) {
        loader.drafting_head(&drafting)?;
    }
    Ok(GgufCheckpoint {
        config: loader.config,
        weights: loader.weights,
        ngrams,
    })
}
