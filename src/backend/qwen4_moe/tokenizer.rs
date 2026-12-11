//! Pure Rust Tiktoken BPE tokenizer and Qwen4 chat encoder.
//!
//! Loads `tiktoken.model` (248,044 base BPE ranks) + `tokenizer_config.json`
//! (276 special/reserved tokens = 248,320 total vocab) directly with zero Python.

use anyhow::{Context, Result};
use base64::Engine;
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

use crate::backend::traits::ChatMessage;

const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_by_id: HashMap<u32, String>,
    regex: Regex,
    pub eos_ids: Vec<u32>,
    pub im_start_id: u32,
    pub im_end_id: u32,
}

impl Qwen4Tokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let tiktoken_path = model_dir.join("tiktoken.model");
        let raw = std::fs::read_to_string(&tiktoken_path)
            .with_context(|| format!("read {:?}", tiktoken_path))?;

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(250_000);
        let mut max_rank = 0usize;

        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((tok_b64, rank_str)) = line.split_once(' ') else {
                continue;
            };
            let bytes = b64.decode(tok_b64)?;
            let rank: u32 = rank_str.parse()?;
            max_rank = max_rank.max(rank as usize);
            encoder.insert(bytes, rank);
        }

        let num_base = encoder.len();
        let total_vocab = (num_base + 276).max(max_rank + 1);
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); total_vocab];
        for (bytes, &rank) in &encoder {
            if (rank as usize) < decoder.len() {
                decoder[rank as usize] = bytes.clone();
            }
        }

        let mut known_specials: HashMap<u32, String> = HashMap::new();
        let tok_cfg_path = model_dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            let cfg_text = std::fs::read_to_string(&tok_cfg_path)?;
            let cfg: serde_json::Value = serde_json::from_str(&cfg_text)?;
            if let Some(map) = cfg.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                for (id_str, entry) in map {
                    if let Ok(id) = id_str.parse::<u32>() {
                        if let Some(content) = entry.get("content").and_then(|v| v.as_str()) {
                            known_specials.insert(id, content.to_string());
                        }
                    }
                }
            }
        }

        let mut special_tokens = HashMap::new();
        let mut special_by_id = HashMap::new();
        for id in (num_base as u32)..(total_vocab as u32) {
            let name = known_specials
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            decoder[id as usize] = name.as_bytes().to_vec();
            special_tokens.insert(name.clone(), id);
            special_by_id.insert(id, name);
        }

        let im_start_id = *special_tokens.get("<|im_start|>").unwrap_or(&248045);
        let im_end_id = *special_tokens.get("<|im_end|>").unwrap_or(&248046);
        let endoftext_id = *special_tokens.get("<|endoftext|>").unwrap_or(&248044);

        let regex = Regex::new(QWEN4_PAT_STR).context("compile Qwen4 BPE regex")?;

        Ok(Self {
            encoder,
            decoder,
            special_tokens,
            special_by_id,
            regex,
            eos_ids: vec![im_end_id, endoftext_id],
            im_start_id,
            im_end_id,
        })
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_tokens.get(name).copied()
    }

    /// Encode ordinary text (never interpreting special tokens in user data).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for mat in self.regex.find_iter(text).flatten() {
            let piece = mat.as_str().as_bytes();
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank);
            } else {
                self.byte_pair_encode(piece, &mut out);
            }
        }
        out
    }

    /// Encode text while turning Qwen4 protocol boundary tags (`<tool_call>`,
    /// `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`)
    /// into their dedicated special token IDs.
    fn encode_with_protocol_tags(&self, text: &str) -> Vec<u32> {
        const TAGS: [&str; 6] = [
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<think>",
            "</think>",
        ];
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut next_hit: Option<(usize, &str, u32)> = None;
            for tag in TAGS {
                if let Some(id) = self.special_id(tag) {
                    if let Some(pos) = rest.find(tag) {
                        if next_hit.map_or(true, |(best, _, _)| pos < best) {
                            next_hit = Some((pos, tag, id));
                        }
                    }
                }
            }
            match next_hit {
                Some((pos, tag, id)) => {
                    if pos > 0 {
                        out.extend(self.encode_ordinary(&rest[..pos]));
                    }
                    out.push(id);
                    rest = &rest[pos + tag.len()..];
                }
                None => {
                    out.extend(self.encode_ordinary(rest));
                    break;
                }
            }
        }
        out
    }

    /// Render a conversation using Qwen4's `<|im_start|>role\ncontent<|im_end|>\n`
    /// protocol where only protocol delimiters use special token IDs.
    pub fn render_chat_tokens(&self, messages: &[ChatMessage]) -> Vec<u32> {
        let mut ids = Vec::new();
        let nl = self.encode_ordinary("\n");
        for m in messages {
            ids.push(self.im_start_id);
            let role = if m.role == "tool" { "user" } else { m.role.as_str() };
            ids.extend(self.encode_ordinary(role));
            ids.extend(&nl);
            if m.role == "tool" {
                let wrapped = format!("<tool_response>\n{}\n</tool_response>", m.content);
                ids.extend(self.encode_with_protocol_tags(&wrapped));
            } else if m.role == "system" || m.role == "assistant" {
                ids.extend(self.encode_with_protocol_tags(&m.content));
            } else {
                ids.extend(self.encode_ordinary(&m.content));
            }
            ids.push(self.im_end_id);
            ids.extend(&nl);
        }
        // Start assistant turn.
        ids.push(self.im_start_id);
        ids.extend(self.encode_ordinary("assistant\n"));
        ids
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.decoder
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_by_id.contains_key(&id)
    }

    /// Standard Tiktoken byte-pair merge algorithm.
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank);
            }
            return;
        }

        // parts holds (start_byte_index, rank_of_merging_with_next)
        let mut parts: Vec<(usize, u32)> = (0..piece.len() + 1).map(|i| (i, u32::MAX)).collect();
        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 >= parts.len() {
                return u32::MAX;
            }
            let slice = &piece[parts[i].0..parts[i + 2].0];
            self.encoder.get(slice).copied().unwrap_or(u32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, rank)) in parts.iter().enumerate() {
                if rank < min_rank {
                    min_rank = rank;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1] by removing parts[min_idx + 1].
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(rank);
            }
        }
    }
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
#[derive(Default)]
pub struct StreamingByteDecoder {
    pending: Vec<u8>,
}

impl StreamingByteDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        });
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..error_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence: wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
