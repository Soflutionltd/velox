//! Pure Rust Tiktoken BPE tokenizer and Qwen4 chat encoder.
//!
//! Loads `tiktoken.model` (248,044 base BPE ranks) + `tokenizer_config.json`
//! (276 special/reserved tokens = 248,320 total vocab) directly with zero Python.

use anyhow::{Context, Result};
use base64::Engine;
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

use crate::api::prompt_tools::TOOLS_HEADER;
use crate::backend::traits::ChatMessage;

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Limits of a past call written by `prompt_tools::render_turns`.
const CALL_START: &str = "<tool_call>\n<function=";
const CALL_END: &str = "</function>\n</tool_call>";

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

/// Split a past assistant message into its trimmed `(reasoning, answer)`. The opening tag is
/// optional: it belongs to the prompt, so a streamed answer comes back without it.
fn split_reasoning(content: &str) -> (&str, &str) {
    let first_call = content.find(CALL_START).unwrap_or(content.len());
    match content[..first_call].find("</think>") {
        Some(end) => {
            let (reasoning, answer) = (&content[..end], &content[end + "</think>".len()..]);
            let reasoning = reasoning.trim();
            let reasoning = reasoning.strip_prefix("<think>").unwrap_or(reasoning);
            (reasoning.trim(), answer.trim())
        }
        None => ("", content.trim()),
    }
}

/// Bytes of a byte-level BPE token: GPT-2 writes each byte as one printable character.
pub(super) fn byte_level_bytes(token: &str) -> Option<Vec<u8>> {
    static TABLE: std::sync::OnceLock<HashMap<char, u8>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let mut shifted = 256u32;
        (0..=u8::MAX)
            .map(|byte| {
                if printable(byte) {
                    (char::from(byte), byte)
                } else {
                    shifted += 1;
                    // 256 + at most 68 stays far below the surrogate range.
                    (char::from_u32(shifted - 1).expect("below the surrogate range"), byte)
                }
            })
            .collect()
    });
    token.chars().map(|character| table.get(&character).copied()).collect()
}

impl Qwen4Tokenizer {
    /// Tokenizer of a checkpoint folder or of a GGUF file.
    pub fn from_path(path: &Path) -> Result<Self> {
        if !super::gguf::is_gguf(path) {
            return Self::from_dir(path);
        }
        let tokens = super::gguf::vocabulary(&super::gguf::open(path)?)?;
        let total = tokens.len();
        let mut encoder = HashMap::with_capacity(total);
        let mut specials = HashMap::new();
        for (id, (bytes, ordinary)) in (0u32..).zip(tokens) {
            if ordinary {
                encoder.insert(bytes, id);
            } else {
                specials.insert(id, String::from_utf8_lossy(&bytes).into_owned());
            }
        }
        anyhow::ensure!(
            specials.keys().all(|&id| id as usize >= encoder.len()),
            "the GGUF vocabulary does not end with its control tokens"
        );
        Self::from_vocabulary(encoder, specials, total)
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let tiktoken_path = model_dir.join("tiktoken.model");
        // MLX conversions often ship the Hugging Face file alone.
        if !tiktoken_path.is_file() && model_dir.join("tokenizer.json").is_file() {
            return Self::from_tokenizer_json(model_dir);
        }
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

        Self::from_vocabulary(encoder, known_specials, total_vocab)
    }

    /// Reads the byte-level BPE of `tokenizer.json`. Its ids are the ranks of `tiktoken.model`:
    /// Qwen numbers each merged token after the pair it comes from.
    fn from_tokenizer_json(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {path:?}"))?;
        let file: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("parse {path:?}"))?;
        let model = &file["model"];
        anyhow::ensure!(
            model["type"] == "BPE",
            "{path:?} holds a `{}` tokenizer, not the BPE of Qwen4",
            model["type"]
        );
        let vocab = model["vocab"]
            .as_object()
            .with_context(|| format!("{path:?} has no vocabulary"))?;
        let mut encoder = HashMap::with_capacity(vocab.len());
        for (token, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .with_context(|| format!("token `{token}` has no id"))?;
            let bytes = byte_level_bytes(token)
                .with_context(|| format!("unexpected character in token `{token}`"))?;
            encoder.insert(bytes, id);
        }
        anyhow::ensure!(
            encoder.values().all(|&id| (id as usize) < encoder.len()),
            "the vocabulary of {path:?} has gaps"
        );
        let mut specials = HashMap::new();
        for added in file["added_tokens"].as_array().into_iter().flatten() {
            let id = added["id"].as_u64().and_then(|id| u32::try_from(id).ok());
            let content = added["content"].as_str();
            if let (Some(id), Some(content)) = (id, content) {
                specials.insert(id, content.to_owned());
            }
        }
        let last = specials.keys().max().map_or(0, |&id| id as usize + 1);
        let total = (encoder.len() + 276).max(last);
        Self::from_vocabulary(encoder, specials, total)
    }

    /// `encoder` holds the ordinary tokens, whose ids come first; every later id is a control
    /// token, named in `known_specials` or reserved.
    fn from_vocabulary(
        encoder: HashMap<Vec<u8>, u32>,
        known_specials: HashMap<u32, String>,
        total_vocab: usize,
    ) -> Result<Self> {
        let num_base = encoder.len();
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); total_vocab];
        for (bytes, &rank) in &encoder {
            if (rank as usize) < decoder.len() {
                decoder[rank as usize] = bytes.clone();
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

    /// The tool list as `_render_tools_block` writes it: plain text, then the example, whose
    /// `<tool_call>` tags are control tokens.
    fn encode_tools(&self, block: &str) -> Vec<u32> {
        match block.rsplit_once(TOOL_CALL_OPEN) {
            Some((list, example)) => {
                let example = example.strip_suffix(TOOL_CALL_CLOSE).unwrap_or(example);
                let mut ids = Vec::new();
                let mut rest = list;
                // Each schema is its own segment: the line break after it is never merged
                // with its closing braces.
                if let Some(schemas) = list.find("<tools>\n").map(|at| at + "<tools>\n".len()) {
                    ids.extend(self.encode_ordinary(&list[..schemas]));
                    rest = &list[schemas..];
                    while let Some((schema, after)) = rest.split_once('\n').filter(|_| rest.starts_with('{')) {
                        ids.extend(self.encode_ordinary(schema));
                        ids.extend(self.encode_ordinary("\n"));
                        rest = after;
                    }
                }
                ids.extend(self.encode_ordinary(rest));
                ids.extend(self.encode_call(example));
                ids
            }
            None => self.encode_ordinary(block),
        }
    }

    fn encode_call(&self, body: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = self.special_id(TOOL_CALL_OPEN).into_iter().collect();
        let body = match body.strip_prefix('\n') {
            Some(body) => {
                ids.extend(self.encode_ordinary("\n"));
                body
            }
            None => body,
        };
        ids.extend(self.encode_ordinary(body));
        ids.extend(self.special_id(TOOL_CALL_CLOSE));
        ids
    }

    /// Past answer followed by its tool calls. Only the tags around a call are control
    /// tokens: the same tags quoted in the answer or in an argument stay ordinary text.
    fn encode_answer(&self, answer: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = answer;
        while let Some(start) = rest.find(CALL_START) {
            let body_start = start + TOOL_CALL_OPEN.len();
            let Some(length) = rest[body_start..].find(CALL_END) else {
                break;
            };
            let body_end = body_start + length + CALL_END.len() - TOOL_CALL_CLOSE.len();
            ids.extend(self.encode_ordinary(&rest[..start]));
            ids.extend(self.encode_call(&rest[body_start..body_end]));
            rest = &rest[body_end + TOOL_CALL_CLOSE.len()..];
        }
        ids.extend(self.encode_ordinary(rest));
        ids
    }

    /// Render a conversation the way `encoding_qwen4.py` does by default:
    /// a leading system turn `Reasoning effort is set to high.`, then the
    /// messages, then `<|im_start|>assistant\n<think>` with no extra newline.
    pub fn render_chat_tokens(&self, messages: &[ChatMessage]) -> Vec<u32> {
        self.render_messages(messages, true)
    }

    /// Same rendering without the assistant generation prefix. Used so a
    /// prefix of the conversation is an exact token prefix of the full prompt.
    pub fn render_context_tokens(&self, messages: &[ChatMessage]) -> Vec<u32> {
        self.render_messages(messages, false)
    }

    fn render_messages(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        let nl = self.encode_ordinary("\n");
        // encoding_qwen4.py: (enable_thinking=None, reasoning_effort=None) maps to "high"
        // and that instruction is inserted as the first system turn.
        ids.push(self.im_start_id);
        ids.extend(self.encode_ordinary("system"));
        ids.extend(&nl);
        ids.extend(self.encode_ordinary("Reasoning effort is set to high."));
        // The tool list goes into that same turn, ahead of the caller's own system message.
        let first = messages.first().filter(|m| m.role == "system");
        let tools_start = first.and_then(|m| m.content.find(TOOLS_HEADER));
        if let (Some(first), Some(start)) = (first, tools_start) {
            ids.extend(self.encode_ordinary("\n\n"));
            ids.extend(self.encode_tools(&first.content[start..]));
        }
        ids.push(self.im_end_id);
        ids.extend(&nl);
        for (index, m) in messages.iter().enumerate() {
            let content = match tools_start.filter(|_| index == 0) {
                Some(start) => m.content[..start].strip_suffix("\n\n").unwrap_or(&m.content[..start]),
                None => m.content.as_str(),
            };
            if index == 0 && tools_start.is_some() && content.is_empty() {
                continue;
            }
            ids.push(self.im_start_id);
            let role = if m.role == "developer" { "system" } else { m.role.as_str() };
            ids.extend(self.encode_ordinary(role));
            ids.extend(&nl);
            match role {
                "tool" => {
                    ids.extend(self.encode_ordinary(content));
                    ids.extend(&nl);
                }
                "assistant" => {
                    // encoding_qwen4.py: every past assistant turn has exactly one think
                    // block, empty when its reasoning is gone.
                    let (reasoning, answer) = split_reasoning(content);
                    ids.extend(self.special_id("<think>"));
                    ids.extend(self.encode_ordinary(reasoning));
                    ids.extend(self.special_id("</think>"));
                    ids.extend(self.encode_answer(answer));
                }
                _ => ids.extend(self.encode_ordinary(content)),
            }
            ids.push(self.im_end_id);
            ids.extend(&nl);
        }
        if add_generation_prompt {
            ids.push(self.im_start_id);
            ids.extend(self.encode_ordinary("assistant\n"));
            if let Some(think) = self.special_id("<think>") {
                ids.push(think);
            }
        }
        ids
    }

    /// Index of the last `<|im_start|>`, where the assistant turn to generate begins.
    pub fn generation_prompt_start(&self, ids: &[u32]) -> Option<usize> {
        ids.iter().rposition(|&id| id == self.im_start_id)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_tokens_give_back_their_bytes() {
        assert_eq!(byte_level_bytes("ĠBonjour"), Some(b" Bonjour".to_vec()));
        assert_eq!(byte_level_bytes("Ċ"), Some(b"\n".to_vec()));
        assert_eq!(byte_level_bytes("Ã©"), Some("é".as_bytes().to_vec()));
        assert_eq!(byte_level_bytes("€"), None);
    }

    #[test]
    fn a_tokenizer_json_alone_is_enough() {
        let dir = std::env::temp_dir().join(format!("velox-tokenizer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = serde_json::json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3}, "merges": ["a b"]},
            "added_tokens": [{"id": 4, "content": "<|endoftext|>"}, {"id": 5, "content": "<|im_start|>"}]
        });
        std::fs::write(dir.join("tokenizer.json"), file.to_string()).unwrap();
        let tokenizer = Qwen4Tokenizer::from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(tokenizer.encode_ordinary("ab ab"), [2, 3, 2]);
        assert_eq!(tokenizer.special_id("<|im_start|>"), Some(5));
        assert_eq!(tokenizer.token_bytes(3), b" ");
    }

    /// A folder holding both files: `VELOX_TEST_QWEN4_TOKENIZERS=<dir>`.
    #[test]
    #[ignore = "needs a Qwen4 checkpoint with both tokenizer files"]
    fn tokenizer_json_matches_tiktoken() {
        let dir = std::path::PathBuf::from(std::env::var("VELOX_TEST_QWEN4_TOKENIZERS").unwrap());
        let tiktoken = Qwen4Tokenizer::from_dir(&dir).unwrap();
        let json = Qwen4Tokenizer::from_tokenizer_json(&dir).unwrap();
        assert_eq!(tiktoken.encoder, json.encoder);
        assert_eq!(tiktoken.decoder, json.decoder);
        assert_eq!(tiktoken.special_tokens, json.special_tokens);
    }

    #[test]
    fn past_answers_are_split_from_their_reasoning() {
        assert_eq!(split_reasoning(" Bonjour \n"), ("", "Bonjour"));
        assert_eq!(split_reasoning("<think></think>Oui"), ("", "Oui"));
        assert_eq!(split_reasoning("Il salue.\n</think>\n\nOui"), ("Il salue.", "Oui"));
        assert_eq!(split_reasoning("<think>Il salue.</think>Oui"), ("Il salue.", "Oui"));
    }
}
