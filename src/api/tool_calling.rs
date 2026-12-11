//! Tool calling extraction from raw model output (batch and streaming).
//!
//! Supports the formats used by modern open-weights models:
//!
//!   * **Hermes / Qwen JSON**: `<tool_call>{"name": "...", "arguments": ...}</tool_call>`
//!   * **Qwen3.5 / Qwen4 XML**: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
//!   * **Mistral**: `[TOOL_CALLS][{"name": "...", "arguments": ...}]`
//!   * **Bare JSON fallback**: a top-level JSON object `{"name": "...", "arguments": "..."}`
//!     or `{"function": {"name": "...", "arguments": "..."}}`
//!
//! Also provides [`StreamingToolParser`], a stateful incremental parser that
//! buffers only the minimum prefix needed to avoid leaking partial `<tool_call>`
//! markers across token boundaries during SSE streaming.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolDefinition {
    pub r#type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Result of scanning a completed generation for tool calls.
#[derive(Debug, Default)]
pub struct ParsedToolCalls {
    pub calls: Vec<ParsedCall>,
    /// The original text with all recognised tool-call blocks stripped.
    pub cleaned_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCall {
    pub name: String,
    /// Arguments serialised as JSON text (matches OpenAI's wire format).
    pub arguments_json: String,
}

/// Incremental output produced by [`StreamingToolParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamToolEvent {
    Reasoning(String),
    Text(String),
    ToolCall(ParsedCall),
}

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";
const MISTRAL_TAG: &str = "[TOOL_CALLS]";

/// Stateful streaming parser that separates normal text from `<tool_call>...</tool_call>`
/// blocks across arbitrary token boundaries.
#[derive(Debug, Default)]
pub struct StreamingToolParser {
    in_tool_call: bool,
    pending: String,
    tool_buf: String,
    text_parameters: TextParameters,
}

/// Parameters declared as plain text, by function and name. Their value is kept as written,
/// so the content of a `.json` file stays text instead of becoming an object.
#[derive(Debug, Default, Clone)]
pub struct TextParameters(HashSet<(String, String)>);

impl TextParameters {
    pub fn from_tools(tools: &[serde_json::Value]) -> Self {
        let mut declared = HashSet::new();
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let properties = function
                .get("parameters")
                .or_else(|| function.get("input_schema"))
                .and_then(|schema| schema.get("properties"))
                .and_then(|v| v.as_object());
            for (parameter, schema) in properties.into_iter().flatten() {
                if schema.get("type").and_then(|v| v.as_str()) == Some("string") {
                    declared.insert((name.to_string(), parameter.clone()));
                }
            }
        }
        Self(declared)
    }

    fn contains(&self, function: &str, parameter: &str) -> bool {
        self.0.contains(&(function.to_string(), parameter.to_string()))
    }
}

impl StreamingToolParser {
    pub fn new(text_parameters: TextParameters) -> Self {
        Self {
            text_parameters,
            ..Self::default()
        }
    }

    /// Feed a newly decoded token delta and return any complete events ready
    /// to emit downstream.
    pub fn push(&mut self, delta: &str) -> Vec<StreamToolEvent> {
        let mut events = Vec::new();
        if delta.is_empty() {
            return events;
        }
        self.pending.push_str(delta);

        loop {
            if !self.in_tool_call {
                if let Some(pos) = self.pending.find(OPEN_TAG) {
                    if pos > 0 {
                        events.push(StreamToolEvent::Text(self.pending[..pos].to_string()));
                    }
                    self.pending.drain(..pos + OPEN_TAG.len());
                    self.in_tool_call = true;
                    self.tool_buf.clear();
                    continue;
                }

                // Keep only the longest suffix that could still become `<tool_call>`.
                let keep = longest_tag_prefix_suffix(&self.pending, OPEN_TAG);
                let emit_len = self.pending.len() - keep;
                if emit_len > 0 {
                    events.push(StreamToolEvent::Text(self.pending[..emit_len].to_string()));
                    self.pending.drain(..emit_len);
                }
                break;
            } else {
                self.tool_buf.push_str(&self.pending);
                self.pending.clear();

                if let Some(end_pos) = self.tool_buf.find(CLOSE_TAG) {
                    let payload = self.tool_buf[..end_pos].trim().to_string();
                    let remainder = self.tool_buf[end_pos + CLOSE_TAG.len()..].to_string();
                    self.tool_buf.clear();
                    self.in_tool_call = false;

                    if let Some(call) = parse_tool_payload(&payload, &self.text_parameters) {
                        events.push(StreamToolEvent::ToolCall(call));
                    } else if !payload.is_empty() {
                        // Malformed block: do not silently swallow output.
                        events.push(StreamToolEvent::Text(format!(
                            "{OPEN_TAG}{payload}{CLOSE_TAG}"
                        )));
                    }

                    if !remainder.is_empty() {
                        self.pending.push_str(&remainder);
                        continue;
                    }
                }
                break;
            }
        }

        events
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamToolEvent> {
        let mut events = Vec::new();
        if self.in_tool_call {
            self.tool_buf.push_str(&self.pending);
            self.pending.clear();
            let trimmed = self.tool_buf.trim();
            if let Some(call) = parse_tool_payload(trimmed, &self.text_parameters) {
                events.push(StreamToolEvent::ToolCall(call));
            } else if !self.tool_buf.is_empty() {
                events.push(StreamToolEvent::Text(format!("{OPEN_TAG}{}", self.tool_buf)));
            }
            self.tool_buf.clear();
            self.in_tool_call = false;
        } else if !self.pending.is_empty() {
            // Check Mistral `[TOOL_CALLS]` or bare JSON if the whole trailing buffer
            // wasn't already emitted.
            let remaining = std::mem::take(&mut self.pending);
            let parsed = parse_tool_calls(&remaining, &self.text_parameters);
            if !parsed.calls.is_empty() {
                if !parsed.cleaned_text.is_empty() {
                    events.push(StreamToolEvent::Text(parsed.cleaned_text));
                }
                for call in parsed.calls {
                    events.push(StreamToolEvent::ToolCall(call));
                }
            } else {
                events.push(StreamToolEvent::Text(remaining));
            }
        }
        events
    }
}

const REASONING_END: &str = "</think>";

/// How to read the raw text of an answer.
#[derive(Debug, Default, Clone)]
pub struct AnswerFormat {
    /// The prompt already opened the reasoning block, so the answer starts inside it.
    pub starts_in_reasoning: bool,
    /// Set when the request declares tools.
    pub tools: Option<TextParameters>,
}

/// Splits an answer into reasoning, text and tool calls as it is generated. A tool call
/// quoted in the reasoning is not a call.
#[derive(Debug)]
pub struct AnswerParser {
    in_reasoning: bool,
    pending: String,
    tools: Option<StreamingToolParser>,
}

impl AnswerParser {
    pub fn new(format: AnswerFormat) -> Self {
        Self {
            in_reasoning: format.starts_in_reasoning,
            pending: String::new(),
            tools: format.tools.map(StreamingToolParser::new),
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<StreamToolEvent> {
        if !self.in_reasoning {
            return self.push_answer(delta);
        }
        self.pending.push_str(delta);
        let mut events = Vec::new();
        if let Some(end) = self.pending.find(REASONING_END) {
            let reasoning = std::mem::take(&mut self.pending);
            self.in_reasoning = false;
            events.push(StreamToolEvent::Reasoning(reasoning[..end].to_string()));
            events.extend(self.push_answer(&reasoning[end + REASONING_END.len()..]));
        } else {
            let keep = longest_tag_prefix_suffix(&self.pending, REASONING_END);
            let ready = self.pending.len() - keep;
            events.push(StreamToolEvent::Reasoning(self.pending.drain(..ready).collect()));
        }
        events.retain(|event| !matches!(event, StreamToolEvent::Reasoning(text) if text.is_empty()));
        events
    }

    pub fn finish(&mut self) -> Vec<StreamToolEvent> {
        if self.in_reasoning && !self.pending.is_empty() {
            return vec![StreamToolEvent::Reasoning(std::mem::take(&mut self.pending))];
        }
        self.tools.as_mut().map(StreamingToolParser::finish).unwrap_or_default()
    }

    fn push_answer(&mut self, delta: &str) -> Vec<StreamToolEvent> {
        match &mut self.tools {
            Some(tools) => tools.push(delta),
            None if delta.is_empty() => Vec::new(),
            None => vec![StreamToolEvent::Text(delta.to_string())],
        }
    }
}

/// Splits a complete answer into its trimmed reasoning and the rest.
pub fn split_answer<'a>(text: &'a str, format: &AnswerFormat) -> (&'a str, &'a str) {
    if !format.starts_in_reasoning {
        return ("", text);
    }
    match text.split_once(REASONING_END) {
        Some((reasoning, answer)) => (reasoning.trim(), answer),
        None => (text.trim(), ""),
    }
}

/// Length of the longest suffix of `haystack` that is a strict prefix of `tag`.
fn longest_tag_prefix_suffix(haystack: &str, tag: &str) -> usize {
    let max_len = haystack.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if haystack.is_char_boundary(haystack.len() - len)
            && tag.is_char_boundary(len)
            && haystack.ends_with(&tag[..len])
        {
            return len;
        }
    }
    0
}

/// Try to extract tool calls from a model's raw output. Always returns; an
/// empty `calls` list means "no tool call detected".
pub fn parse_tool_calls(text: &str, text_parameters: &TextParameters) -> ParsedToolCalls {
    let mut out = ParsedToolCalls::default();
    let mut cleaned = String::with_capacity(text.len());

    // 1) Hermes / Qwen JSON or Qwen3.5/Qwen4 XML: <tool_call>...</tool_call>
    let mut cursor = 0usize;
    while let Some(start) = text[cursor..].find(OPEN_TAG) {
        let abs_start = cursor + start;
        cleaned.push_str(&text[cursor..abs_start]);
        let inner_start = abs_start + OPEN_TAG.len();
        let abs_end = match text[inner_start..].find(CLOSE_TAG) {
            Some(rel) => inner_start + rel,
            None => {
                cleaned.push_str(&text[abs_start..]);
                cursor = text.len();
                break;
            }
        };
        let payload = text[inner_start..abs_end].trim();
        if let Some(call) = parse_tool_payload(payload, text_parameters) {
            out.calls.push(call);
        }
        cursor = abs_end + CLOSE_TAG.len();
    }
    cleaned.push_str(&text[cursor..]);

    // 2) Mistral `[TOOL_CALLS][...]` format.
    if out.calls.is_empty() {
        if let Some(pos) = cleaned.find(MISTRAL_TAG) {
            let before = cleaned[..pos].trim().to_string();
            let after = cleaned[pos + MISTRAL_TAG.len()..].trim();
            if let Some(calls) = parse_mistral_array(after) {
                if !calls.is_empty() {
                    out.calls = calls;
                    cleaned = before;
                }
            }
        }
    }

    // 3) Bare-JSON fallback: only attempt if no structured blocks were found.
    if out.calls.is_empty() {
        if let Some(call) = parse_bare_json_call(cleaned.trim()) {
            out.calls.push(call);
            cleaned.clear();
        }
    }

    out.cleaned_text = cleaned.trim().to_string();
    out
}

/// Parse the inner payload of a `<tool_call>...</tool_call>` block.
/// Supports both JSON (`{"name": ..., "arguments": ...}`) and Qwen3.5/Qwen4 XML
/// (`<function=name><parameter=key>value</parameter></function>`).
fn parse_tool_payload(payload: &str, text_parameters: &TextParameters) -> Option<ParsedCall> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(call) = parse_single_call(trimmed) {
        return Some(call);
    }
    parse_qwen_xml_call(trimmed, text_parameters)
}

/// Parse Qwen3.5/Qwen4 XML tool call payload:
/// `<function=read_file><parameter=path>src/main.rs</parameter></function>`
fn parse_qwen_xml_call(payload: &str, text_parameters: &TextParameters) -> Option<ParsedCall> {
    let fn_start = payload.find("<function=")?;
    let name_start = fn_start + "<function=".len();
    let name_end = payload[name_start..].find('>')? + name_start;
    let name = payload[name_start..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }

    let body_start = name_end + 1;
    let body_end = payload[body_start..]
        .find("</function>")
        .map(|rel| body_start + rel)
        .unwrap_or(payload.len());
    let body = &payload[body_start..body_end];

    let mut params = serde_json::Map::new();
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find("<parameter=") {
        let key_start = cursor + rel + "<parameter=".len();
        let Some(key_rel_end) = body[key_start..].find('>') else {
            break;
        };
        let key_end = key_start + key_rel_end;
        let key = body[key_start..key_end].trim().to_string();
        let val_start = key_end + 1;
        let Some(val_rel_end) = body[val_start..].find("</parameter>") else {
            break;
        };
        let val_end = val_start + val_rel_end;
        let raw_val = strip_layout_newlines(&body[val_start..val_end]);
        let as_text = || serde_json::Value::String(raw_val.to_string());
        let parsed_val = if text_parameters.contains(&name, &key) {
            as_text()
        } else {
            serde_json::from_str::<serde_json::Value>(raw_val).unwrap_or_else(|_| as_text())
        };
        if !key.is_empty() {
            params.insert(key, parsed_val);
        }
        cursor = val_end + "</parameter>".len();
    }

    Some(ParsedCall {
        name,
        arguments_json: serde_json::Value::Object(params).to_string(),
    })
}

/// Removes the single line break the format puts on each side of a value. The rest, such as
/// the indentation of a piece of code, belongs to the value.
fn strip_layout_newlines(value: &str) -> &str {
    let value = value
        .strip_prefix("\r\n")
        .or_else(|| value.strip_prefix('\n'))
        .unwrap_or(value);
    value
        .strip_suffix("\r\n")
        .or_else(|| value.strip_suffix('\n'))
        .unwrap_or(value)
}

fn parse_mistral_array(after_tag: &str) -> Option<Vec<ParsedCall>> {
    let v: serde_json::Value = serde_json::from_str(after_tag).ok()?;
    let arr = v.as_array()?;
    let mut calls = Vec::new();
    for item in arr {
        if let Some(call) = parse_call_value(item) {
            calls.push(call);
        }
    }
    Some(calls)
}

/// Parse a single JSON payload like
///   `{"name": "X", "arguments": {...}}`
/// or `{"function": {"name": "X", "arguments": {...}}}`
fn parse_single_call(payload: &str) -> Option<ParsedCall> {
    let v: serde_json::Value = serde_json::from_str(payload).ok()?;
    parse_call_value(&v)
}

fn parse_call_value(v: &serde_json::Value) -> Option<ParsedCall> {
    let inner = v.get("function").unwrap_or(v);
    let name = inner.get("name").and_then(|x| x.as_str())?.to_string();
    let args = inner
        .get("arguments")
        .or_else(|| inner.get("parameters"))
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let arguments_json = match args {
        serde_json::Value::String(s) => s,
        other => other.to_string(),
    };
    Some(ParsedCall {
        name,
        arguments_json,
    })
}

/// Bare-JSON fallback: trim whitespace then try to parse the entire output as
/// a single JSON object that looks like a tool call.
fn parse_bare_json_call(text: &str) -> Option<ParsedCall> {
    if !(text.starts_with('{') && text.ends_with('}')) {
        return None;
    }
    parse_single_call(text)
}

/// Validate a tool call's name against the declared tools.
pub fn validate_tool_call(call: &ToolCall, tools: &[ToolDefinition]) -> bool {
    tools.iter().any(|t| t.function.name == call.function.name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hermes_format() {
        let text = "Sure, let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "get_weather");
        assert!(out.calls[0].arguments_json.contains("Paris"));
        assert_eq!(out.cleaned_text, "Sure, let me check.");
    }

    #[test]
    fn parses_qwen_xml_format() {
        let text = "Reading file.\n<tool_call>\n<function=read_file>\n<parameter=path>src/main.rs</parameter>\n<parameter=limit>50</parameter>\n</function>\n</tool_call>";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "read_file");
        let args: serde_json::Value = serde_json::from_str(&out.calls[0].arguments_json).unwrap();
        assert_eq!(args["path"], "src/main.rs");
        assert_eq!(args["limit"], 50);
        assert_eq!(out.cleaned_text, "Reading file.");
    }

    #[test]
    fn text_parameters_keep_indentation_and_json_content() {
        let tools = [serde_json::json!({"type": "function", "function": {
            "name": "create_file",
            "parameters": {"type": "object", "properties": {
                "content": {"type": "string"}, "mode": {"type": "integer"}
            }}
        }})];
        let text = "<tool_call>\n<function=create_file>\n<parameter=content>\n    {\"a\": 1}\n\n</parameter>\n<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>";
        let out = parse_tool_calls(text, &TextParameters::from_tools(&tools));
        let args: serde_json::Value = serde_json::from_str(&out.calls[0].arguments_json).unwrap();
        assert_eq!(args["content"], "    {\"a\": 1}\n");
        assert_eq!(args["mode"], 420);
    }

    #[test]
    fn a_call_quoted_in_the_reasoning_is_not_a_call() {
        let format = AnswerFormat {
            starts_in_reasoning: true,
            tools: Some(TextParameters::default()),
        };
        let call = "<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call>";
        let mut parser = AnswerParser::new(format.clone());
        let mut events = Vec::new();
        for chunk in ["Voir <tool_call>x</tool_call>", ".</th", "ink>Oui ", call] {
            events.extend(parser.push(chunk));
        }
        events.extend(parser.finish());
        assert_eq!(
            events,
            vec![
                StreamToolEvent::Reasoning("Voir <tool_call>x</tool_call>".into()),
                StreamToolEvent::Reasoning(".".into()),
                StreamToolEvent::Text("Oui ".into()),
                StreamToolEvent::ToolCall(ParsedCall { name: "ls".into(), arguments_json: "{}".into() }),
            ]
        );
        assert_eq!(split_answer("Il salue.\n</think>Oui", &format), ("Il salue.", "Oui"));
    }

    #[test]
    fn parses_mistral_format() {
        let text = "Checking...[TOOL_CALLS][{\"name\":\"search\",\"arguments\":{\"q\":\"velox\"}}]";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "search");
        assert_eq!(out.cleaned_text, "Checking...");
    }

    #[test]
    fn parses_bare_json_fallback() {
        let text = "{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "add");
        assert!(out.cleaned_text.is_empty());
    }

    #[test]
    fn no_call_returns_original_text() {
        let text = "Just a plain answer.";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert!(out.calls.is_empty());
        assert_eq!(out.cleaned_text, text);
    }

    #[test]
    fn handles_multiple_calls() {
        let text = "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\nthen<tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>";
        let out = parse_tool_calls(text, &TextParameters::default());
        assert_eq!(out.calls.len(), 2);
        assert_eq!(out.calls[0].name, "a");
        assert_eq!(out.calls[1].name, "b");
        assert_eq!(out.cleaned_text, "then");
    }

    #[test]
    fn streaming_parser_handles_split_tags_and_multiple_calls() {
        let chunks = [
            "Checking ",
            "<to",
            "ol_ca",
            "ll>{\"name\":\"read_file\",",
            "\"arguments\":{\"path\":\"a.rs\"}}</to",
            "ol_call> ok <tag>x</tag> <tool_",
            "call><function=ls><parameter=dir>.</parameter></function></tool_call>",
        ];

        let mut parser = StreamingToolParser::new(TextParameters::default());
        let mut text = String::new();
        let mut calls = Vec::new();

        for chunk in chunks {
            for ev in parser.push(chunk) {
                match ev {
                    StreamToolEvent::Text(t) => text.push_str(&t),
                    StreamToolEvent::ToolCall(c) => calls.push(c),
                    StreamToolEvent::Reasoning(_) => unreachable!(),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamToolEvent::Text(t) => text.push_str(&t),
                StreamToolEvent::ToolCall(c) => calls.push(c),
                StreamToolEvent::Reasoning(_) => unreachable!(),
            }
        }

        assert_eq!(text, "Checking  ok <tag>x</tag> ");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[1].name, "ls");
    }
}
