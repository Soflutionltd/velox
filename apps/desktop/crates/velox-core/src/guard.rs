use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A tool call parsed either from OpenAI structured `tool_calls` or `<tool_call>` fallback text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
}

/// Returns byte ranges `(start, end)` of Markdown fenced code blocks
/// delimited by 3+ backticks (```` ``` ````) or 3+ tildes (`~~~`) at the start of a line.
fn fenced_code_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut active: Option<(usize, char, usize)> = None;
    let mut offset = 0usize;

    for line in text.split_inclusive('\n') {
        let trimmed_start = line.trim_start_matches([' ', '\t']);
        let fence_char = trimmed_start.chars().next();
        if let Some(ch @ ('`' | '~')) = fence_char {
            let run = trimmed_start.chars().take_while(|&c| c == ch).count();
            if run >= 3 {
                if let Some((start, open_ch, open_run)) = active {
                    let rest = &trimmed_start[run..];
                    if ch == open_ch && run >= open_run && rest.trim().is_empty() {
                        ranges.push((start, offset + line.len()));
                        active = None;
                    }
                } else {
                    active = Some((offset, ch, run));
                }
            }
        }
        offset += line.len();
    }

    if let Some((start, _, _)) = active {
        ranges.push((start, text.len()));
    }
    ranges
}

fn in_byte_ranges(pos: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(start, end)| pos >= start && pos < end)
}

fn find_outside_fences(
    text: &str,
    from: usize,
    tags: &[&str],
    fences: &[(usize, usize)],
) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for &tag in tags {
        let mut cursor = from;
        while let Some(rel) = text[cursor..].find(tag) {
            let pos = cursor + rel;
            if !in_byte_ranges(pos, fences) {
                let tag_static: &'static str = match tag {
                    "<think>" => "<think>",
                    "</think>" => "</think>",
                    "<thought>" => "<thought>",
                    "</thought>" => "</thought>",
                    _ => unreachable!(),
                };
                if best.is_none_or(|(b_pos, _)| pos < b_pos) {
                    best = Some((pos, tag_static));
                }
                break;
            }
            cursor = pos + tag.len();
        }
    }
    best
}

/// Extracts `<think>...</think>` and `<thought>...</thought>` blocks (plus stray
/// closing-tag leakage from prefilled chat templates) from model text so UI can
/// show reasoning separately. Preserves literal tags inside fenced code blocks
/// (```` ``` ```` or `~~~`).
pub fn split_thinking(raw: &str) -> (String, String) {
    let fences = fenced_code_ranges(raw);
    let mut thinking = String::new();
    let mut visible = String::new();
    let mut in_think = false;
    let mut pos = 0usize;

    while pos < raw.len() {
        if !in_think {
            let next_open = find_outside_fences(raw, pos, &["<think>", "<thought>"], &fences);
            let next_close = find_outside_fences(raw, pos, &["</think>", "</thought>"], &fences);

            // Some chat templates prefill `<think>` in the prompt so the model emits only `</think>`.
            if let Some((c_pos, c_tag)) = next_close {
                let before_open = next_open.is_none_or(|(o_pos, _)| c_pos < o_pos);
                if before_open {
                    visible.push_str(&raw[pos..c_pos]);
                    let leaked = std::mem::take(&mut visible);
                    let leaked_trimmed = leaked.trim();
                    if !leaked_trimmed.is_empty() {
                        if !thinking.is_empty() {
                            thinking.push('\n');
                        }
                        thinking.push_str(leaked_trimmed);
                    }
                    pos = c_pos + c_tag.len();
                    continue;
                }
            }

            if let Some((o_pos, o_tag)) = next_open {
                visible.push_str(&raw[pos..o_pos]);
                pos = o_pos + o_tag.len();
                in_think = true;
            } else {
                visible.push_str(&raw[pos..]);
                break;
            }
        } else if let Some((c_pos, c_tag)) =
            find_outside_fences(raw, pos, &["</think>", "</thought>"], &fences)
        {
            let piece = raw[pos..c_pos].trim();
            if !piece.is_empty() {
                if !thinking.is_empty() {
                    thinking.push('\n');
                }
                thinking.push_str(piece);
            }
            pos = c_pos + c_tag.len();
            in_think = false;
        } else {
            let piece = raw[pos..].trim();
            if !piece.is_empty() {
                if !thinking.is_empty() {
                    thinking.push('\n');
                }
                thinking.push_str(piece);
            }
            break;
        }
    }

    (thinking.trim().to_string(), visible.trim().to_string())
}

fn is_valid_xml_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn unwrap_single_edge_newline(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn peek_xml_function_name(raw: &str) -> Option<String> {
    let start = raw.find("<function=")?;
    let rest = &raw[start + "<function=".len()..];
    let end = rest.find('>')?;
    let name = rest[..end].trim();
    if is_valid_xml_ident(name) {
        Some(name.to_string())
    } else {
        None
    }
}

fn parse_xml_function_tool_call(
    inner: &str,
) -> Result<Option<(String, serde_json::Value)>, String> {
    let trimmed = inner.trim();
    let Some(after_fn) = trimmed.strip_prefix("<function=") else {
        return Ok(None);
    };
    let Some(name_end) = after_fn.find('>') else {
        return Err("unclosed_tag: missing '>' in <function=...>".to_string());
    };
    let name = after_fn[..name_end].trim();
    if !is_valid_xml_ident(name) {
        return Err(format!("malformed_call: invalid function name `{name}`"));
    }
    let after_open = &after_fn[name_end + 1..];
    let Some(fn_end) = after_open.find("</function>") else {
        return Err("unclosed_tag: missing </function>".to_string());
    };
    let trailing = after_open[fn_end + "</function>".len()..].trim();
    if !trailing.is_empty() {
        return Err("malformed_call: unexpected trailing content after </function>".to_string());
    }

    let mut body = after_open[..fn_end].trim();
    let mut args = serde_json::Map::new();
    while !body.is_empty() {
        let Some(after_param) = body.strip_prefix("<parameter=") else {
            return Err("malformed_call: expected <parameter=...> inside <function>".to_string());
        };
        let Some(key_end) = after_param.find('>') else {
            return Err("unclosed_tag: missing '>' in <parameter=...>".to_string());
        };
        let key = after_param[..key_end].trim();
        if !is_valid_xml_ident(key) {
            return Err(format!("malformed_call: invalid parameter name `{key}`"));
        }
        let val_rest = &after_param[key_end + 1..];
        let Some(val_end) = val_rest.find("</parameter>") else {
            return Err(format!("unclosed_tag: missing </parameter> for `{key}`"));
        };
        let val = unwrap_single_edge_newline(&val_rest[..val_end]);
        args.insert(key.to_string(), serde_json::Value::String(val.to_string()));
        body = val_rest[val_end + "</parameter>".len()..].trim();
    }

    Ok(Some((name.to_string(), serde_json::Value::Object(args))))
}

/// Parses inline `<tool_call>` blocks emitted by local models.
///
/// Supports both the canonical Keel XML format (`<tool_call><function=NAME>…</function></tool_call>`)
/// and the legacy JSON fallback (`<tool_call>{"name":…}</tool_call>`).
/// Skips `<tool_call>` blocks inside Markdown fenced code blocks (```` ``` ```` or `~~~`)
/// and reports `parse_error` on unclosed or malformed tags.
pub fn parse_tool_calls_from_text(text: &str) -> (Vec<ParsedToolCall>, String) {
    let fences = fenced_code_ranges(text);
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut cursor = 0usize;
    let mut idx = 0usize;

    while let Some(rel_start) = text[cursor..].find("<tool_call>") {
        let start = cursor + rel_start;
        if in_byte_ranges(start, &fences) {
            cleaned.push_str(&text[cursor..start + "<tool_call>".len()]);
            cursor = start + "<tool_call>".len();
            continue;
        }

        cleaned.push_str(&text[cursor..start]);
        let after_start = &text[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            let name = peek_xml_function_name(after_start).unwrap_or_default();
            calls.push(ParsedToolCall {
                id: format!("fallback-call-{idx}"),
                name,
                arguments: serde_json::Value::Object(Default::default()),
                parse_error: Some("unclosed_tag: missing </tool_call>".to_string()),
            });
            cursor = text.len();
            break;
        };

        let block = &after_start[..end];
        let next_cursor = start + "<tool_call>".len() + end + "</tool_call>".len();

        match parse_xml_function_tool_call(block) {
            Ok(Some((name, arguments))) => {
                calls.push(ParsedToolCall {
                    id: format!("fallback-call-{idx}"),
                    name,
                    arguments,
                    parse_error: None,
                });
                idx += 1;
            }
            Err(err) => {
                let name = peek_xml_function_name(block).unwrap_or_default();
                calls.push(ParsedToolCall {
                    id: format!("fallback-call-{idx}"),
                    name,
                    arguments: serde_json::Value::Object(Default::default()),
                    parse_error: Some(err),
                });
                idx += 1;
            }
            Ok(None) => {
                if let Some(parsed) = parse_json_call_object(block.trim(), idx) {
                    calls.push(parsed);
                    idx += 1;
                } else {
                    // Preserve unparseable non-XML, non-JSON blocks so nothing is silently lost.
                    cleaned.push_str("<tool_call>");
                    cleaned.push_str(block);
                    cleaned.push_str("</tool_call>");
                }
            }
        }
        cursor = next_cursor;
    }

    if cursor < text.len() {
        cleaned.push_str(&text[cursor..]);
    }
    (calls, cleaned.trim().to_string())
}

/// Shell patterns whose last word is a path target (`rm -rf /`, `rm -rf .git`,
/// `chmod 777 /`) name that exact target, not every path that starts with it.
fn is_path_target_pattern(pattern: &str) -> bool {
    let mut words = pattern.split_whitespace();
    let first = words.next().unwrap_or("");
    let last = words.last().unwrap_or("");
    matches!(first, "rm" | "chmod") && last.starts_with(['/', '~', '$', '.', '*'])
}

/// Substring match, except that a path-target pattern must end where the path ends:
/// `rm -rf /` matches `rm -rf /`, `rm -rf /*` and `rm -rf / && ls`, but not
/// `rm -rf /tmp/build`.
fn shell_pattern_matches(value: &str, pattern: &str) -> bool {
    if !is_path_target_pattern(pattern) {
        return value.contains(pattern);
    }
    value.match_indices(pattern).any(|(start, m)| {
        let rest = &value[start + m.len()..];
        // `rm -rf ~/` and `rm -rf /*` name the same target as `rm -rf ~` and `rm -rf /`.
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        let rest = rest.strip_prefix('*').unwrap_or(rest);
        match rest.chars().next() {
            None => true,
            Some(c) => c.is_whitespace() || matches!(c, ';' | '&' | '|' | ')' | '"' | '\'' | '`'),
        }
    })
}

/// Detects destructive shell commands that would wipe the workspace root,
/// root filesystem, home directory, or git repository.
pub fn is_destructive_command(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_ascii_lowercase();
    let trimmed = lower.trim();

    const DANGEROUS_PATTERNS: [(&str, &str); 23] = [
        (
            "rm -rf /",
            "destructive root directory removal (`rm -rf /`)",
        ),
        (
            "rm -fr /",
            "destructive root directory removal (`rm -fr /`)",
        ),
        ("rm -rf /*", "destructive root directory wipe (`rm -rf /*`)"),
        (
            "rm -rf ~",
            "destructive home directory removal (`rm -rf ~`)",
        ),
        (
            "rm -rf $home",
            "destructive home directory removal (`rm -rf $HOME`)",
        ),
        (
            "rm -rf /etc",
            "destructive system directory removal (`rm -rf /etc`)",
        ),
        (
            "rm -rf /usr",
            "destructive system directory removal (`rm -rf /usr`)",
        ),
        (
            "rm -rf /var",
            "destructive system directory removal (`rm -rf /var`)",
        ),
        (
            "rm -rf /boot",
            "destructive system directory removal (`rm -rf /boot`)",
        ),
        (
            "rm -rf .",
            "destructive workspace directory wipe (`rm -rf .`)",
        ),
        (
            "rm -rf ..",
            "destructive parent directory removal (`rm -rf ..`)",
        ),
        (
            "rm -rf *",
            "destructive workspace wildcard wipe (`rm -rf *`)",
        ),
        (
            "rm -rf .git",
            "destructive git repository removal (`rm -rf .git`)",
        ),
        (
            "rm -rf .velox",
            "destructive velox config directory removal (`rm -rf .velox`)",
        ),
        (
            "rm -rf .ssh",
            "destructive ssh credentials removal (`rm -rf .ssh`)",
        ),
        ("mkfs", "destructive filesystem formatting (`mkfs`)"),
        ("> /dev/sda", "raw disk wipe (`> /dev/sda`)"),
        ("> /dev/nvme", "raw disk wipe (`> /dev/nvme`)"),
        ("dd if=/dev/zero", "raw disk wipe (`dd if=/dev/zero`)"),
        ("dd if=/dev/urandom", "raw disk wipe (`dd if=/dev/urandom`)"),
        (":(){ :|:& };:", "fork bomb"),
        (
            "chmod -r 777 /",
            "destructive root permission change (`chmod -R 777 /`)",
        ),
        (
            "chmod 777 /",
            "destructive root permission change (`chmod 777 /`)",
        ),
    ];

    for (pat, reason) in DANGEROUS_PATTERNS {
        if shell_pattern_matches(trimmed, pat) {
            return Some(reason);
        }
    }
    None
}

fn strip_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest.split_once('\n').map(|(_, body)| body).unwrap_or(rest);
        if let Some(inner) = after_lang.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

fn parse_json_call_object(raw: &str, idx: usize) -> Option<ParsedToolCall> {
    let clean = strip_json_fence(raw);
    let val: serde_json::Value = serde_json::from_str(clean).ok()?;
    let name = val.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let raw_args = val.get("arguments").or_else(|| val.get("parameters"));
    let (arguments, parse_error) = match raw_args {
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                (serde_json::Value::Object(Default::default()), None)
            } else {
                match serde_json::from_str::<serde_json::Value>(trimmed) {
                    Ok(parsed) => (parsed, None),
                    Err(err) => (
                        serde_json::Value::Object(Default::default()),
                        Some(format!("Invalid JSON arguments: {err}")),
                    ),
                }
            }
        }
        Some(other) => (other.clone(), None),
        None => (serde_json::Value::Object(Default::default()), None),
    };
    Some(ParsedToolCall {
        id: format!("fallback-call-{idx}"),
        name,
        arguments,
        parse_error,
    })
}

/// Detects identical repeated tool calls in a turn and returns a reminder message when tripped.
#[derive(Debug, Default)]
pub struct RepeatToolGuard {
    counts: HashMap<String, usize>,
}

impl RepeatToolGuard {
    pub fn record(&mut self, name: &str, args: &serde_json::Value) -> Option<String> {
        let key = format!("{name}:{}", serde_json::to_string(args).unwrap_or_default());
        let count = self.counts.entry(key).or_insert(0);
        *count += 1;
        if *count >= 3 {
            Some(format!(
                "You already called `{name}` with these exact arguments {} times. Use the previous result or try a different approach instead of repeating the same call.",
                *count
            ))
        } else {
            None
        }
    }
}

/// Stops runaway turns after repeated consecutive tool errors.
#[derive(Debug)]
pub struct CircuitBreaker {
    max_consecutive_failures: usize,
    consecutive_failures: usize,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self {
            max_consecutive_failures: 4,
            consecutive_failures: 0,
        }
    }
}

impl CircuitBreaker {
    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
    }

    pub fn record_failure(&mut self) -> bool {
        self.consecutive_failures += 1;
        self.is_tripped()
    }

    pub fn is_tripped(&self) -> bool {
        self.consecutive_failures >= self.max_consecutive_failures
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_thinking_tags() {
        let (think, vis) = split_thinking("<think>step 1\nstep 2</think>\nHello there.");
        assert_eq!(think, "step 1\nstep 2");
        assert_eq!(vis, "Hello there.");

        let (think_ws, vis_ws) = split_thinking("  \n<think>reason</think>\nAnswer");
        assert_eq!(think_ws, "reason");
        assert_eq!(vis_ws, "Answer");

        let (think_prefilled, vis_prefilled) =
            split_thinking("checking options first\n</think>\nFinal reply.");
        assert_eq!(think_prefilled, "checking options first");
        assert_eq!(vis_prefilled, "Final reply.");
    }

    #[test]
    fn parses_fallback_tool_calls() {
        let raw = r#"Let me check.
<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>"#;
        let (calls, text) = parse_tool_calls_from_text(raw);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "README.md");
        assert_eq!(text, "Let me check.");

        let fenced = "<tool_call>\n```json\n{\"name\":\"list_files\",\"parameters\":{\"path\":\".\"}}\n```\n</tool_call>";
        let (calls2, _) = parse_tool_calls_from_text(fenced);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "list_files");
        assert_eq!(calls2[0].arguments["path"], ".");
        assert!(calls2[0].parse_error.is_none());

        let bad_args = r#"<tool_call>{"name":"read_file","arguments":"{broken"}</tool_call>"#;
        let (calls3, _) = parse_tool_calls_from_text(bad_args);
        assert_eq!(calls3.len(), 1);
        assert!(calls3[0].parse_error.is_some());
    }

    #[test]
    fn parses_xml_calls_isolates_fences_and_flags_unclosed() {
        let xml = "Checking.\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let (calls, text) = parse_tool_calls_from_text(xml);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "Cargo.toml");
        assert!(calls[0].parse_error.is_none());
        assert_eq!(text, "Checking.");

        let fenced = "Example:\n~~~\n<tool_call><function=shell><parameter=command>echo hi</parameter></function></tool_call>\n~~~";
        let (calls_fenced, text_fenced) = parse_tool_calls_from_text(fenced);
        assert!(calls_fenced.is_empty());
        assert_eq!(text_fenced, fenced);

        let unclosed = "<tool_call><function=shell><parameter=command>echo hi";
        let (calls_unclosed, _) = parse_tool_calls_from_text(unclosed);
        assert_eq!(calls_unclosed.len(), 1);
        assert!(calls_unclosed[0]
            .parse_error
            .as_deref()
            .unwrap_or("")
            .contains("unclosed_tag"));
    }

    #[test]
    fn destructive_command_matches_exact_targets_only() {
        assert!(is_destructive_command("rm -rf /").is_some());
        assert!(is_destructive_command("rm -rf /*").is_some());
        assert!(is_destructive_command("rm -rf ~/").is_some());
        assert!(is_destructive_command("rm -rf $HOME").is_some());
        assert!(is_destructive_command("rm -rf .").is_some());
        assert!(is_destructive_command("rm -rf ..").is_some());
        assert!(is_destructive_command("rm -rf .git/").is_some());
        assert!(is_destructive_command("rm -rf *").is_some());
        assert!(is_destructive_command("rm -rf /tmp/t && rm -rf /").is_some());

        assert!(is_destructive_command("rm -rf /tmp/t").is_none());
        assert!(is_destructive_command("rm -rf ./build").is_none());
        assert!(is_destructive_command("rm -rf .venv").is_none());
        assert!(is_destructive_command("rm -rf .github/workflows/old.yml").is_none());
        assert!(is_destructive_command("rm -rf *.o").is_none());
    }

    #[test]
    fn repeat_guard_and_circuit_breaker_trip() {
        let mut guard = RepeatToolGuard::default();
        let args = serde_json::json!({"path": "a.txt"});
        assert!(guard.record("read_file", &args).is_none());
        assert!(guard.record("read_file", &args).is_none());
        assert!(guard.record("read_file", &args).is_some());

        let mut cb = CircuitBreaker::default();
        assert!(!cb.record_failure());
        assert!(!cb.record_failure());
        cb.record_success();
        assert!(!cb.record_failure());
        assert!(!cb.record_failure());
        assert!(!cb.record_failure());
        assert!(!cb.is_tripped());
        assert!(cb.record_failure());
        assert!(cb.is_tripped());
        cb.record_success();
        assert!(!cb.is_tripped());
    }
}
