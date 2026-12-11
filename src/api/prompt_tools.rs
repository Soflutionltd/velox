//! Turns API conversations that use tools into the chat messages the models read.
//!
//! Follows `encoding_qwen4.py`: past calls are written as `<function=...>` blocks, their
//! results come back as `tool` turns in the order of the calls, and the tool list is
//! serialised the way Python's `json.dumps(..., ensure_ascii=False)` does.

use crate::backend::traits::ChatMessage;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io;

/// First words of the tool list. Qwen4 renders that list in its own leading system turn.
pub const TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions";

/// One message of an OpenAI or Anthropic conversation, before rendering.
#[derive(Debug, Clone, Default)]
pub struct Turn {
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<PastCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PastCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
}

pub fn render_turns(mut turns: Vec<Turn>) -> Vec<ChatMessage> {
    order_tool_results(&mut turns);
    turns
        .into_iter()
        .map(|turn| {
            let mut content = turn.content;
            if !turn.calls.is_empty() {
                content = content.trim().to_string();
            }
            for call in &turn.calls {
                content.push_str(&render_call(call));
            }
            let reasoning = turn.reasoning.trim();
            if !reasoning.is_empty() {
                content = format!("<think>{reasoning}</think>{content}");
            }
            ChatMessage {
                role: turn.role,
                content,
            }
        })
        .collect()
}

/// Puts each run of tool results in the order of the calls of the preceding assistant turn.
/// A run with a missing or unknown id is left as it came.
fn order_tool_results(turns: &mut [Turn]) {
    let mut positions: HashMap<String, usize> = HashMap::new();
    let mut index = 0;
    while index < turns.len() {
        if turns[index].role == "assistant" {
            positions.clear();
            for (position, call) in turns[index].calls.iter().enumerate() {
                if let Some(id) = &call.id {
                    positions.entry(id.clone()).or_insert(position);
                }
            }
        }
        if turns[index].role != "tool" {
            index += 1;
            continue;
        }
        let end = turns[index..]
            .iter()
            .position(|turn| turn.role != "tool")
            .map_or(turns.len(), |offset| index + offset);
        let run = &mut turns[index..end];
        let position_of = |turn: &Turn| {
            turn.tool_call_id
                .as_ref()
                .and_then(|id| positions.get(id).copied())
        };
        if run.iter().all(|turn| position_of(turn).is_some()) {
            run.sort_by_key(position_of);
        }
        index = end;
    }
}

fn render_call(call: &PastCall) -> String {
    let parsed;
    let arguments = match &call.arguments {
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(value) => {
                parsed = value;
                &parsed
            }
            Err(_) => &call.arguments,
        },
        other => other,
    };
    let mut block = format!("<tool_call>\n<function={}>\n", call.name);
    let mut parameter = |name: &str, value: &Value| {
        let text = match value {
            Value::String(text) => text.clone(),
            other => python_json(other),
        };
        block.push_str(&format!("<parameter={name}>\n{text}\n</parameter>\n"));
    };
    match arguments {
        Value::Object(fields) => fields.iter().for_each(|(name, value)| parameter(name, value)),
        Value::Null => {}
        Value::String(text) if text.trim().is_empty() => {}
        other => parameter("", other),
    }
    block.push_str("</function>\n</tool_call>");
    block
}

/// Adds the tool list to the first system message, or as a new one.
pub fn inject_tools(messages: &mut Vec<ChatMessage>, tools: &[Value]) {
    let already_listed = messages
        .first()
        .is_some_and(|m| m.role == "system" && m.content.contains("<tools>"));
    if tools.is_empty() || already_listed {
        return;
    }

    let mut block = format!(
        "{TOOLS_HEADER} to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n"
    );
    for tool in tools {
        block.push_str(&python_json(&openai_schema(tool)));
        block.push('\n');
    }
    block.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n\
         <function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n\
         </tool_call>",
    );

    match messages.first_mut().filter(|m| m.role == "system") {
        Some(first) => {
            if !first.content.is_empty() {
                first.content.push_str("\n\n");
            }
            first.content.push_str(&block);
        }
        None => messages.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: block,
            },
        ),
    }
}

fn openai_schema(tool: &Value) -> Value {
    if tool.get("type").and_then(Value::as_str) == Some("function") && tool.get("function").is_some() {
        return tool.clone();
    }
    if let Some(function) = tool.get("function") {
        return json!({ "type": "function", "function": function });
    }
    if let Some(schema) = tool.get("input_schema") {
        return json!({
            "type": "function",
            "function": {
                "name": tool.get("name").cloned().unwrap_or(json!("")),
                "description": tool.get("description").cloned().unwrap_or(json!("")),
                "parameters": schema,
            }
        });
    }
    json!({ "type": "function", "function": tool })
}

/// `json.dumps(value, ensure_ascii=False)`: a space after each comma and colon.
fn python_json(value: &Value) -> String {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, PythonFormatter);
    value
        .serialize(&mut serializer)
        .expect("a JSON value always serialises to memory");
    String::from_utf8(bytes).expect("serde_json writes UTF-8")
}

struct PythonFormatter;

impl serde_json::ser::Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_result(id: &str, content: &str) -> Turn {
        Turn {
            role: "tool".into(),
            content: content.into(),
            tool_call_id: Some(id.into()),
            ..Turn::default()
        }
    }

    #[test]
    fn past_calls_use_the_official_layout_and_keep_argument_order() {
        let turn = Turn {
            role: "assistant".into(),
            content: "Je lis. ".into(),
            reasoning: "Il faut lire.\n".into(),
            calls: vec![PastCall {
                id: None,
                name: "read_file".into(),
                arguments: json!("{\"path\":\"a.rs\",\"limit\":5,\"blocks\":[1,{\"b\":2}]}"),
            }],
            tool_call_id: None,
        };
        assert_eq!(
            render_turns(vec![turn])[0].content,
            "<think>Il faut lire.</think>Je lis.<tool_call>\n<function=read_file>\n\
             <parameter=path>\na.rs\n</parameter>\n<parameter=limit>\n5\n</parameter>\n\
             <parameter=blocks>\n[1, {\"b\": 2}]\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn tool_results_follow_the_order_of_the_calls() {
        let call = |id: &str| PastCall {
            id: Some(id.into()),
            name: "ls".into(),
            arguments: json!({}),
        };
        let assistant = Turn {
            role: "assistant".into(),
            calls: vec![call("a"), call("b")],
            ..Turn::default()
        };
        let rendered = render_turns(vec![assistant.clone(), tool_result("b", "B"), tool_result("a", "A")]);
        assert_eq!((rendered[1].content.as_str(), rendered[2].content.as_str()), ("A", "B"));

        let unknown = render_turns(vec![assistant, tool_result("z", "Z"), tool_result("a", "A")]);
        assert_eq!(unknown[1].content, "Z");
    }

    #[test]
    fn tools_join_the_first_system_message() {
        let mut messages = vec![ChatMessage { role: "system".into(), content: "Aide.".into() }];
        inject_tools(&mut messages, &[json!({"name": "ls", "input_schema": {"type": "object"}})]);
        assert_eq!(messages.len(), 1);
        assert!(messages[0].content.starts_with("Aide.\n\n# Tools\n\nYou may call"));
        assert!(messages[0].content.contains(
            "{\"type\": \"function\", \"function\": {\"name\": \"ls\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}}\n</tools>"
        ));
    }
}
