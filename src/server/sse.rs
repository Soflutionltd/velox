//! Server-Sent Events streaming for `chat/completions` and `messages`.
//!
//! Two response shapes are produced from the same underlying `StreamChunk`
//! source: the OpenAI Chat Completions delta format, and the Anthropic
//! Messages event format. Both support live incremental tool-call streaming
//! via [`StreamingToolParser`] when tools are enabled on the request.

use crate::api::tool_calling::{ParsedCall, StreamToolEvent, StreamingToolParser};
use crate::backend::traits::StreamChunk;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures::stream::{Stream, StreamExt};
use serde_json::json;
use std::convert::Infallible;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Wrap a `StreamChunk` stream into an OpenAI-compatible `chat.completion.chunk`
/// SSE response (plain text mode).
pub fn openai_chat_sse(
    model: String,
    upstream: impl Stream<Item = StreamChunk> + Send + 'static,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    openai_chat_sse_with_tools(model, upstream, false)
}

/// Wrap a `StreamChunk` stream into an OpenAI-compatible `chat.completion.chunk`
/// SSE response, optionally extracting live `<tool_call>` blocks into
/// `choices[0].delta.tool_calls` events.
pub fn openai_chat_sse_with_tools(
    model: String,
    upstream: impl Stream<Item = StreamChunk> + Send + 'static,
    parse_tools: bool,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = unix_seconds();

    struct OpenAiState {
        sent_role: bool,
        tool_index: usize,
        parser: StreamingToolParser,
    }

    let state = OpenAiState {
        sent_role: false,
        tool_index: 0,
        parser: StreamingToolParser::new(),
    };

    let make_text_event = |id: &str, created: u64, model: &str, st: &mut OpenAiState, text: String| {
        let mut delta = json!({ "content": text });
        if !st.sent_role {
            delta["role"] = json!("assistant");
            st.sent_role = true;
        }
        Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": null,
                }],
            })
            .to_string(),
        )
    };

    let make_tool_event = |id: &str, created: u64, model: &str, st: &mut OpenAiState, call: ParsedCall| {
        let idx = st.tool_index;
        st.tool_index += 1;
        let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
        let mut delta = json!({
            "tool_calls": [{
                "index": idx,
                "id": call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments_json,
                }
            }]
        });
        if !st.sent_role {
            delta["role"] = json!("assistant");
            st.sent_role = true;
        }
        Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": null,
                }],
            })
            .to_string(),
        )
    };

    let body = futures::stream::unfold(
        (Box::pin(upstream), state, false),
        move |(mut upstream, mut st, finished)| {
            let id = id.clone();
            let model = model.clone();
            async move {
                if finished {
                    return None;
                }
                match upstream.next().await {
                    Some(StreamChunk::Token { text_delta, .. }) => {
                        let mut out = Vec::new();
                        if parse_tools {
                            for ev in st.parser.push(&text_delta) {
                                match ev {
                                    StreamToolEvent::Text(t) if !t.is_empty() => {
                                        out.push(make_text_event(&id, created, &model, &mut st, t));
                                    }
                                    StreamToolEvent::ToolCall(call) => {
                                        out.push(make_tool_event(&id, created, &model, &mut st, call));
                                    }
                                    _ => {}
                                }
                            }
                        } else if !text_delta.is_empty() || !st.sent_role {
                            out.push(make_text_event(&id, created, &model, &mut st, text_delta));
                        }
                        Some((futures::stream::iter(out), (upstream, st, false)))
                    }
                    Some(StreamChunk::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                    }) => {
                        let mut out = Vec::new();
                        if parse_tools {
                            for ev in st.parser.finish() {
                                match ev {
                                    StreamToolEvent::Text(t) if !t.is_empty() => {
                                        out.push(make_text_event(&id, created, &model, &mut st, t));
                                    }
                                    StreamToolEvent::ToolCall(call) => {
                                        out.push(make_tool_event(&id, created, &model, &mut st, call));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        let effective_finish = if st.tool_index > 0 {
                            "tool_calls".to_string()
                        } else {
                            finish_reason
                        };
                        out.push(Event::default().data(
                            json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": effective_finish,
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                },
                            })
                            .to_string(),
                        ));
                        out.push(Event::default().data("[DONE]"));
                        Some((futures::stream::iter(out), (upstream, st, true)))
                    }
                    Some(StreamChunk::Error(msg)) => {
                        let out = vec![
                            Event::default().data(
                                json!({
                                    "id": id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "error": { "message": msg, "type": "inference_error" },
                                })
                                .to_string(),
                            ),
                            Event::default().data("[DONE]"),
                        ];
                        Some((futures::stream::iter(out), (upstream, st, true)))
                    }
                    None => {
                        let out = vec![Event::default().data("[DONE]")];
                        Some((futures::stream::iter(out), (upstream, st, true)))
                    }
                }
            }
        },
    )
    .flatten()
    .map(Ok::<_, Infallible>);

    Sse::new(body).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

/// Wrap a `StreamChunk` stream into Anthropic Messages SSE events (plain text mode).
pub fn anthropic_messages_sse(
    model: String,
    upstream: impl Stream<Item = StreamChunk> + Send + 'static,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    anthropic_messages_sse_with_tools(model, upstream, false)
}

/// Wrap a `StreamChunk` stream into Anthropic Messages SSE events with
/// streaming `tool_use` content blocks when `parse_tools` is true.
///
/// Emits the canonical Anthropic sequence:
///   message_start -> (content_block_start -> content_block_delta* -> content_block_stop)+
///   -> message_delta -> message_stop
pub fn anthropic_messages_sse_with_tools(
    model: String,
    upstream: impl Stream<Item = StreamChunk> + Send + 'static,
    parse_tools: bool,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());

    struct AnthroState {
        next_block_index: usize,
        open_text_block: Option<usize>,
        saw_tool_use: bool,
        parser: StreamingToolParser,
    }

    let push_text = |st: &mut AnthroState, out: &mut Vec<Event>, text: String| {
        if text.is_empty() {
            return;
        }
        let idx = match st.open_text_block {
            Some(idx) => idx,
            None => {
                let idx = st.next_block_index;
                st.next_block_index += 1;
                st.open_text_block = Some(idx);
                out.push(anthropic_event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": { "type": "text", "text": "" },
                    }),
                ));
                idx
            }
        };
        out.push(anthropic_event(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": { "type": "text_delta", "text": text },
            }),
        ));
    };

    let close_text_if_open = |st: &mut AnthroState, out: &mut Vec<Event>| {
        if let Some(idx) = st.open_text_block.take() {
            out.push(anthropic_event(
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
    };

    let push_tool = move |st: &mut AnthroState, out: &mut Vec<Event>, call: ParsedCall| {
        if let Some(idx) = st.open_text_block.take() {
            out.push(anthropic_event(
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
        let idx = st.next_block_index;
        st.next_block_index += 1;
        st.saw_tool_use = true;
        let tool_id = format!("toolu_{}", uuid::Uuid::new_v4().simple());
        out.push(anthropic_event(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": call.name,
                    "input": {},
                },
            }),
        ));
        out.push(anthropic_event(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": call.arguments_json,
                },
            }),
        ));
        out.push(anthropic_event(
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": idx }),
        ));
    };

    let header = futures::stream::iter([anthropic_event(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": 0, "output_tokens": 0 },
            },
        }),
    )]);

    let state = AnthroState {
        next_block_index: 0,
        open_text_block: None,
        saw_tool_use: false,
        parser: StreamingToolParser::new(),
    };

    let body = futures::stream::unfold(
        (Box::pin(upstream), state, false),
        move |(mut upstream, mut st, finished)| async move {
            if finished {
                return None;
            }
            match upstream.next().await {
                Some(StreamChunk::Token { text_delta, .. }) => {
                    let mut out = Vec::new();
                    if parse_tools {
                        for ev in st.parser.push(&text_delta) {
                            match ev {
                                StreamToolEvent::Text(t) => push_text(&mut st, &mut out, t),
                                StreamToolEvent::ToolCall(call) => push_tool(&mut st, &mut out, call),
                            }
                        }
                    } else {
                        push_text(&mut st, &mut out, text_delta);
                    }
                    Some((futures::stream::iter(out), (upstream, st, false)))
                }
                Some(StreamChunk::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    let mut out = Vec::new();
                    if parse_tools {
                        for ev in st.parser.finish() {
                            match ev {
                                StreamToolEvent::Text(t) => push_text(&mut st, &mut out, t),
                                StreamToolEvent::ToolCall(call) => push_tool(&mut st, &mut out, call),
                            }
                        }
                    }
                    close_text_if_open(&mut st, &mut out);
                    let stop_reason = if st.saw_tool_use {
                        "tool_use"
                    } else {
                        map_stop_reason(&finish_reason)
                    };
                    out.push(anthropic_event(
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": null,
                            },
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": completion_tokens,
                            },
                        }),
                    ));
                    out.push(anthropic_event("message_stop", json!({ "type": "message_stop" })));
                    Some((futures::stream::iter(out), (upstream, st, true)))
                }
                Some(StreamChunk::Error(msg)) => {
                    let out = vec![anthropic_event(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "inference_error", "message": msg },
                        }),
                    )];
                    Some((futures::stream::iter(out), (upstream, st, true)))
                }
                None => {
                    let mut out = Vec::new();
                    close_text_if_open(&mut st, &mut out);
                    out.push(anthropic_event("message_stop", json!({ "type": "message_stop" })));
                    Some((futures::stream::iter(out), (upstream, st, true)))
                }
            }
        },
    )
    .flatten();

    let stream = header.chain(body).map(Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn anthropic_event(name: &'static str, payload: serde_json::Value) -> Event {
    Event::default().event(name).data(payload.to_string())
}

/// Convert OpenAI-style finish_reason -> Anthropic stop_reason.
fn map_stop_reason(finish: &str) -> &'static str {
    match finish {
        "stop" => "end_turn",
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;

    async fn sse_body_string(resp: axum::response::Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn openai_sse_streams_tool_calls_and_sets_finish_reason() {
        let chunks = vec![
            StreamChunk::Token { token_id: 1, text_delta: "Let me check. ".into() },
            StreamChunk::Token { token_id: 2, text_delta: "<tool_".into() },
            StreamChunk::Token { token_id: 3, text_delta: "call>{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}</tool_call>".into() },
            StreamChunk::Done {
                finish_reason: "stop".into(),
                prompt_tokens: 12,
                completion_tokens: 18,
            },
        ];
        let sse = openai_chat_sse_with_tools("qwen3".into(), futures::stream::iter(chunks), true);
        let body = sse_body_string(sse.into_response()).await;

        assert!(body.contains("\"content\":\"Let me check. \""));
        assert!(body.contains("\"tool_calls\""));
        assert!(body.contains("\"name\":\"ls\""));
        assert!(body.contains("\"finish_reason\":\"tool_calls\""));
        assert!(body.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn anthropic_sse_streams_text_then_tool_use_blocks() {
        let chunks = vec![
            StreamChunk::Token { token_id: 1, text_delta: "Inspecting ".into() },
            StreamChunk::Token { token_id: 2, text_delta: "<tool_call><function=read_file><parameter=path>Cargo.toml</parameter></function></tool_call>".into() },
            StreamChunk::Done {
                finish_reason: "stop".into(),
                prompt_tokens: 20,
                completion_tokens: 25,
            },
        ];
        let sse = anthropic_messages_sse_with_tools("qwen3".into(), futures::stream::iter(chunks), true);
        let body = sse_body_string(sse.into_response()).await;

        assert!(body.contains("event: message_start"));
        assert!(body.contains("\"type\":\"text_delta\""));
        assert!(body.contains("\"text\":\"Inspecting \""));
        assert!(body.contains("\"type\":\"tool_use\""));
        assert!(body.contains("\"name\":\"read_file\""));
        assert!(body.contains("\"type\":\"input_json_delta\""));
        assert!(body.contains("\"stop_reason\":\"tool_use\""));
        assert!(body.contains("event: message_stop"));
    }
}
