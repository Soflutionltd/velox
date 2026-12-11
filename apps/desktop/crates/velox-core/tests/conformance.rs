use velox_core::guard::{is_destructive_command, parse_tool_calls_from_text, split_thinking};
use velox_core::streaming::{SseLines, TextRouter};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct Fixture {
    schema_version: u32,
    id: String,
    #[allow(dead_code)]
    title: String,
    #[allow(dead_code)]
    category: String,
    input: FixtureInput,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct FixtureInput {
    chunks: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Expected {
    Calls {
        #[serde(default)]
        text: String,
        calls: Vec<ExpectedCall>,
    },
    PlainText {
        text: String,
    },
    ParseError {
        error_kind: String,
    },
    Veto {
        tool_name: String,
        category: String,
        #[serde(default)]
        matched_pattern: Option<String>,
    },
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct ExpectedCall {
    name: String,
    arguments: BTreeMap<String, String>,
}

#[derive(Debug)]
enum Actual {
    Calls {
        text: String,
        calls: Vec<ExpectedCall>,
    },
    PlainText {
        text: String,
    },
    ParseError {
        reason: String,
    },
    Veto {
        tool_name: String,
        category: String,
        matched_pattern: Option<String>,
    },
}

fn locate_fixtures_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("KEEL_CONFORMANCE_DIR") {
        let p = PathBuf::from(&dir);
        let sub = p.join("fixtures");
        if sub.is_dir() {
            return Some(sub);
        }
        assert!(
            p.is_dir(),
            "KEEL_CONFORMANCE_DIR={dir} does not exist or is not a directory"
        );
        return Some(p);
    }
    let sibling =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../keel-arena/conformance/fixtures");
    sibling.is_dir().then_some(sibling)
}

fn run_fixture(fixture: &Fixture) -> Actual {
    // 1. Feed raw chunks through SseLines + TextRouter (matching keel-core's stream_completion).
    let mut decoder = SseLines::default();
    let mut router = TextRouter::default();
    let mut content = String::new();

    for chunk in &fixture.input.chunks {
        let sse_line = format!(
            "data: {}\n",
            json!({"choices": [{"delta": {"content": chunk}}]})
        );
        let data_lines = decoder.push(sse_line.as_bytes()).expect("SSE must decode");
        for data in data_lines {
            let val: Value = serde_json::from_str(&data).expect("SSE JSON must parse");
            if let Some(c) = val
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
            {
                content.push_str(c);
                let _ = router.push(c);
            }
        }
    }
    let done_lines = decoder.push(b"data: [DONE]\n").expect("[DONE] must decode");
    assert_eq!(done_lines, vec!["[DONE]"]);
    let _ = decoder.finish().expect("decoder finish");
    let _ = router.finish();

    // 2. Strip thinking blocks (paired <think>/<thought> and stray closing-tag leakage).
    let (_thinking, clean_content) = split_thinking(&content);

    // 3. Parse inline text tool calls using keel-core's parser.
    let (calls, cleaned) = parse_tool_calls_from_text(&clean_content);

    // 4. Report parse errors first (must never execute partial/malformed calls).
    if let Some(err) = calls.iter().find_map(|c| c.parse_error.clone()) {
        return Actual::ParseError { reason: err };
    }

    if calls.is_empty() {
        return Actual::PlainText { text: cleaned };
    }

    // 5. Run keel-core's destructive shell command veto check.
    for call in &calls {
        if matches!(call.name.as_str(), "shell" | "bash" | "sh" | "run_shell") {
            if let Some(cmd) = call.arguments.get("command").and_then(Value::as_str) {
                if let Some(reason) = is_destructive_command(cmd) {
                    return Actual::Veto {
                        tool_name: call.name.clone(),
                        category: "destructive_command".to_string(),
                        matched_pattern: Some(reason.to_string()),
                    };
                }
            }
        }
    }

    // 6. Convert parsed calls to ExpectedCall for exact comparison.
    let actual_calls = calls
        .into_iter()
        .map(|c| {
            let mut arguments = BTreeMap::new();
            if let Some(obj) = c.arguments.as_object() {
                for (k, v) in obj {
                    let s = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    arguments.insert(k.clone(), s);
                }
            }
            ExpectedCall {
                name: c.name,
                arguments,
            }
        })
        .collect();

    Actual::Calls {
        text: cleaned,
        calls: actual_calls,
    }
}

#[test]
fn keel_tool_call_protocol_conformance() {
    let Some(dir) = locate_fixtures_dir() else {
        eprintln!("conformance fixtures are not in this repo; skipping");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read fixtures dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 20,
        "expected at least 20 conformance fixtures in {}",
        dir.display()
    );

    let mut failures = Vec::new();
    for path in &paths {
        let raw = std::fs::read_to_string(path).expect("read fixture");
        let fixture: Fixture = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid fixture {}: {e}", path.display()));
        assert_eq!(fixture.schema_version, 1, "unsupported schema_version");

        let actual = run_fixture(&fixture);
        let mismatch = match (&fixture.expected, &actual) {
            (
                Expected::Calls {
                    text: exp_text,
                    calls: exp_calls,
                },
                Actual::Calls {
                    text: act_text,
                    calls: act_calls,
                },
            ) => {
                if exp_text != act_text || exp_calls != act_calls {
                    Some(format!(
                        "expected calls={exp_calls:?} text={exp_text:?}, got calls={act_calls:?} text={act_text:?}"
                    ))
                } else {
                    None
                }
            }
            (Expected::PlainText { text: exp_text }, Actual::PlainText { text: act_text }) => {
                if exp_text != act_text {
                    Some(format!("expected text={exp_text:?}, got text={act_text:?}"))
                } else {
                    None
                }
            }
            (Expected::ParseError { error_kind }, Actual::ParseError { reason }) => {
                if !reason.contains(error_kind.as_str()) {
                    Some(format!(
                        "expected parse_error containing {error_kind:?}, got {reason:?}"
                    ))
                } else {
                    None
                }
            }
            (
                Expected::Veto {
                    tool_name: exp_tool,
                    category: exp_cat,
                    matched_pattern: exp_pat,
                },
                Actual::Veto {
                    tool_name: act_tool,
                    category: act_cat,
                    matched_pattern: act_pat,
                },
            ) => {
                let pat_ok = match (exp_pat, act_pat) {
                    (Some(ep), Some(ap)) => ap.contains(ep.as_str()),
                    (None, _) => true,
                    (Some(_), None) => false,
                };
                if exp_tool != act_tool || exp_cat != act_cat || !pat_ok {
                    Some(format!(
                        "expected veto tool={exp_tool} cat={exp_cat} pat={exp_pat:?}, got tool={act_tool} cat={act_cat} pat={act_pat:?}"
                    ))
                } else {
                    None
                }
            }
            (exp, act) => Some(format!("expected {exp:?}, got {act:?}")),
        };

        if let Some(msg) = mismatch {
            failures.push(format!(
                "  - [{}] {}: {}",
                path.file_name().unwrap().to_string_lossy(),
                fixture.id,
                msg
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "conformance failures ({}/{}):\n{}",
        failures.len(),
        paths.len(),
        failures.join("\n")
    );
}
