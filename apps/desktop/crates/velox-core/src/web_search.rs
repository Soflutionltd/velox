//! Explicit web search and URL reader for Velox Desktop.
//!
//! Supports zero-config DuckDuckGo (HTML + Lite fallback + Instant Answer) as well
//! as optional Brave Search API, Tavily API, and self-hosted SearXNG.
//! `read_url` follows up to 5 HTTP redirects while validating every hop against
//! SSRF (private, loopback, link-local, and embedded-credential URLs are blocked).

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_QUERY_CHARS: usize = 300;
const MAX_RESULT_CHARS: usize = 7_500;
const MAX_ORGANIC: usize = 6;
const MAX_PAGE_BYTES: usize = 512 * 1024;
const MAX_REDIRECTS: usize = 5;

const USER_AGENT: &str = concat!(
    "VeloxDesktop/",
    env!("CARGO_PKG_VERSION"),
    " (local assistant)"
);
const BROWSER_USER_AGENT: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WebSearchConfig {
    /// `"duckduckgo"` (default, free, no API key), `"brave"`, `"tavily"`, or `"searxng"`.
    pub provider: String,
    /// Optional API key for Brave Search or Tavily (never stored in `config.json`).
    pub api_key: Option<String>,
    /// Optional base URL for self-hosted SearXNG (e.g. `http://127.0.0.1:8888`).
    pub searxng_url: Option<String>,
}

impl Default for WebSearchConfig {
    fn default() -> Self {
        Self {
            provider: "duckduckgo".to_string(),
            api_key: None,
            searxng_url: None,
        }
    }
}

/// Returns today's UTC date as `YYYY-MM-DD` without external date crates.
pub fn current_utc_date_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}")
}

fn search_http_client() -> Result<&'static reqwest::Client> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent(USER_AGENT)
        .build()?;
    Ok(CLIENT.get_or_init(|| built))
}

fn read_url_http_client() -> Result<&'static reqwest::Client> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(BROWSER_USER_AGENT)
        .build()?;
    Ok(CLIENT.get_or_init(|| built))
}

fn is_private_or_local_host(host: &str) -> bool {
    let h = host
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .to_ascii_lowercase();
    if h.is_empty()
        || h == "localhost"
        || h == "0.0.0.0"
        || h == "::1"
        || h == "::"
        || h.ends_with(".local")
        || h.ends_with(".internal")
        || h.ends_with(".localhost")
    {
        return true;
    }
    if let Ok(ip) = h.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                let o = v4.octets();
                v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_unspecified()
                    || v4.is_broadcast()
                    || v4.is_multicast()
                    || (o[0] == 100 && (64..=127).contains(&o[1]))
            }
            std::net::IpAddr::V6(v6) => {
                let s = v6.segments();
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || (s[0] & 0xfe00) == 0xfc00
                    || (s[0] & 0xffc0) == 0xfe80
            }
        };
    }
    false
}

/// Validates that `raw` is a public `http`/`https` URL without credentials or local/private hosts.
pub fn validate_public_url(raw: &str) -> Result<reqwest::Url> {
    let trimmed = raw.trim();
    let parsed = reqwest::Url::parse(trimmed).context("Enter a valid http:// or https:// URL")?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!("Only http:// and https:// URLs can be read");
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("URLs with embedded credentials are not allowed");
    }
    let host = parsed.host_str().unwrap_or("");
    if is_private_or_local_host(host) {
        bail!("Private or local network URLs cannot be read by read_url");
    }
    Ok(parsed)
}

/// Converts HTML into bounded readable plain text (stripping scripts, styles, and tags).
pub fn html_to_bounded_text(html: &str, max_chars: usize) -> String {
    let no_scripts =
        Regex::new(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</(script|style|noscript|svg)>")
            .unwrap()
            .replace_all(html, " ");
    let no_tags = Regex::new(r"(?s)<[^>]+>")
        .unwrap()
        .replace_all(&no_scripts, " ");
    let decoded = decode_basic_entities(&no_tags);
    let collapsed = Regex::new(r"[ \t\r\n]+")
        .unwrap()
        .replace_all(&decoded, " ");
    let clean = collapsed.trim();
    if clean.chars().count() <= max_chars {
        clean.to_string()
    } else {
        let mut out: String = clean.chars().take(max_chars).collect();
        out.push_str("\n\n[Page content truncated.]");
        out
    }
}

/// Fetches a public web page (validating every redirect hop, 512 KB cap) and returns readable text.
pub async fn read_url(url: &str) -> Result<String> {
    read_url_with_client(read_url_http_client()?, url).await
}

pub async fn read_url_with_client(client: &reqwest::Client, url: &str) -> Result<String> {
    let mut current = validate_public_url(url)?;
    let mut resp = None;

    for _hop in 0..=MAX_REDIRECTS {
        let r = client
            .get(current.clone())
            .header("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8")
            .send()
            .await
            .context("Could not reach that web page")?;
        if r.status().is_redirection() {
            let loc = r
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .context("Redirect response missing Location header")?;
            let next = current
                .join(loc)
                .context("Redirect Location is not a valid URL")?;
            current = validate_public_url(next.as_str())
                .context("Redirect target blocked (private or invalid URL)")?;
            continue;
        }
        resp = Some(r);
        break;
    }

    let mut resp = resp.context("Too many redirects while reading web page")?;
    if !resp.status().is_success() {
        bail!("Web page returned HTTP {}", resp.status());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .context("Failed while reading web page")?
    {
        let remaining = MAX_PAGE_BYTES.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if bytes.len() >= MAX_PAGE_BYTES {
            break;
        }
    }
    let raw_text = String::from_utf8_lossy(&bytes);
    let body = html_to_bounded_text(&raw_text, MAX_RESULT_CHARS);
    if body.is_empty() {
        bail!("That page contained no readable text.");
    }
    Ok(format!("Content from {}:\n\n{}", current, body))
}

/// Search the public web using the default zero-config DuckDuckGo provider.
pub async fn web_search(query: &str) -> Result<String> {
    web_search_with_config(&WebSearchConfig::default(), query).await
}

/// Search the public web using the configured provider (`duckduckgo`, `brave`, `tavily`, `searxng`).
pub async fn web_search_with_config(config: &WebSearchConfig, query: &str) -> Result<String> {
    let client = search_http_client()?;
    let query = query.trim();
    if query.is_empty() {
        bail!("Search query must not be empty");
    }
    if query.chars().count() > MAX_QUERY_CHARS {
        bail!("Search query is too long (max {MAX_QUERY_CHARS} characters)");
    }

    let provider = config.provider.trim().to_ascii_lowercase();
    let body = match provider.as_str() {
        "brave" => {
            let key = config
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .context("Brave Search API key is not configured in Settings")?;
            fetch_brave_results(client, key, query).await?
        }
        "tavily" => {
            let key = config
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .context("Tavily API key is not configured in Settings")?;
            fetch_tavily_results(client, key, query).await?
        }
        "searxng" => {
            let base = config
                .searxng_url
                .as_deref()
                .map(str::trim)
                .filter(|u| !u.is_empty())
                .context("SearXNG URL is not configured in Settings")?;
            fetch_searxng_results(client, base, query).await?
        }
        _ => return web_search_with_client(client, query).await,
    };

    Ok(bound_search_output(query, body))
}

fn bound_search_output(query: &str, body: String) -> String {
    let mut out = format!("Web search results for {query:?}:\n\n{body}");
    if out.chars().count() > MAX_RESULT_CHARS {
        out = out.chars().take(MAX_RESULT_CHARS).collect::<String>();
        out.push_str("\n\n[Search results truncated.]");
    }
    out
}

pub async fn web_search_with_client(client: &reqwest::Client, query: &str) -> Result<String> {
    let query = query.trim();
    if query.is_empty() {
        bail!("Search query must not be empty");
    }
    if query.chars().count() > MAX_QUERY_CHARS {
        bail!("Search query is too long (max {MAX_QUERY_CHARS} characters)");
    }

    let mut sections = Vec::new();
    if let Ok(text) = fetch_instant_answer(client, query).await {
        if !text.trim().is_empty() {
            sections.push(text);
        }
    }

    let mut organic_ok = false;
    match fetch_organic_results(client, query).await {
        Ok(text) if !text.trim().is_empty() => {
            sections.push(text);
            organic_ok = true;
        }
        _ => {}
    }

    // Automatic fallback to DuckDuckGo Lite if the HTML endpoint returned empty or bot-challenged.
    if !organic_ok {
        match fetch_ddg_lite_results(client, query).await {
            Ok(text) if !text.trim().is_empty() => {
                sections.push(text);
                organic_ok = true;
            }
            Err(err) if sections.is_empty() => return Err(err),
            _ => {}
        }
    }

    if sections.is_empty() && !organic_ok {
        bail!("No search results found for that query.");
    }

    Ok(bound_search_output(query, sections.join("\n\n")))
}

// ---------------------------------------------------------------------------
// Pro providers: Brave Search, Tavily, SearXNG
// ---------------------------------------------------------------------------

async fn fetch_brave_results(
    client: &reqwest::Client,
    api_key: &str,
    query: &str,
) -> Result<String> {
    let resp = client
        .get("https://api.search.brave.com/res/v1/web/search")
        .header("Accept", "application/json")
        .header("X-Subscription-Token", api_key)
        .query(&[("q", query), ("count", "6")])
        .send()
        .await
        .context("Could not reach Brave Search API")?;
    if !resp.status().is_success() {
        bail!("Brave Search API returned HTTP {}", resp.status());
    }
    let val: Value = resp
        .json()
        .await
        .context("Brave Search API returned invalid JSON")?;
    let formatted = format_brave_json(&val);
    if formatted.is_empty() {
        bail!("Brave Search returned no results for that query.");
    }
    Ok(formatted)
}

pub fn format_brave_json(value: &Value) -> String {
    let results = value
        .pointer("/web/results")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut lines = Vec::new();
    for item in results.iter().take(MAX_ORGANIC) {
        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        let desc = item
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut block = format!("{}. {title}", lines.len() + 1);
        if !url.is_empty() {
            block.push_str(&format!("\n   {url}"));
        }
        if !desc.is_empty() {
            block.push_str(&format!("\n   {}", decode_basic_entities(desc)));
        }
        lines.push(block);
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("Top results (Brave):\n{}", lines.join("\n"))
    }
}

async fn fetch_tavily_results(
    client: &reqwest::Client,
    api_key: &str,
    query: &str,
) -> Result<String> {
    let resp = client
        .post("https://api.tavily.com/search")
        .json(&json!({
            "api_key": api_key,
            "query": query,
            "max_results": MAX_ORGANIC,
            "include_answer": true,
            "search_depth": "basic"
        }))
        .send()
        .await
        .context("Could not reach Tavily Search API")?;
    if !resp.status().is_success() {
        bail!("Tavily API returned HTTP {}", resp.status());
    }
    let val: Value = resp
        .json()
        .await
        .context("Tavily API returned invalid JSON")?;
    let formatted = format_tavily_json(&val);
    if formatted.is_empty() {
        bail!("Tavily returned no results for that query.");
    }
    Ok(formatted)
}

pub fn format_tavily_json(value: &Value) -> String {
    let mut sections = Vec::new();
    if let Some(answer) = value.get("answer").and_then(|v| v.as_str()) {
        let a = answer.trim();
        if !a.is_empty() {
            sections.push(format!("Summary: {a}"));
        }
    }
    let results = value
        .get("results")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut lines = Vec::new();
    for item in results.iter().take(MAX_ORGANIC) {
        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        let content = item
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut block = format!("{}. {title}", lines.len() + 1);
        if !url.is_empty() {
            block.push_str(&format!("\n   {url}"));
        }
        if !content.is_empty() {
            block.push_str(&format!("\n   {content}"));
        }
        lines.push(block);
    }
    if !lines.is_empty() {
        sections.push(format!("Top results (Tavily):\n{}", lines.join("\n")));
    }
    sections.join("\n\n")
}

async fn fetch_searxng_results(
    client: &reqwest::Client,
    base_url: &str,
    query: &str,
) -> Result<String> {
    let base = reqwest::Url::parse(base_url.trim())
        .context("Invalid SearXNG URL (expected http:// or https://)")?;
    if !matches!(base.scheme(), "http" | "https") {
        bail!("SearXNG URL must use http:// or https://");
    }
    let endpoint = format!("{}/search", base.as_str().trim_end_matches('/'));
    let resp = client
        .get(&endpoint)
        .query(&[("q", query), ("format", "json")])
        .send()
        .await
        .context("Could not reach SearXNG instance")?;
    if !resp.status().is_success() {
        bail!("SearXNG returned HTTP {}", resp.status());
    }
    let val: Value = resp
        .json()
        .await
        .context("SearXNG returned invalid JSON (ensure format=json is enabled in settings.yml)")?;
    let formatted = format_searxng_json(&val);
    if formatted.is_empty() {
        bail!("SearXNG returned no results for that query.");
    }
    Ok(formatted)
}

pub fn format_searxng_json(value: &Value) -> String {
    let results = value
        .get("results")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut lines = Vec::new();
    for item in results.iter().take(MAX_ORGANIC) {
        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        let content = item
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut block = format!("{}. {title}", lines.len() + 1);
        if !url.is_empty() {
            block.push_str(&format!("\n   {url}"));
        }
        if !content.is_empty() {
            block.push_str(&format!("\n   {}", decode_basic_entities(content)));
        }
        lines.push(block);
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("Top results (SearXNG):\n{}", lines.join("\n"))
    }
}

// ---------------------------------------------------------------------------
// Zero-config DuckDuckGo (Instant Answer + HTML + Lite fallback)
// ---------------------------------------------------------------------------

async fn fetch_instant_answer(client: &reqwest::Client, query: &str) -> Result<String> {
    let resp = client
        .get("https://api.duckduckgo.com/")
        .query(&[
            ("q", query),
            ("format", "json"),
            ("no_html", "1"),
            ("skip_disambig", "1"),
        ])
        .send()
        .await
        .context("Could not reach the search service")?;
    if !resp.status().is_success() {
        bail!("Search service returned HTTP {}", resp.status());
    }
    let value: Value = resp
        .json()
        .await
        .context("Search service returned invalid JSON")?;
    Ok(format_instant_answer(&value))
}

/// Formats a DuckDuckGo Instant Answer JSON payload into readable tool output.
pub fn format_instant_answer(value: &Value) -> String {
    let mut lines = Vec::new();
    let heading = value
        .get("Heading")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let abstract_text = value
        .get("AbstractText")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let abstract_url = value
        .get("AbstractURL")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let answer = value
        .get("Answer")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let definition = value
        .get("Definition")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    if !heading.is_empty() && !abstract_text.is_empty() {
        lines.push(format!("Summary ({heading}): {abstract_text}"));
        if !abstract_url.is_empty() {
            lines.push(format!("Source: {abstract_url}"));
        }
    } else if !abstract_text.is_empty() {
        lines.push(format!("Summary: {abstract_text}"));
        if !abstract_url.is_empty() {
            lines.push(format!("Source: {abstract_url}"));
        }
    }
    if !answer.is_empty() {
        lines.push(format!("Direct answer: {answer}"));
    }
    if !definition.is_empty() {
        lines.push(format!("Definition: {definition}"));
    }

    if let Some(topics) = value.get("RelatedTopics").and_then(|v| v.as_array()) {
        let mut related = Vec::new();
        collect_related_topics(topics, &mut related, 5);
        if !related.is_empty() {
            lines.push("Related:".to_string());
            lines.extend(related);
        }
    }

    lines.join("\n")
}

fn collect_related_topics(topics: &[Value], out: &mut Vec<String>, limit: usize) {
    for topic in topics {
        if out.len() >= limit {
            return;
        }
        if let Some(nested) = topic.get("Topics").and_then(|v| v.as_array()) {
            collect_related_topics(nested, out, limit);
            continue;
        }
        let text = topic
            .get("Text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let url = topic
            .get("FirstURL")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if text.is_empty() {
            continue;
        }
        if url.is_empty() {
            out.push(format!("- {text}"));
        } else {
            out.push(format!("- {text} ({url})"));
        }
    }
}

async fn fetch_organic_results(client: &reqwest::Client, query: &str) -> Result<String> {
    let resp = client
        .get("https://html.duckduckgo.com/html/")
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Accept-Language", "fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7")
        .query(&[("q", query)])
        .send()
        .await
        .context("Could not reach organic search results")?;
    if !resp.status().is_success() {
        bail!("Organic search returned HTTP {}", resp.status());
    }
    let html = resp
        .text()
        .await
        .context("Could not read organic search HTML")?;
    Ok(format_organic_html(&html))
}

async fn fetch_ddg_lite_results(client: &reqwest::Client, query: &str) -> Result<String> {
    let resp = client
        .get("https://lite.duckduckgo.com/lite/")
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Accept-Language", "fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7")
        .query(&[("q", query)])
        .send()
        .await
        .context("Could not reach DuckDuckGo Lite")?;
    if !resp.status().is_success() {
        bail!("DuckDuckGo Lite returned HTTP {}", resp.status());
    }
    let html = resp
        .text()
        .await
        .context("Could not read DuckDuckGo Lite HTML")?;
    Ok(format_ddg_lite_html(&html))
}

/// Extracts organic result titles/URLs/snippets from DuckDuckGo HTML.
pub fn format_organic_html(html: &str) -> String {
    let link_re =
        Regex::new(r#"(?s)class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).expect("link re");
    let snippet_re =
        Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</(?:a|td|div)>"#).expect("snippet re");
    let tag_re = Regex::new(r"<[^>]+>").expect("tag strip regex");
    let links: Vec<_> = link_re.captures_iter(html).take(MAX_ORGANIC).collect();
    let snippets: Vec<_> = snippet_re.captures_iter(html).take(MAX_ORGANIC).collect();
    let mut lines = Vec::new();
    for (i, caps) in links.iter().enumerate() {
        let href = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let title = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let snippet = snippets
            .get(i)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str())
            .unwrap_or("");
        let title = decode_basic_entities(tag_re.replace_all(title, "").trim());
        let snippet = decode_basic_entities(tag_re.replace_all(snippet, "").trim());
        let url = unwrap_duckduckgo_redirect(href);
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut block = format!("{}. {title}", lines.len() + 1);
        if !url.is_empty() {
            block.push_str(&format!("\n   {url}"));
        }
        if !snippet.is_empty() {
            block.push_str(&format!("\n   {snippet}"));
        }
        lines.push(block);
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("Top results:\n{}", lines.join("\n"))
    }
}

/// Extracts organic result titles/URLs/snippets from DuckDuckGo Lite HTML.
pub fn format_ddg_lite_html(html: &str) -> String {
    let link_re = Regex::new(
        r#"(?is)<a[^>]*class=['"][^'"]*result-link[^'"]*['"][^>]*href=['"]([^'"]+)['"][^>]*>(.*?)</a>|<a[^>]*href=['"]([^'"]+)['"][^>]*class=['"][^'"]*result-link[^'"]*['"][^>]*>(.*?)</a>"#,
    )
    .expect("lite link re");
    let snippet_re =
        Regex::new(r#"(?is)class=['"][^'"]*result-snippet[^'"]*['"][^>]*>(.*?)</td>"#)
            .expect("lite snippet re");
    let tag_re = Regex::new(r"<[^>]+>").expect("tag strip regex");
    let links: Vec<_> = link_re.captures_iter(html).take(MAX_ORGANIC).collect();
    let snippets: Vec<_> = snippet_re.captures_iter(html).take(MAX_ORGANIC).collect();
    let mut lines = Vec::new();
    for (i, caps) in links.iter().enumerate() {
        let (href, title) = if caps.get(1).is_some() {
            (
                caps.get(1).map(|m| m.as_str()).unwrap_or(""),
                caps.get(2).map(|m| m.as_str()).unwrap_or(""),
            )
        } else {
            (
                caps.get(3).map(|m| m.as_str()).unwrap_or(""),
                caps.get(4).map(|m| m.as_str()).unwrap_or(""),
            )
        };
        let snippet = snippets
            .get(i)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str())
            .unwrap_or("");
        let title = decode_basic_entities(tag_re.replace_all(title, "").trim());
        let snippet = decode_basic_entities(tag_re.replace_all(snippet, "").trim());
        let url = unwrap_duckduckgo_redirect(href);
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut block = format!("{}. {title}", lines.len() + 1);
        if !url.is_empty() {
            block.push_str(&format!("\n   {url}"));
        }
        if !snippet.is_empty() {
            block.push_str(&format!("\n   {snippet}"));
        }
        lines.push(block);
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("Top results:\n{}", lines.join("\n"))
    }
}

fn unwrap_duckduckgo_redirect(href: &str) -> String {
    let href = html_unescape_attr(href);
    if let Some(idx) = href.find("uddg=") {
        let encoded = &href[idx + 5..];
        let end = encoded.find('&').unwrap_or(encoded.len());
        return urlencoding_decode(&encoded[..end]);
    }
    if href.starts_with("http://") || href.starts_with("https://") {
        href
    } else {
        String::new()
    }
}

fn html_unescape_attr(value: &str) -> String {
    decode_basic_entities(value)
}

fn decode_basic_entities(value: &str) -> String {
    value
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn urlencoding_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let h = from_hex(bytes[i + 1]);
                let l = from_hex(bytes[i + 2]);
                if let (Some(h), Some(l)) = (h, l) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn from_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_instant_answer_summary_and_related() {
        let value = json!({
            "Heading": "Helsinki",
            "AbstractText": "Capital of Finland.",
            "AbstractURL": "https://en.wikipedia.org/wiki/Helsinki",
            "Answer": "",
            "Definition": "",
            "RelatedTopics": [
                {"Text": "Espoo is nearby", "FirstURL": "https://example.com/espoo"},
                {"Topics": [{"Text": "Vantaa", "FirstURL": "https://example.com/vantaa"}]}
            ]
        });
        let text = format_instant_answer(&value);
        assert!(text.contains("Capital of Finland"));
        assert!(text.contains("https://en.wikipedia.org/wiki/Helsinki"));
        assert!(text.contains("Espoo is nearby"));
        assert!(text.contains("Vantaa"));
    }

    #[test]
    fn formats_organic_html_results() {
        let html = r#"
            <div class="result">
              <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fone">Example One</a>
              <a class="result__snippet">First snippet about one.</a>
            </div>
            <div class="result">
              <a class="result__a" href="https://example.com/two">Example Two</a>
              <a class="result__snippet">Second snippet.</a>
            </div>
        "#;
        let text = format_organic_html(html);
        assert!(text.contains("Example One"));
        assert!(text.contains("https://example.com/one"));
        assert!(text.contains("First snippet about one."));
        assert!(text.contains("Example Two"));
    }

    #[test]
    fn formats_ddg_lite_and_pro_provider_payloads() {
        let lite = r#"
            <tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F" class='result-link'>Rust Programming Language</a></td></tr>
            <tr><td class='result-snippet'>Fast &amp; reliable systems language.</td></tr>
        "#;
        let lite_text = format_ddg_lite_html(lite);
        assert!(lite_text.contains("Rust Programming Language"));
        assert!(lite_text.contains("https://rust-lang.org/"));
        assert!(lite_text.contains("Fast & reliable"));

        let brave = format_brave_json(&json!({
            "web": { "results": [{ "title": "Velox", "url": "https://velox.dev", "description": "Local AI" }] }
        }));
        assert!(brave.contains("Velox") && brave.contains("https://velox.dev"));

        let tavily = format_tavily_json(&json!({
            "answer": "Paris is the capital.",
            "results": [{ "title": "Paris", "url": "https://fr.wikipedia.org/wiki/Paris", "content": "Capital of France." }]
        }));
        assert!(tavily.contains("Paris is the capital.") && tavily.contains("https://fr.wikipedia.org/wiki/Paris"));

        let searx = format_searxng_json(&json!({
            "results": [{ "title": "MLX", "url": "https://ml-explore.github.io/mlx/", "content": "Apple Silicon ML" }]
        }));
        assert!(searx.contains("MLX") && searx.contains("Apple Silicon ML"));

        let ymd = current_utc_date_ymd();
        assert_eq!(ymd.len(), 10);
        assert!(ymd.starts_with("202"));
    }

    #[test]
    fn rejects_empty_query() {
        let err = futures_executor_block_on(web_search("   ")).unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    #[test]
    fn read_url_blocks_private_hosts_credentials_and_cleans_html() {
        assert!(validate_public_url("https://example.com/docs").is_ok());
        for bad in [
            "file:///etc/passwd",
            "http://127.0.0.1:8080/health",
            "http://localhost/admin",
            "http://10.0.0.1/internal",
            "http://172.16.0.5/secret",
            "http://192.168.1.1/router",
            "http://169.254.169.254/latest/meta-data",
            "http://100.64.0.1/ts",
            "http://[::1]/meta",
            "http://user:pass@example.com/",
            "http://mybox.local/status",
        ] {
            assert!(validate_public_url(bad).is_err(), "expected reject: {bad}");
        }
        let clean = html_to_bounded_text(
            "<html><head><style>body{color:red}</style><script>alert(1)</script></head><body><h1>Hello &amp; Welcome</h1><p>Local AI</p></body></html>",
            200,
        );
        assert!(clean.contains("Hello & Welcome"));
        assert!(clean.contains("Local AI"));
        assert!(!clean.contains("alert(1)"));
        assert!(!clean.contains("color:red"));
    }

    #[tokio::test]
    #[ignore = "hits the live DuckDuckGo network; run with --ignored when online"]
    async fn live_web_search_returns_bounded_text() {
        let out = web_search("Helsinki")
            .await
            .expect("live search should succeed");
        assert!(out.contains("Helsinki") || out.contains("helsinki"));
        assert!(out.chars().count() <= MAX_RESULT_CHARS + 40);
        assert!(!out.trim().is_empty());
    }

    fn futures_executor_block_on<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(fut)
    }
}
