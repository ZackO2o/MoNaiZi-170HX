//! MoNaiZi v13.4 — Parallel `<tool_call>` & DeepSeek DSML Streaming Parser + Recursive JSON Repair.
use serde_json::{json, Map, Value};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// Tool Call Parsing (Parallel Multi-Block + DSML Fallback + Recursive Repair)
// ============================================================================
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_obj: Value,
    pub arguments_str: String,
}

fn strip_code_fences(s: &str) -> &str {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let body = if let Some(nl) = rest.find('\n') {
            &rest[nl + 1..]
        } else {
            rest
        };
        body.trim().strip_suffix("```").unwrap_or(body).trim()
    } else {
        t
    }
}

/// Escape raw unescaped control chars (`\n`, `\r`, `\t`) inside JSON string literals
/// so multiline shell commands inside `<tool_call>` JSON still parse cleanly.
fn escape_raw_controls_in_json_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    let mut in_str = false;
    let mut esc = false;
    for ch in s.chars() {
        if in_str {
            if esc {
                out.push(ch);
                esc = false;
            } else if ch == '\\' {
                out.push(ch);
                esc = true;
            } else if ch == '"' {
                out.push(ch);
                in_str = false;
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else if ch == '\t' {
                out.push_str("\\t");
            } else if (ch as u32) < 0x20 {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            } else {
                out.push(ch);
            }
        } else {
            if ch == '"' {
                in_str = true;
            }
            out.push(ch);
        }
    }
    out
}

/// Strict JSON parse with automatic fallback for code fences & raw control chars inside strings.
fn parse_json_relaxed(s: &str) -> Option<Value> {
    let t = strip_code_fences(s);
    if t.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return Some(v);
    }
    let repaired = escape_raw_controls_in_json_strings(t);
    serde_json::from_str::<Value>(&repaired).ok()
}

/// Deterministic JSON repair & recursive wrapper unwrapping for DeepSeek tool arguments:
/// - Parses stringified JSON arguments (including raw-newline shell commands)
/// - Safely unwraps accidental single-key wrappers like `{"arguments": {...}}`,
///   `{"arguments": "{\"command\":...}"}`, `{"parameters": {...}}`, `{"input": {...}}`
///   ONLY when the sole wrapped value is a JSON Object (or string parsing to a JSON Object),
///   so legitimate string parameters like `{"input": "hello"}` are NEVER corrupted!
/// - Strips top-level null keys (fixes strict Pydantic/Zod optional field errors)
/// - Guarantees a valid JSON object output
pub fn sanitize_tool_arguments(raw: Option<&Value>) -> (Value, String) {
    let mut val = match raw {
        Some(Value::String(s)) => parse_json_relaxed(s).unwrap_or_else(|| json!({})),
        Some(other) => other.clone(),
        None => json!({}),
    };

    // Safely unwrap up to 4 levels of accidental `{"arguments": ...}` / `{"parameters": ...}` / `{"input": ...}`
    for _ in 0..4 {
        let unwrapped = if let Value::Object(ref map) = val {
            if map.len() == 1 {
                let mut next_val: Option<Value> = None;
                for wrapper_key in ["arguments", "parameters", "input"] {
                    if let Some(inner) = map.get(wrapper_key) {
                        match inner {
                            Value::Object(_) => {
                                next_val = Some(inner.clone());
                            }
                            Value::String(s) => {
                                if let Some(parsed @ Value::Object(_)) = parse_json_relaxed(s) {
                                    next_val = Some(parsed);
                                }
                            }
                            _ => {}
                        }
                        break;
                    }
                }
                next_val
            } else {
                None
            }
        } else {
            None
        };
        if let Some(next_v) = unwrapped {
            val = next_v;
        } else {
            break;
        }
    }

    if let Value::Object(ref mut map) = val {
        let null_keys: Vec<String> = map
            .iter()
            .filter(|(_, v)| v.is_null())
            .map(|(k, _)| k.clone())
            .collect();
        for k in null_keys {
            map.remove(&k);
        }
    } else {
        val = json!({});
    }
    let s = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
    (val, s)
}

fn push_parsed_call(v: &Value, id_prefix: &str, out: &mut Vec<ParsedToolCall>) {
    if let Some(arr) = v.as_array() {
        for item in arr {
            push_parsed_call(item, id_prefix, out);
        }
        return;
    }
    let target = v.get("function").unwrap_or(v);
    let Some(name) = target.get("name").and_then(|x| x.as_str()) else {
        return;
    };
    let explicit_args = target
        .get("arguments")
        .or_else(|| target.get("parameters"))
        .or_else(|| target.get("input"));
    let flat_fallback: Option<Value> = if explicit_args.is_none() {
        target.as_object().and_then(|map| {
            let mut rest = Map::new();
            for (k, val) in map {
                if !matches!(k.as_str(), "name" | "type" | "id" | "function") {
                    rest.insert(k.clone(), val.clone());
                }
            }
            if rest.is_empty() {
                None
            } else {
                Some(Value::Object(rest))
            }
        })
    } else {
        None
    };
    let raw_args = explicit_args.or(flat_fallback.as_ref());
    let (arguments_obj, arguments_str) = sanitize_tool_arguments(raw_args);
    let idx = out.len();
    out.push(ParsedToolCall {
        id: format!("{}_{}", id_prefix, idx),
        name: name.to_string(),
        arguments_obj,
        arguments_str,
    });
}

fn is_tool_ident(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty()
        && t.len() <= 128
        && t.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b':')
}

/// Find the byte span `(open_brace, close_brace_exclusive)` of a balanced JSON object `{...}`
/// starting at the beginning of `s` (ignoring leading whitespace and optional ```json fence).
/// Returns `(obj_start, obj_end, total_consumed_end)` where `total_consumed_end` includes any closing ``` fence.
fn extract_leading_json_obj(s: &str) -> Option<(usize, usize, usize)> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut fenced = false;
    if s[i..].starts_with("```") {
        fenced = true;
        i += 3;
        while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'{' {
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
    }
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    let start = i;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let obj_end = i + 1;
                        let mut total_end = obj_end;
                        if fenced {
                            let mut j = obj_end;
                            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                                j += 1;
                            }
                            if s[j..].starts_with("```") {
                                total_end = j + 3;
                            }
                        }
                        return Some((start, obj_end, total_end));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Find the next DSML tag matching `<｜DSML｜\s*<kw>`, `<|DSML|\s*<kw>`, or `<dsml:\s*<kw>` (open or close).
/// Returns `(tag_start, after_kw_pos)`.
fn find_dsml_tag(s: &str, from: usize, is_close: bool, kw: &str) -> Option<(usize, usize)> {
    let prefixes: [&str; 3] = if is_close {
        ["</｜DSML｜", "</|DSML|", "</dsml:"]
    } else {
        ["<｜DSML｜", "<|DSML|", "<dsml:"]
    };
    let mut search_from = from;
    while search_from < s.len() {
        let mut best: Option<(usize, usize)> = None;
        for p in prefixes {
            if let Some(rel) = s[search_from..].find(p) {
                let abs = search_from + rel;
                if best.map(|(b, _)| abs < b).unwrap_or(true) {
                    best = Some((abs, abs + p.len()));
                }
            }
        }
        let (tag_start, after_p) = best?;
        let rest = &s[after_p..];
        let trimmed = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
        let ws = rest.len() - trimmed.len();
        if let Some(after_kw_str) = trimmed.strip_prefix(kw) {
            let ok_boundary = after_kw_str
                .chars()
                .next()
                .map(|c| c.is_ascii_whitespace() || c == '>' || c == '/')
                .unwrap_or(true);
            if ok_boundary {
                return Some((tag_start, after_p + ws + kw.len()));
            }
        }
        search_from = after_p;
    }
    None
}

/// Find the next `<parameter ...>` or `</parameter>` tag (either DSML-prefixed OR bare XML).
fn find_param_tag(s: &str, from: usize, is_close: bool) -> Option<(usize, usize)> {
    let dsml = find_dsml_tag(s, from, is_close, "parameter");
    let bare_prefix = if is_close { "</parameter" } else { "<parameter" };
    let mut bare: Option<(usize, usize)> = None;
    let mut cur = from;
    while cur < s.len() {
        let Some(rel) = s[cur..].find(bare_prefix) else { break };
        let abs = cur + rel;
        let after = abs + bare_prefix.len();
        let ok_boundary = s[after..]
            .chars()
            .next()
            .map(|c| c.is_ascii_whitespace() || c == '>' || c == '/')
            .unwrap_or(true);
        if ok_boundary {
            bare = Some((abs, after));
            break;
        }
        cur = after;
    }
    match (dsml, bare) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Extract attribute value like `name="pwsh"` or `name='pwsh'` (tolerating spaces around `=`).
fn extract_xml_attr<'a>(header: &'a str, attr: &str) -> Option<&'a str> {
    let mut search = 0usize;
    while let Some(rel) = header[search..].find(attr) {
        let pos = search + rel;
        let before_ok = pos == 0
            || header[..pos]
                .chars()
                .next_back()
                .map(|c| c.is_ascii_whitespace())
                .unwrap_or(true);
        let after_attr = pos + attr.len();
        if before_ok {
            let rest = header[after_attr..].trim_start_matches(|c: char| c.is_ascii_whitespace());
            if let Some(after_eq) = rest.strip_prefix('=') {
                let after_eq = after_eq.trim_start_matches(|c: char| c.is_ascii_whitespace());
                if let Some(q) = after_eq.chars().next().filter(|&c| c == '"' || c == '\'') {
                    let vstart = &after_eq[1..];
                    if let Some(vend) = vstart.find(q) {
                        return Some(&vstart[..vend]);
                    }
                }
            }
        }
        search = after_attr;
    }
    None
}

/// Extract ALL parallel `<tool_call>...</tool_call>` blocks (including `<tool_call>name</tool_call>{...}`,
/// double-wrapped `{"arguments": "..."}`, and multiline commands) AND all DeepSeek DSML variants
/// (`<｜DSML｜invoke>`, `<｜DSML｜ invoke>`, `<|DSML| invoke>`, `<dsml:invoke>`, bare `<parameter>`, etc.).
pub fn parse_all_tool_calls(text: &str, req_seq: u64) -> (String, Vec<ParsedToolCall>) {
    let id_prefix = format!("call_mz_{}_{}", now_unix(), req_seq);
    let mut calls: Vec<ParsedToolCall> = Vec::new();
    let mut clean_parts: Vec<&str> = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find("<tool_call>") {
        let abs_start = cursor + rel_start;
        if abs_start > cursor {
            clean_parts.push(&text[cursor..abs_start]);
        }
        let body_start = abs_start + "<tool_call>".len();
        if let Some(rel_end) = text[body_start..].find("</tool_call>") {
            let abs_end = body_start + rel_end;
            let after_close = abs_end + "</tool_call>".len();
            let inner = strip_code_fences(&text[body_start..abs_end]);
            if let Some(v) = parse_json_relaxed(inner) {
                push_parsed_call(&v, &id_prefix, &mut calls);
                cursor = after_close;
            } else if is_tool_ident(inner) {
                // Variant A (observed under thinking=true + long-context multi-tools):
                //   <tool_call>pwsh</tool_call>\n{"description":"...","command":"..."}
                //   <tool_call>pwsh</tool_call>\n{"arguments":"{\"description\":\"...\",\"command\":\"...\"}"}
                //   <tool_call>terminal</tool_call>\n{"arguments":{"command":"...","timeout":120}}
                if let Some((j_s, j_e, consumed)) = extract_leading_json_obj(&text[after_close..]) {
                    let json_slice = &text[after_close + j_s..after_close + j_e];
                    if let Some(v) = parse_json_relaxed(json_slice) {
                        if v.get("name").is_some()
                            && (v.get("arguments").is_some()
                                || v.get("parameters").is_some()
                                || v.get("input").is_some())
                        {
                            push_parsed_call(&v, &id_prefix, &mut calls);
                        } else {
                            let (arguments_obj, arguments_str) = sanitize_tool_arguments(Some(&v));
                            let idx = calls.len();
                            calls.push(ParsedToolCall {
                                id: format!("{}_{}", id_prefix, idx),
                                name: inner.trim().to_string(),
                                arguments_obj,
                                arguments_str,
                            });
                        }
                        cursor = after_close + consumed;
                    } else {
                        clean_parts.push(&text[abs_start..after_close]);
                        cursor = after_close;
                    }
                } else {
                    // Tool with empty arguments: <tool_call>get_time</tool_call>
                    let (arguments_obj, arguments_str) = sanitize_tool_arguments(None);
                    let idx = calls.len();
                    calls.push(ParsedToolCall {
                        id: format!("{}_{}", id_prefix, idx),
                        name: inner.trim().to_string(),
                        arguments_obj,
                        arguments_str,
                    });
                    cursor = after_close;
                }
            } else if let Some(brace_pos) = inner.find('{') {
                // Variant A2: <tool_call>pwsh\n{"command":"..."}</tool_call>
                let maybe_name = inner[..brace_pos].trim();
                let maybe_json = inner[brace_pos..].trim();
                if is_tool_ident(maybe_name) {
                    if let Some(v) = parse_json_relaxed(maybe_json) {
                        let (arguments_obj, arguments_str) = sanitize_tool_arguments(Some(&v));
                        let idx = calls.len();
                        calls.push(ParsedToolCall {
                            id: format!("{}_{}", id_prefix, idx),
                            name: maybe_name.to_string(),
                            arguments_obj,
                            arguments_str,
                        });
                        cursor = after_close;
                        continue;
                    }
                }
                clean_parts.push(&text[abs_start..after_close]);
                cursor = after_close;
            } else {
                clean_parts.push(&text[abs_start..after_close]);
                cursor = after_close;
            }
        } else {
            // Unclosed tag (e.g. hit max_tokens right at closing brace): try best-effort JSON parse
            let inner = strip_code_fences(&text[body_start..]);
            if let Some(v) = parse_json_relaxed(inner) {
                push_parsed_call(&v, &id_prefix, &mut calls);
                cursor = text.len();
            } else if let Some(brace_pos) = inner.find('{') {
                let maybe_name = inner[..brace_pos].trim();
                let maybe_json = inner[brace_pos..].trim();
                if is_tool_ident(maybe_name) {
                    if let Some(v) = parse_json_relaxed(maybe_json) {
                        let (arguments_obj, arguments_str) = sanitize_tool_arguments(Some(&v));
                        let idx = calls.len();
                        calls.push(ParsedToolCall {
                            id: format!("{}_{}", id_prefix, idx),
                            name: maybe_name.to_string(),
                            arguments_obj,
                            arguments_str,
                        });
                        cursor = text.len();
                        break;
                    }
                }
                clean_parts.push(&text[abs_start..]);
                cursor = text.len();
            } else {
                clean_parts.push(&text[abs_start..]);
                cursor = text.len();
            }
            break;
        }
    }

    if cursor < text.len() {
        clean_parts.push(&text[cursor..]);
    }

    // Fallback: DeepSeek native DSML (handles `<｜DSML｜invoke>`, `<｜DSML｜ invoke>`, `<|DSML| invoke>`,
    // `<dsml:invoke>`, bare `<parameter>`, JSON-body invoke, `string="true"`, & unclosed truncation!)
    if calls.is_empty()
        && (text.contains("<｜DSML｜") || text.contains("<|DSML|") || text.contains("<dsml:"))
    {
        let first_idx = [text.find("<｜DSML｜"), text.find("<|DSML|"), text.find("<dsml:")]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(text.len());
        let prefix = text[..first_idx].trim().to_string();
        let mut dsml_cur = first_idx;
        while let Some((_, after_kw)) = find_dsml_tag(text, dsml_cur, false, "invoke") {
            let Some(gt_rel) = text[after_kw..].find('>') else { break };
            let header = &text[after_kw..after_kw + gt_rel];
            let Some(name) = extract_xml_attr(header, "name") else {
                dsml_cur = after_kw + gt_rel + 1;
                continue;
            };
            let inv_body_start = after_kw + gt_rel + 1;
            let (inv_body_end, next_cur) = if let Some((close_s, close_after_kw)) =
                find_dsml_tag(text, inv_body_start, true, "invoke")
            {
                let close_gt = text[close_after_kw..]
                    .find('>')
                    .map(|g| close_after_kw + g + 1)
                    .unwrap_or(text.len());
                (close_s, close_gt)
            } else if let Some((next_inv_s, _)) = find_dsml_tag(text, inv_body_start, false, "invoke") {
                (next_inv_s, next_inv_s)
            } else {
                // Truncated before </｜DSML｜ invoke>: recover all complete parameters up to EOF
                (text.len(), text.len())
            };
            let inv_body = &text[inv_body_start..inv_body_end];
            let mut arg_map = Map::new();
            let mut pcur = 0usize;
            while let Some((_, p_after_kw)) = find_param_tag(inv_body, pcur, false) {
                let Some(pgt_rel) = inv_body[p_after_kw..].find('>') else { break };
                let pheader = &inv_body[p_after_kw..p_after_kw + pgt_rel];
                let Some(pname) = extract_xml_attr(pheader, "name") else {
                    pcur = p_after_kw + pgt_rel + 1;
                    continue;
                };
                let is_str_attr = extract_xml_attr(pheader, "string")
                    .map(|v| v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let val_start = p_after_kw + pgt_rel + 1;
                let (val_end, p_next) = if let Some((pc_s, pc_akw)) =
                    find_param_tag(inv_body, val_start, true)
                {
                    let pc_gt = inv_body[pc_akw..]
                        .find('>')
                        .map(|g| pc_akw + g + 1)
                        .unwrap_or(inv_body.len());
                    (pc_s, pc_gt)
                } else {
                    break;
                };
                let raw_slice = &inv_body[val_start..val_end];
                let parsed_v = if is_str_attr {
                    // Preserve leading indentation/spaces inside string="true" (strip at most one enclosing newline)!
                    let s = raw_slice
                        .strip_prefix("\r\n")
                        .or_else(|| raw_slice.strip_prefix('\n'))
                        .unwrap_or(raw_slice);
                    let s = s
                        .strip_suffix("\r\n")
                        .or_else(|| s.strip_suffix('\n'))
                        .unwrap_or(s);
                    Value::String(s.to_string())
                } else {
                    let raw_val = raw_slice.trim();
                    parse_json_relaxed(raw_val).unwrap_or_else(|| Value::String(raw_val.to_string()))
                };
                if !parsed_v.is_null() {
                    arg_map.insert(pname.to_string(), parsed_v);
                }
                pcur = p_next;
            }
            let raw_dsml_val = if !arg_map.is_empty() {
                Value::Object(arg_map)
            } else if let Some(v) = parse_json_relaxed(inv_body) {
                v
            } else {
                json!({})
            };
            let (arguments_obj, arguments_str) = sanitize_tool_arguments(Some(&raw_dsml_val));
            let idx = calls.len();
            calls.push(ParsedToolCall {
                id: format!("{}_{}", id_prefix, idx),
                name: name.to_string(),
                arguments_obj,
                arguments_str,
            });
            dsml_cur = next_cur;
        }
        if !calls.is_empty() {
            return (prefix, calls);
        }
    }

    if calls.is_empty() {
        return (text.to_string(), calls);
    }
    let cleaned = clean_parts.concat().trim().to_string();
    (cleaned, calls)
}

/// Zero-latency block-level live streaming splitter:
/// - Flushes plain text immediately (holds back <=11 bytes of partial tag prefix)
/// - Streams completed `<tool_call>...</tool_call>` and `<｜DSML｜invoke>...</｜DSML｜invoke>`
///   blocks LIVE mid-stream (zero silent wait until `Done` on parallel or multi-tool calls!)
/// - Bounded silent buffer guard: if `tool_buf` exceeds 2,048 bytes without any JSON/DSML
///   structure (`{`, `invoke`, `parameter`), flushes as plain text so malformed tags never stall!
pub struct StreamToolBuffer {
    has_tools: bool,
    capturing_tool: bool,
    pending: String,
    tool_buf: String,
    emitted_calls: usize,
}

impl StreamToolBuffer {
    const MARKERS: [&'static str; 4] = ["<tool_call>", "<｜DSML｜", "<|DSML|", "<dsml:"];
    const MAX_UNSTRUCTURED_SILENT_BYTES: usize = 2048;

    pub fn new(has_tools: bool) -> Self {
        Self {
            has_tools,
            capturing_tool: false,
            pending: String::new(),
            tool_buf: String::new(),
            emitted_calls: 0,
        }
    }

    fn reindex_calls(&mut self, calls: &mut [ParsedToolCall], req_seq: u64) {
        let prefix = format!("call_mz_{}_{}", now_unix(), req_seq);
        for c in calls.iter_mut() {
            c.id = format!("{}_{}", prefix, self.emitted_calls);
            self.emitted_calls += 1;
        }
    }

    fn drain_live_blocks(&mut self, req_seq: u64, out_text: &mut String, out_calls: &mut Vec<ParsedToolCall>) {
        loop {
            // 1. Complete `<tool_call>...</tool_call>` block
            if let Some(open_rel) = self.tool_buf.find("<tool_call>") {
                let body_s = open_rel + "<tool_call>".len();
                if let Some(close_rel) = self.tool_buf[body_s..].find("</tool_call>") {
                    let close_abs = body_s + close_rel;
                    let after_close = close_abs + "</tool_call>".len();
                    let inner = strip_code_fences(&self.tool_buf[body_s..close_abs]);
                    if is_tool_ident(inner) {
                        // Variant A (`<tool_call>pwsh</tool_call>\n{...}`): wait until balanced `{...}` completes
                        // (or another `<tool_call>` opens, proving it really was a zero-arg tool!)
                        let tail = &self.tool_buf[after_close..];
                        if let Some((_, _, consumed)) = extract_leading_json_obj(tail) {
                            let seg_end = after_close + consumed;
                            let seg = self.tool_buf[..seg_end].to_string();
                            self.tool_buf.drain(..seg_end);
                            let (clean, mut parsed) = parse_all_tool_calls(&seg, req_seq);
                            if !clean.is_empty() {
                                out_text.push_str(&clean);
                            }
                            self.reindex_calls(&mut parsed, req_seq);
                            out_calls.extend(parsed);
                            continue;
                        } else if tail.contains("<tool_call>") {
                            let seg = self.tool_buf[..after_close].to_string();
                            self.tool_buf.drain(..after_close);
                            let (clean, mut parsed) = parse_all_tool_calls(&seg, req_seq);
                            if !clean.is_empty() {
                                out_text.push_str(&clean);
                            }
                            self.reindex_calls(&mut parsed, req_seq);
                            out_calls.extend(parsed);
                            continue;
                        } else {
                            break;
                        }
                    } else {
                        let seg = self.tool_buf[..after_close].to_string();
                        self.tool_buf.drain(..after_close);
                        let (clean, mut parsed) = parse_all_tool_calls(&seg, req_seq);
                        if !clean.is_empty() {
                            out_text.push_str(&clean);
                        }
                        self.reindex_calls(&mut parsed, req_seq);
                        out_calls.extend(parsed);
                        continue;
                    }
                }
            }

            // 2. Complete DSML `<｜DSML｜invoke ...>...</｜DSML｜invoke>` block
            if let Some((inv_s, _)) = find_dsml_tag(&self.tool_buf, 0, false, "invoke") {
                if let Some((_, close_after_kw)) = find_dsml_tag(&self.tool_buf, inv_s + 1, true, "invoke") {
                    if let Some(gt_rel) = self.tool_buf[close_after_kw..].find('>') {
                        let seg_end = close_after_kw + gt_rel + 1;
                        let seg = self.tool_buf[..seg_end].to_string();
                        self.tool_buf.drain(..seg_end);
                        let (clean, mut parsed) = parse_all_tool_calls(&seg, req_seq);
                        if !clean.is_empty() {
                            out_text.push_str(&clean);
                        }
                        self.reindex_calls(&mut parsed, req_seq);
                        out_calls.extend(parsed);
                        continue;
                    }
                }
            }

            // 3. Bounded silent buffer guard: never hang indefinitely on stray literal tags without structure
            if self.tool_buf.len() > Self::MAX_UNSTRUCTURED_SILENT_BYTES
                && !self.tool_buf.contains('{')
                && !self.tool_buf.contains("invoke")
                && !self.tool_buf.contains("parameter")
            {
                out_text.push_str(&std::mem::take(&mut self.tool_buf));
                self.capturing_tool = false;
            }
            break;
        }
    }

    pub fn push_text_live(&mut self, delta: &str, req_seq: u64) -> (String, Vec<ParsedToolCall>) {
        if !self.has_tools {
            return (delta.to_string(), Vec::new());
        }
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        if self.capturing_tool {
            self.tool_buf.push_str(delta);
            self.drain_live_blocks(req_seq, &mut emit_text, &mut emit_calls);
            return (emit_text, emit_calls);
        }
        self.pending.push_str(delta);
        for marker in Self::MARKERS {
            if let Some(pos) = self.pending.find(marker) {
                emit_text.push_str(&self.pending[..pos]);
                self.tool_buf.push_str(&self.pending[pos..]);
                self.pending.clear();
                self.capturing_tool = true;
                self.drain_live_blocks(req_seq, &mut emit_text, &mut emit_calls);
                return (emit_text, emit_calls);
            }
        }
        let mut hold = 0usize;
        for marker in Self::MARKERS {
            let max_check = self.pending.len().min(marker.len() - 1);
            for k in (1..=max_check).rev() {
                let start = self.pending.len() - k;
                if self.pending.is_char_boundary(start) && marker.starts_with(&self.pending[start..]) {
                    hold = hold.max(k);
                    break;
                }
            }
        }
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return (String::new(), Vec::new());
        }
        emit_text.push_str(&self.pending[..emit_len]);
        self.pending.drain(..emit_len);
        (emit_text, Vec::new())
    }

    pub fn finish(mut self, req_seq: u64) -> (String, Vec<ParsedToolCall>) {
        if self.capturing_tool {
            let trimmed = self.tool_buf.trim();
            // Strip bare leftover DSML closing wrappers (e.g. `</｜DSML｜ calls>`) after live invoke drain
            if matches!(
                trimmed,
                "" | "</｜DSML｜calls>"
                    | "</｜DSML｜ calls>"
                    | "</｜DSML｜function_calls>"
                    | "</｜DSML｜ function_calls>"
                    | "</|DSML|calls>"
                    | "</|DSML| calls>"
                    | "</|DSML|function_calls>"
                    | "</|DSML| function_calls>"
                    | "</dsml:calls>"
                    | "</dsml:function_calls>"
            ) {
                return (String::new(), Vec::new());
            }
            let (clean, mut calls) = parse_all_tool_calls(&self.tool_buf, req_seq);
            self.reindex_calls(&mut calls, req_seq);
            (clean, calls)
        } else {
            (std::mem::take(&mut self.pending), Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_tool_call_blocks_and_null_strip() {
        let s = r#"Sure!
<tool_call>{"name":"get_weather","arguments":{"city":"Shanghai","unit":null}}</tool_call>
<tool_call>{"name":"calc","arguments":{"expr":"17*23"}}</tool_call>"#;
        let (clean, calls) = parse_all_tool_calls(s, 7);
        assert_eq!(clean, "Sure!");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_obj, json!({"city": "Shanghai"}));
        assert_eq!(calls[1].name, "calc");
    }

    #[test]
    fn test_dsml_space_variant_and_truncation_recovery() {
        let s = concat!(
            "Checking now.\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"pwsh\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">ssh 192.168.1.132 uptime</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let (clean, calls) = parse_all_tool_calls(s, 42);
        assert_eq!(clean, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "pwsh");
        assert_eq!(calls[0].arguments_obj["command"], "ssh 192.168.1.132 uptime");
    }

    #[test]
    fn test_stream_tool_buffer_chunk_split_zero_leak() {
        let mut buf = StreamToolBuffer::new(true);
        let chunks = [
            "Hello ",
            "<｜DS",
            "ML｜ calls>",
            "<｜DSML｜ invoke name=\"ping\">",
            "<｜DSML｜ parameter name=\"host\" string=\"true\">1.1.1.1</｜DSML｜ parameter>",
            "</｜DSML｜ invoke></｜DSML｜ calls>",
        ];
        let mut streamed = String::new();
        let mut live_calls = Vec::new();
        for c in chunks {
            let (t, cs) = buf.push_text_live(c, 9);
            streamed.push_str(&t);
            live_calls.extend(cs);
        }
        assert_eq!(streamed, "Hello ");
        let (rem, fin_calls) = buf.finish(9);
        live_calls.extend(fin_calls);
        assert!(rem.is_empty());
        assert_eq!(live_calls.len(), 1);
        assert_eq!(live_calls[0].name, "ping");
        assert_eq!(live_calls[0].arguments_obj["host"], "1.1.1.1");
    }

    #[test]
    fn test_stream_tool_buffer_live_parallel_and_bounded_silent_flush() {
        let mut buf = StreamToolBuffer::new(true);
        let (t1, c1) = buf.push_text_live(
            "Running two tools.\n<tool_call>{\"name\":\"pwsh\",\"arguments\":{\"description\":\"d1\",\"command\":\"ls\"}}</tool_call>",
            77,
        );
        assert_eq!(t1, "Running two tools.\n");
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].name, "pwsh");
        assert!(c1[0].id.ends_with("_0"));

        // Second tool emits live BEFORE finish() is called!
        let (t2, c2) = buf.push_text_live(
            "\n<tool_call>pwsh</tool_call>\n{\"arguments\":\"{\\\"description\\\":\\\"d2\\\",\\\"command\\\":\\\"pwd\\\"}\"}",
            77,
        );
        assert!(t2.trim().is_empty());
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].arguments_obj["command"], "pwd");
        assert!(c2[0].id.ends_with("_1"));

        let (rem, c_end) = buf.finish(77);
        assert!(rem.is_empty() && c_end.is_empty());

        // Bounded silent buffer guard: stray `<tool_call>` followed by >2KB plain prose flushes instead of hanging
        let mut b2 = StreamToolBuffer::new(true);
        let stray = format!("<tool_call>{}", "plain prose word ".repeat(140));
        let (flushed, calls) = b2.push_text_live(&stray, 88);
        assert!(calls.is_empty());
        assert!(flushed.contains("<tool_call>plain prose word"));
    }

    #[test]
    fn test_unwrap_double_stringified_pwsh_variant() {
        // Exact live capture pattern from chatcmpl-mz-1669
        let s = "<tool_call>pwsh</tool_call>\n{\"arguments\":\"{\\\"description\\\":\\\"Inspect Python\\\",\\\"command\\\":\\\"python --version\\\"}\"}";
        let (clean, calls) = parse_all_tool_calls(s, 1669);
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "pwsh");
        assert_eq!(calls[0].arguments_obj["description"], "Inspect Python");
        assert_eq!(calls[0].arguments_obj["command"], "python --version");
        assert!(calls[0].arguments_obj.get("arguments").is_none());
    }

    #[test]
    fn test_unwrap_nested_object_terminal_variant() {
        // Exact live capture pattern from chatcmpl-mz-1670
        let s = "<tool_call>terminal</tool_call>\n{\"arguments\":{\"command\":\"crontab -l\",\"timeout\":120}}";
        let (clean, calls) = parse_all_tool_calls(s, 1670);
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "terminal");
        assert_eq!(calls[0].arguments_obj["command"], "crontab -l");
        assert_eq!(calls[0].arguments_obj["timeout"], 120);
        assert!(calls[0].arguments_obj.get("arguments").is_none());
    }

    #[test]
    fn test_recursive_unwrap_and_preserve_real_string_input() {
        // Polluted 3-layer history must self-heal cleanly
        let polluted = json!({"arguments": {"arguments": "{\"description\":\"d\",\"command\":\"ls\",\"opt\":null}"}});
        let (healed, _) = sanitize_tool_arguments(Some(&polluted));
        assert_eq!(healed, json!({"description": "d", "command": "ls"}));

        // Legitimate tool whose real parameter is a plain string named "input" must NOT be corrupted
        let real_input = json!({"input": "hello world"});
        let (kept, _) = sanitize_tool_arguments(Some(&real_input));
        assert_eq!(kept, json!({"input": "hello world"}));
    }

    #[test]
    fn test_flat_keys_and_multiline_shell_json() {
        let flat = "<tool_call>{\"name\":\"pwsh\",\"description\":\"run two lines\",\"command\":\"echo 1\necho 2\"}</tool_call>";
        let (_, calls) = parse_all_tool_calls(flat, 99);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "pwsh");
        assert_eq!(calls[0].arguments_obj["description"], "run two lines");
        assert_eq!(calls[0].arguments_obj["command"], "echo 1\necho 2");
    }

    #[test]
    fn test_dsml_arguments_wrapper_and_bare_parameter_tags() {
        let s = concat!(
            "<｜DSML｜invoke name=\"pwsh\">",
            "<｜DSML｜parameter name=\"arguments\" string=\"true\">{\"description\":\"x\",\"command\":\"y\"}</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "<dsml:invoke name='bash'><parameter name='command' string='true'>uname -a</parameter><parameter name='description' string='true'>os info</parameter></dsml:invoke>"
        );
        let (_, calls) = parse_all_tool_calls(s, 100);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "pwsh");
        assert_eq!(calls[0].arguments_obj, json!({"description": "x", "command": "y"}));
        assert_eq!(calls[1].name, "bash");
        assert_eq!(calls[1].arguments_obj, json!({"description": "os info", "command": "uname -a"}));
    }
}
