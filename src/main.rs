use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};

const SUMMARY_CHARS_MAX: usize = 20_000;
const PRIOR_SUMMARY_CHARS_MAX: usize = 6_000;
const OLD_BASH_TRIM_CHARS: usize = 4_000;
const RECENT_KEEP_MESSAGES: usize = 8;
const REQUEST_BYTES_MAX: u64 = 32 * 1024 * 1024;

#[derive(Deserialize)]
struct Envelope {
    id: u64,
    request: Request,
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
enum Request {
    Prune {
        messages: Vec<Value>,
    },
    Digest {
        entries: Vec<Value>,
        stop_before_id: Option<String>,
    },
    Pin {
        scope: String,
        note: String,
        #[serde(default)]
        done: Option<bool>,
    },
    RestorePin {
        node: TreeNode,
    },
    TickTurn,
    Status,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TreeNode {
    scope: String,
    notes: Vec<String>,
    hits: u32,
    last_turn: u64,
    done: bool,
}

#[derive(Deserialize)]
struct MlpWeights {
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

#[derive(Deserialize)]
struct BiMeta {
    d_in: usize,
    d_emb: usize,
    q_b64: String,
}

struct Models {
    mlp: MlpWeights,
    bi_in: usize,
    bi_emb: usize,
    bi_q: Vec<i8>,
}

impl Models {
    fn load() -> io::Result<Self> {
        let mlp: MlpWeights =
            serde_json::from_str(include_str!("../mlp_weights.json")).map_err(io::Error::other)?;
        let bi: BiMeta =
            serde_json::from_str(include_str!("../bi_encoder.json")).map_err(io::Error::other)?;
        let raw = decode_b64(&bi.q_b64)?;
        let bi_q: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
        Ok(Self {
            mlp,
            bi_in: bi.d_in,
            bi_emb: bi.d_emb,
            bi_q,
        })
    }

    fn score_mlp(&self, x: &[f32; 11]) -> f32 {
        let mut out = self.mlp.b2;
        for (h, row) in self.mlp.w1.iter().enumerate() {
            let mut acc = self.mlp.b1[h];
            for (w, &v) in row.iter().zip(x.iter()) {
                acc += w * v;
            }
            if acc > 0.0 {
                out += self.mlp.w2[h] * acc;
            }
        }
        out
    }

    fn encode_semantic(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.bi_emb];
        let lower = text.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && !is_word_byte(bytes[i]) {
                i += 1;
            }
            let start = i;
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
            let word = &bytes[start..i];
            if word.len() < 3 {
                continue;
            }
            let b0 = (fnv1a(word) as usize) % self.bi_in;
            for (r, slot) in out.iter_mut().enumerate() {
                *slot += f32::from(self.bi_q[r * self.bi_in + b0]);
            }
            let max_g = word.len().min(12);
            if max_g >= 3 {
                for g in 0..=max_g - 3 {
                    let bg = (fnv1a(&word[g..g + 3]) as usize) % self.bi_in;
                    for (r, slot) in out.iter_mut().enumerate() {
                        *slot += 0.5 * f32::from(self.bi_q[r * self.bi_in + bg]);
                    }
                }
            }
        }
        let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut out {
            *v /= norm;
        }
        out
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn fnv1a(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

fn decode_b64(input: &str) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return Err(io::Error::other("Invalid base64 byte")),
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn tokenize(text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && !(is_word_byte(bytes[i]) || matches!(bytes[i], b'.' | b'/' | b'-'))
        {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (is_word_byte(bytes[i]) || matches!(bytes[i], b'.' | b'/' | b'-'))
        {
            i += 1;
        }
        if i - start >= 4
            && let Ok(s) = std::str::from_utf8(&bytes[start..i])
        {
            set.insert(s.to_owned());
        }
    }
    set
}

fn has_decision_signal(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "error",
        "fail",
        "panic",
        "root cause",
        "fixed",
        "revert",
        "because",
        "constraint",
        "blocked",
        "regression",
        "decision",
        "workaround",
        "verified",
        "passed",
        "commit",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn extract_text(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return s.to_owned();
    }
    let Some(arr) = content.as_array() else {
        return String::new();
    };
    let mut parts = Vec::new();
    for b in arr {
        if b.get("type").and_then(Value::as_str) == Some("text")
            && let Some(t) = b.get("text").and_then(Value::as_str)
        {
            parts.push(t);
        }
    }
    parts.join("\n")
}

fn clip(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn frecency_score(node: &TreeNode, current_turn: u64) -> f64 {
    let age = current_turn.saturating_sub(node.last_turn) as f64;
    let base = f64::from(node.hits) / (1.0 + age * 0.15);
    if node.done { base * 0.25 } else { base }
}

struct State {
    models: Models,
    tree: HashMap<String, TreeNode>,
    turn: u64,
    compactions: u64,
    chars_pruned: u64,
}

impl State {
    fn new() -> io::Result<Self> {
        Ok(Self {
            models: Models::load()?,
            tree: HashMap::new(),
            turn: 0,
            compactions: 0,
            chars_pruned: 0,
        })
    }

    fn prune(&mut self, messages: Vec<Value>) -> Value {
        if messages.len() <= RECENT_KEEP_MESSAGES {
            return json!({ "changed": false, "chars_saved": 0 });
        }
        let mut call_meta: HashMap<String, (String, Option<String>)> = HashMap::new();
        let mut latest_read: HashMap<String, usize> = HashMap::new();
        for (i, msg) in messages.iter().enumerate() {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "assistant"
                && let Some(blocks) = msg.get("content").and_then(Value::as_array)
            {
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) != Some("toolCall") {
                        continue;
                    }
                    let id = b.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                    let name = b
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let path = b
                        .pointer("/arguments/path")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    call_meta.insert(id, (name, path));
                }
            } else if role == "toolResult"
                && msg.get("isError").and_then(Value::as_bool) != Some(true)
                && let Some(id) = msg.get("toolCallId").and_then(Value::as_str)
                && let Some((name, Some(path))) = call_meta.get(id)
                && name == "read"
            {
                latest_read.insert(path.clone(), i);
            }
        }

        let cutoff = messages.len() - RECENT_KEEP_MESSAGES;
        let mut changed = false;
        let mut chars_saved = 0_usize;
        let mut out = Vec::with_capacity(messages.len());

        for (idx, mut msg) in messages.into_iter().enumerate() {
            if idx >= cutoff || msg.get("role").and_then(Value::as_str) != Some("toolResult") {
                out.push(msg);
                continue;
            }
            let call_id = msg
                .get("toolCallId")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let is_error = msg.get("isError").and_then(Value::as_bool) == Some(true);
            let text = msg
                .get("content")
                .and_then(Value::as_array)
                .and_then(|arr| {
                    arr.iter().find_map(|b| {
                        (b.get("type").and_then(Value::as_str) == Some("text"))
                            .then(|| b.get("text").and_then(Value::as_str))
                            .flatten()
                    })
                })
                .map(str::to_owned);
            let Some(text) = text else {
                out.push(msg);
                continue;
            };
            if let Some((name, path)) = call_meta.get(&call_id) {
                if name == "read"
                    && !is_error
                    && let Some(p) = path
                    && latest_read.get(p).copied() != Some(idx)
                    && text.len() > 200
                {
                    let stub = format!("[pruned superseded read of {p}; newer read appears later]");
                    chars_saved += text.len().saturating_sub(stub.len());
                    changed = true;
                    msg["content"] = json!([{ "type": "text", "text": stub }]);
                    out.push(msg);
                    continue;
                }
                if name == "bash" && text.len() > OLD_BASH_TRIM_CHARS {
                    let head: String = text.chars().take(600).collect();
                    let tail: String = text
                        .chars()
                        .rev()
                        .take(1200)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    let omitted = text.chars().count().saturating_sub(1800);
                    let trimmed = format!(
                        "{head}\n\n[... pruned {omitted} chars from old bash output ...]\n\n{tail}"
                    );
                    chars_saved += text.len().saturating_sub(trimmed.len());
                    changed = true;
                    msg["content"] = json!([{ "type": "text", "text": trimmed }]);
                    out.push(msg);
                    continue;
                }
            }
            out.push(msg);
        }

        if changed {
            self.chars_pruned += chars_saved as u64;
            json!({ "changed": true, "chars_saved": chars_saved, "messages": out })
        } else {
            json!({ "changed": false, "chars_saved": 0 })
        }
    }

    fn digest(&mut self, entries: &[Value], stop_before_id: Option<&str>) -> String {
        let mut prior_summary = String::new();
        let mut goals: Vec<String> = Vec::new();
        let mut modified_files: Vec<String> = Vec::new();
        let mut modified_set: HashSet<String> = HashSet::new();
        let mut raw_chunks: Vec<(usize, &'static str, String)> = Vec::new();
        let mut last_assistant = String::new();
        let mut entry_count = 0_usize;

        for entry in entries {
            if let Some(stop) = stop_before_id
                && entry.get("id").and_then(Value::as_str) == Some(stop)
            {
                break;
            }
            let idx = entry_count;
            entry_count += 1;

            if entry.get("type").and_then(Value::as_str) == Some("compaction")
                && let Some(sum) = entry.get("summary").and_then(Value::as_str)
            {
                prior_summary = clip(sum.trim(), PRIOR_SUMMARY_CHARS_MAX);
                continue;
            }
            let Some(msg) = entry.get("message") else {
                continue;
            };
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "user" {
                let text = extract_text(msg.get("content").unwrap_or(&Value::Null))
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !text.is_empty() {
                    let clipped = clip(&text, 320);
                    goals.push(clipped.clone());
                    raw_chunks.push((idx, "goal", clipped));
                }
            } else if role == "assistant"
                && let Some(blocks) = msg.get("content").and_then(Value::as_array)
            {
                let text = extract_text(msg.get("content").unwrap_or(&Value::Null))
                    .trim()
                    .to_owned();
                if !text.is_empty() {
                    last_assistant = clip(&text, 1200);
                    raw_chunks.push((idx, "decision", clip(&text, 500)));
                }
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) != Some("toolCall") {
                        continue;
                    }
                    let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = b.get("arguments").unwrap_or(&Value::Null);
                    if matches!(name, "edit" | "write" | "read")
                        && let Some(p) = args.get("path").and_then(Value::as_str)
                    {
                        if modified_set.insert(p.to_owned()) {
                            modified_files.push(p.to_owned());
                        }
                        if name != "read" {
                            raw_chunks.push((idx, "action", format!("{name} {p}")));
                        }
                    } else if matches!(name, "edit" | "apply_patch")
                        && let Some(patch) = args.get("patch").and_then(Value::as_str)
                    {
                        for line in patch.lines() {
                            if let Some(rest) = line
                                .strip_prefix("*** Update File:")
                                .or_else(|| line.strip_prefix("*** Add File:"))
                                .or_else(|| line.strip_prefix("*** Delete File:"))
                            {
                                let p = rest.trim().to_owned();
                                if modified_set.insert(p.clone()) {
                                    modified_files.push(p);
                                }
                            }
                        }
                    } else if matches!(name, "bash" | "monitor")
                        && let Some(cmd) = args.get("command").and_then(Value::as_str)
                    {
                        let one_line = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
                        raw_chunks.push((
                            idx,
                            "action",
                            format!("{name}: {}", clip(&one_line, 120)),
                        ));
                    } else if matches!(name, "search" | "find")
                        && let Some(q) = args.get("query").and_then(Value::as_str)
                    {
                        raw_chunks.push((idx, "action", format!("{name}: {}", clip(q, 80))));
                    } else if name == "codemode"
                        && let Some(code) = args.get("code").and_then(Value::as_str)
                    {
                        let one_line = code.split_whitespace().collect::<Vec<_>>().join(" ");
                        raw_chunks.push((
                            idx,
                            "action",
                            format!("codemode: {}", clip(&one_line, 140)),
                        ));
                    }
                }
            } else if role == "toolResult" {
                let txt = extract_text(msg.get("content").unwrap_or(&Value::Null))
                    .trim()
                    .to_owned();
                let is_err = msg.get("isError").and_then(Value::as_bool) == Some(true);
                let tool = msg
                    .get("toolName")
                    .and_then(Value::as_str)
                    .unwrap_or("tool");
                if is_err && !txt.is_empty() {
                    let first = txt.lines().next().unwrap_or("").trim();
                    raw_chunks.push((idx, "error", format!("{tool} error: {}", clip(first, 180))));
                } else if !txt.is_empty() && matches!(tool, "search" | "find" | "bash" | "monitor")
                {
                    let one_line = txt.split_whitespace().collect::<Vec<_>>().join(" ");
                    raw_chunks.push((
                        idx,
                        "action",
                        format!("{tool} out: {}", clip(&one_line, 260)),
                    ));
                }
            }
        }

        let goal_slice = &goals[goals.len().saturating_sub(4)..];
        let goal_text = goal_slice.join(" ");
        let goal_tokens = tokenize(&goal_text);
        let goal_emb = (!goal_text.is_empty()).then(|| self.models.encode_semantic(&goal_text));
        let file_tokens = tokenize(&modified_files.join(" "));
        let total = entry_count.max(1) as f32;

        let mut scored: Vec<(usize, &'static str, String, f32)> = raw_chunks
            .into_iter()
            .map(|(idx, kind, text)| {
                let toks = tokenize(&text);
                let g_ov = toks.iter().filter(|t| goal_tokens.contains(*t)).count();
                let f_ov = toks.iter().filter(|t| file_tokens.contains(*t)).count();
                let r = (idx as f32) / total;
                let feats = [
                    if kind == "goal" { 1.0 } else { 0.0 },
                    if kind == "decision" { 1.0 } else { 0.0 },
                    if kind == "error" { 1.0 } else { 0.0 },
                    if kind == "action" { 1.0 } else { 0.0 },
                    r,
                    r * r,
                    (g_ov.min(5) as f32) / 5.0,
                    (f_ov.min(5) as f32) / 5.0,
                    if has_decision_signal(&text) { 1.0 } else { 0.0 },
                    if text.contains("\n- ") || text.contains("**") {
                        1.0
                    } else {
                        0.0
                    },
                    ((text.len() as f32).ln_1p()) / 6.0,
                ];
                let mlp_score = self.models.score_mlp(&feats);
                let sem = goal_emb
                    .as_ref()
                    .map(|g| dot(g, &self.models.encode_semantic(&text)).max(0.0))
                    .unwrap_or(0.0);
                (idx, kind, text, mlp_score + sem * 0.65)
            })
            .collect();

        scored.sort_by(|a, b| b.3.total_cmp(&a.3));
        let budget = SUMMARY_CHARS_MAX
            .saturating_sub(prior_summary.len() + last_assistant.len() + 1_500)
            .max(4_000);
        let mut picked = Vec::new();
        let mut seen = HashSet::new();
        let mut used = 0_usize;
        for item in scored {
            if !seen.insert(item.2.clone()) {
                continue;
            }
            let cost = item.2.len() + 14;
            if used + cost > budget {
                continue;
            }
            used += cost;
            picked.push(item);
            if picked.len() >= 60 {
                break;
            }
        }
        picked.sort_by_key(|item| item.0);

        let mut sections = Vec::new();
        if !self.tree.is_empty() {
            let mut nodes: Vec<&TreeNode> = self.tree.values().collect();
            nodes.sort_by(|a, b| {
                frecency_score(b, self.turn).total_cmp(&frecency_score(a, self.turn))
            });
            nodes.truncate(16);
            nodes.sort_by(|a, b| a.scope.cmp(&b.scope));
            sections.push("### Pinned Context Tree (by frecency)".to_owned());
            for node in nodes {
                let tag = if node.done { " [done]" } else { "" };
                let tail = &node.notes[node.notes.len().saturating_sub(3)..];
                sections.push(format!("- `{}`{tag}: {}", node.scope, tail.join(" | ")));
            }
            sections.push(String::new());
        }
        sections.push("## Compacted Context (pi-compact)".to_owned());
        if !prior_summary.is_empty() {
            sections.push("### Prior Compaction Summary".to_owned());
            sections.push(prior_summary);
        }
        if !goals.is_empty() {
            sections.push("### User Goals & Requests".to_owned());
            for g in &goals[goals.len().saturating_sub(10)..] {
                sections.push(format!("- {g}"));
            }
        }
        if !modified_files.is_empty() {
            sections.push("### Modified Files".to_owned());
            for f in &modified_files[modified_files.len().saturating_sub(50)..] {
                sections.push(format!("- `{f}`"));
            }
        }
        if !picked.is_empty() {
            sections.push("### High-Signal Decisions, Errors & Actions".to_owned());
            for (_, kind, text, _) in picked {
                sections.push(format!("- [{kind}] {text}"));
            }
        }
        if !last_assistant.is_empty() {
            sections.push("### Latest Assistant State".to_owned());
            sections.push(last_assistant);
        }
        self.compactions += 1;
        clip(&sections.join("\n"), SUMMARY_CHARS_MAX)
    }

    fn dispatch(&mut self, request: Request) -> Value {
        match request {
            Request::Prune { messages } => self.prune(messages),
            Request::Digest {
                entries,
                stop_before_id,
            } => json!({ "summary": self.digest(&entries, stop_before_id.as_deref()) }),
            Request::Pin { scope, note, done } => {
                let key = scope.trim().trim_matches('/');
                let key = if key.is_empty() { "root" } else { key }.to_owned();
                let note = note.trim().to_owned();
                let node = if let Some(existing) = self.tree.get_mut(&key) {
                    if !existing.notes.contains(&note) {
                        if existing.notes.len() >= 5 {
                            existing.notes.remove(0);
                        }
                        existing.notes.push(note);
                    }
                    existing.hits += 1;
                    existing.last_turn = self.turn;
                    if let Some(d) = done {
                        existing.done = d;
                    }
                    existing.clone()
                } else {
                    let created = TreeNode {
                        scope: key.clone(),
                        notes: vec![note],
                        hits: 1,
                        last_turn: self.turn,
                        done: done.unwrap_or(false),
                    };
                    self.tree.insert(key.clone(), created.clone());
                    created
                };
                json!({ "kind": "pinned", "node": node, "total_nodes": self.tree.len() })
            }
            Request::RestorePin { node } => {
                self.tree.insert(node.scope.clone(), node);
                json!({ "ok": true })
            }
            Request::TickTurn => {
                self.turn += 1;
                json!({ "turn": self.turn })
            }
            Request::Status => json!({
                "compactions": self.compactions,
                "chars_pruned": self.chars_pruned,
                "pinned_nodes": self.tree.len(),
            }),
        }
    }
}

fn serve() -> io::Result<()> {
    let mut state = State::new()?;
    let mut reader = BufReader::new(io::stdin().lock());
    let mut stdout = io::stdout().lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = reader
            .by_ref()
            .take(REQUEST_BYTES_MAX + 1)
            .read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        let reply = if read as u64 > REQUEST_BYTES_MAX {
            json!({"id": 0, "ok": false, "error": "Request exceeds 32 MiB"})
        } else {
            match serde_json::from_slice::<Envelope>(&line) {
                Ok(env) => json!({"id": env.id, "ok": true, "value": state.dispatch(env.request)}),
                Err(error) => json!({"id": 0, "ok": false, "error": error.to_string()}),
            }
        };
        serde_json::to_writer(&mut stdout, &reply)?;
        stdout.write_all(b"\n")?;
        stdout.flush()?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = serve() {
        eprintln!("pi-compact: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_stays_bounded_and_frecency_decays() -> io::Result<()> {
        let mut state = State::new()?;
        let entries: Vec<Value> = (0..60)
            .map(|i| {
                json!({
                    "id": format!("e{i}"),
                    "message": {
                        "role": if i % 2 == 0 { "user" } else { "assistant" },
                        "content": format!("turn {i} error fixed {}", "x".repeat(200)),
                    }
                })
            })
            .collect();
        let summary = state.digest(&entries, Some("e30"));
        assert!(summary.len() <= SUMMARY_CHARS_MAX);
        assert!(summary.contains("Compacted Context"));

        let hot = TreeNode {
            scope: "auth/oauth".into(),
            notes: vec!["dpop".into()],
            hits: 3,
            last_turn: 10,
            done: false,
        };
        let done = TreeNode {
            done: true,
            ..hot.clone()
        };
        assert!(frecency_score(&hot, 12) > frecency_score(&done, 12));
        Ok(())
    }
}
