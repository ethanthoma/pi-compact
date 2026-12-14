use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};

const SUMMARY_CHARS_MAX: usize = 20_000;
#[derive(Default, Deserialize, Serialize)]
struct Memory {
    constraints: Vec<String>,
    references: Vec<String>,
    goals: Vec<String>,
    files: Vec<String>,
    latest: String,
    evidence: Vec<String>,
    jobs: Vec<(String, String)>,
}

fn changed_paths(args: &Value) -> Vec<String> {
    if let Some(path) = args["path"].as_str().filter(|s| !s.is_empty()) {
        return vec![path.to_owned()];
    }
    args["patch"]
        .as_str()
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            ["*** Update File:", "*** Add File:", "*** Delete File:"]
                .iter()
                .find_map(|prefix| line.strip_prefix(prefix))
                .map(|path| path.trim().to_owned())
        })
        .collect()
}

fn section(out: &mut String, title: &str, items: &[String], limit: usize) {
    let mut used = 0;
    for item in items.iter().rev() {
        let cost = item.chars().count() + 3;
        if used + cost > limit {
            continue;
        }
        if used == 0 {
            out.push_str(&format!("\n### {title}"));
        }
        out.push_str("\n- ");
        out.push_str(item);
        used += cost;
    }
}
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

const WEIGHTS: &[u8; 13_540] = include_bytes!("../weights.bin");
const BI_IN: usize = 512;
const BI_EMB: usize = 24;
const BI_OFFSET: usize = 1_252;

fn read_f32(offset: usize) -> f32 {
    f32::from_le_bytes([
        WEIGHTS[offset],
        WEIGHTS[offset + 1],
        WEIGHTS[offset + 2],
        WEIGHTS[offset + 3],
    ])
}

struct Models;

impl Models {
    fn score_mlp(&self, x: &[f32; 11]) -> f32 {
        let mut out = read_f32(1_248);
        for h in 0..24 {
            let mut acc = read_f32(1_056 + h * 4);
            let row_off = h * 11 * 4;
            for (i, &v) in x.iter().enumerate() {
                acc += read_f32(row_off + i * 4) * v;
            }
            if acc > 0.0 {
                out += read_f32(1_152 + h * 4) * acc;
            }
        }
        out
    }

    #[inline]
    fn encode_semantic(&self, text: &str) -> [f32; BI_EMB] {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA support verified at runtime above.
            return unsafe { encode_semantic_avx2(text.as_bytes()) };
        }
        encode_semantic_scalar(text.as_bytes())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn encode_semantic_avx2(bytes: &[u8]) -> [f32; BI_EMB] {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut v2 = _mm256_setzero_ps();
    let half = _mm256_set1_ps(0.5);
    let base_ptr = WEIGHTS.as_ptr().wrapping_add(BI_OFFSET);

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
        let b0 = (fnv1a_lower(word) as usize) & (BI_IN - 1);
        let p0 = base_ptr.wrapping_add(b0 * BI_EMB);
        // SAFETY: b0 < 512, BI_OFFSET + 512 * 24 == WEIGHTS.len(), each load reads 8 bytes in bounds.
        let r0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(p0.cast()) }));
        let r1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
            _mm_loadl_epi64(p0.wrapping_add(8).cast())
        }));
        let r2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
            _mm_loadl_epi64(p0.wrapping_add(16).cast())
        }));
        v0 = _mm256_add_ps(v0, r0);
        v1 = _mm256_add_ps(v1, r1);
        v2 = _mm256_add_ps(v2, r2);

        let max_g = word.len().min(12);
        if max_g >= 3 {
            for g in 0..=max_g - 3 {
                let bg = (fnv1a_lower(&word[g..g + 3]) as usize) & (BI_IN - 1);
                let pg = base_ptr.wrapping_add(bg * BI_EMB);
                let g0 =
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(pg.cast()) }));
                let g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                    _mm_loadl_epi64(pg.wrapping_add(8).cast())
                }));
                let g2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                    _mm_loadl_epi64(pg.wrapping_add(16).cast())
                }));
                v0 = _mm256_fmadd_ps(half, g0, v0);
                v1 = _mm256_fmadd_ps(half, g1, v1);
                v2 = _mm256_fmadd_ps(half, g2, v2);
            }
        }
    }
    let mut out = [0.0_f32; BI_EMB];
    let mut sq = [0.0_f32; BI_EMB];
    // SAFETY: out and sq have 24 f32 elements (3 x 8 lanes).
    unsafe {
        _mm256_storeu_ps(sq.as_mut_ptr(), _mm256_mul_ps(v0, v0));
        _mm256_storeu_ps(sq.as_mut_ptr().add(8), _mm256_mul_ps(v1, v1));
        _mm256_storeu_ps(sq.as_mut_ptr().add(16), _mm256_mul_ps(v2, v2));
    }
    let inv = _mm256_set1_ps(1.0 / sq.iter().sum::<f32>().sqrt().max(1e-6));
    unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(v0, inv));
        _mm256_storeu_ps(out.as_mut_ptr().add(8), _mm256_mul_ps(v1, inv));
        _mm256_storeu_ps(out.as_mut_ptr().add(16), _mm256_mul_ps(v2, inv));
    }
    out
}

fn encode_semantic_scalar(bytes: &[u8]) -> [f32; BI_EMB] {
    let mut out = [0.0_f32; BI_EMB];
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
        let b0 = (fnv1a_lower(word) as usize) & (BI_IN - 1);
        let row0 = &WEIGHTS[BI_OFFSET + b0 * BI_EMB..BI_OFFSET + (b0 + 1) * BI_EMB];
        for (slot, &q) in out.iter_mut().zip(row0.iter()) {
            *slot += f32::from(q as i8);
        }
        let max_g = word.len().min(12);
        if max_g >= 3 {
            for g in 0..=max_g - 3 {
                let bg = (fnv1a_lower(&word[g..g + 3]) as usize) & (BI_IN - 1);
                let rowg = &WEIGHTS[BI_OFFSET + bg * BI_EMB..BI_OFFSET + (bg + 1) * BI_EMB];
                for (slot, &q) in out.iter_mut().zip(rowg.iter()) {
                    *slot += 0.5 * f32::from(q as i8);
                }
            }
        }
    }
    let inv = 1.0 / out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut out {
        *v *= inv;
    }
    out
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn fnv1a_lower(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        h ^= u32::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(16_777_619);
    }
    h
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Register-resident 256-bit Bloom filter: zero heap allocation, 2-cycle lookup.
#[derive(Default)]
struct Bloom256([u64; 4]);

impl Bloom256 {
    #[inline]
    fn insert(&mut self, h: u32) {
        self.0[(h & 3) as usize] |= 1_u64 << ((h >> 2) & 63);
        self.0[((h >> 8) & 3) as usize] |= 1_u64 << ((h >> 10) & 63);
    }

    #[inline]
    fn contains(&self, h: u32) -> bool {
        (self.0[(h & 3) as usize] & (1_u64 << ((h >> 2) & 63))) != 0
            && (self.0[((h >> 8) & 3) as usize] & (1_u64 << ((h >> 10) & 63))) != 0
    }
}

fn tokenize_hashes(text: &str) -> Bloom256 {
    let mut bloom = Bloom256::default();
    let bytes = text.as_bytes();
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
        if i - start >= 4 {
            bloom.insert(fnv1a_lower(&bytes[start..i]));
        }
    }
    bloom
}

#[inline]
fn count_overlap(text: &str, goal_hashes: &Bloom256, file_hashes: &Bloom256) -> (usize, usize) {
    let mut g_ov = 0;
    let mut f_ov = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (g_ov < 5 || f_ov < 5) {
        while i < bytes.len() && !(is_word_byte(bytes[i]) || matches!(bytes[i], b'.' | b'/' | b'-'))
        {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (is_word_byte(bytes[i]) || matches!(bytes[i], b'.' | b'/' | b'-'))
        {
            i += 1;
        }
        if i - start >= 4 {
            let h = fnv1a_lower(&bytes[start..i]);
            if g_ov < 5 && goal_hashes.contains(h) {
                g_ov += 1;
            }
            if f_ov < 5 && file_hashes.contains(h) {
                f_ov += 1;
            }
        }
    }
    (g_ov, f_ov)
}

/// Zero-allocation case-insensitive ASCII keyword check.
fn has_decision_signal(text: &str) -> bool {
    const KEYWORDS: &[&[u8]] = &[
        b"error",
        b"fail",
        b"panic",
        b"root cause",
        b"fixed",
        b"revert",
        b"because",
        b"constraint",
        b"blocked",
        b"regression",
        b"decision",
        b"workaround",
        b"verified",
        b"passed",
        b"commit",
    ];
    let bytes = text.as_bytes();
    for kw in KEYWORDS {
        if bytes.len() >= kw.len() && bytes.windows(kw.len()).any(|w| w.eq_ignore_ascii_case(kw)) {
            return true;
        }
    }
    false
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
            models: Models,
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

    fn digest(&mut self, entries: &[Value], stop_before_id: Option<&str>) -> (String, Memory) {
        let Memory {
            mut constraints,
            mut references,
            mut goals,
            files: mut modified_files,
            latest: mut last_assistant,
            mut evidence,
            mut jobs,
        } = entries
            .first()
            .and_then(|e| e.get("memory"))
            .and_then(|m| serde_json::from_value(m.clone()).ok())
            .unwrap_or_default();
        last_assistant = clip(&last_assistant, 1200);
        let mut calls = HashMap::new();
        let mut raw_chunks: Vec<(usize, &'static str, String)> = Vec::new();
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
                evidence.push(clip(sum.trim(), 1500));
                continue;
            }
            if let (Some(id), Some(state)) =
                (entry["job"]["id"].as_str(), entry["job"]["state"].as_str())
            {
                jobs.retain(|(key, _)| key != id);
                jobs.push((clip(id, 36), clip(state, 32)));
            }
            for call in entry["calls"].as_array().into_iter().flatten() {
                if call["status"] == "error" {
                    evidence.push(format!("Child tool reported error: {}", call["name"]));
                } else if call["status"] == "ok"
                    && matches!(call["name"].as_str(), Some("write" | "edit"))
                    && let Some(args) = call["args"]
                        .as_str()
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                {
                    modified_files.extend(changed_paths(&args));
                }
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
                    let lower = text.to_lowercase();
                    if [
                        "must ", "don't ", "never ", "do not ", "only ", "always ", "instead ",
                        "without ",
                    ]
                    .iter()
                    .any(|pattern| lower.contains(pattern))
                    {
                        constraints.push(clipped.clone());
                    }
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
                    if name == "read"
                        && let Some(path) = args["path"].as_str()
                        && path.len() <= 512
                    {
                        references.push(path.to_owned());
                    }
                    if matches!(name, "edit" | "write" | "apply_patch")
                        && let Some(id) = b["id"].as_str()
                    {
                        calls.insert(id, (name, changed_paths(args)));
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
                if let Some((name, paths)) =
                    msg["toolCallId"].as_str().and_then(|id| calls.remove(id))
                    && name == tool
                    && msg["isError"] == false
                {
                    modified_files.extend(paths);
                }
                if matches!(tool, "bash" | "monitor") && !txt.is_empty() {
                    evidence.push(format!(
                        "{tool} {}: {}",
                        if is_err { "error" } else { "output" },
                        clip(txt.lines().next().unwrap_or_default(), 180)
                    ));
                }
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

        modified_files.reverse();
        let mut unique = HashSet::new();
        modified_files.retain(|p| p.len() <= 512 && unique.insert(p.clone()));
        modified_files.truncate(50);
        modified_files.reverse();
        references.reverse();
        references.retain(|path| unique.insert(path.clone()));
        references.truncate(24);
        references.reverse();
        constraints.drain(..constraints.len().saturating_sub(12));
        goals.drain(..goals.len().saturating_sub(10));
        jobs.drain(..jobs.len().saturating_sub(16));
        let goal_slice = &goals[goals.len().saturating_sub(4)..];
        let goal_text = goal_slice.join(" ");
        let goal_tokens = tokenize_hashes(&goal_text);
        let goal_emb = (!goal_text.is_empty()).then(|| self.models.encode_semantic(&goal_text));
        let file_tokens = tokenize_hashes(&modified_files.join(" "));
        let total = entry_count.max(1) as f32;

        let mut scored: Vec<(usize, &'static str, String, f32)> = raw_chunks
            .into_iter()
            .map(|(idx, kind, text)| {
                let (g_ov, f_ov) = count_overlap(&text, &goal_tokens, &file_tokens);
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
        let budget = 15_000;
        let mut picked = Vec::new();
        let mut seen = HashSet::new();
        let mut used = 0_usize;
        for item in scored {
            if item.1 == "goal" || !seen.insert(item.2.clone()) {
                continue;
            }
            let cost = item.2.chars().count() + 14;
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
            nodes.reverse();
            for node in nodes {
                let tag = if node.done { " [done]" } else { "" };
                let tail = &node.notes[node.notes.len().saturating_sub(3)..];
                sections.push(format!("`{}`{tag}: {}", node.scope, tail.join(" | ")));
            }
        }
        let mut out = "## Compacted Context (pi-compact)".to_owned();
        if !last_assistant.is_empty() {
            out.push_str("\n### Latest Assistant State\n");
            out.push_str(&last_assistant);
        }
        section(&mut out, "User Goals & Requests", &goals, 3300);
        let older: Vec<_> = constraints
            .iter()
            .filter(|c| !goals.contains(c))
            .cloned()
            .collect();
        section(&mut out, "Earlier user constraints", &older, 1300);
        section(&mut out, "Pinned Context Tree", &sections, 3200);
        section(&mut out, "Referenced files", &references, 1250);
        section(&mut out, "Modified Files", &modified_files, 2300);
        let statuses: Vec<_> = jobs
            .iter()
            .map(|(id, state)| format!("{id}: {state}"))
            .collect();
        section(&mut out, "Last observed monitor states", &statuses, 1200);
        for (_, kind, text, _) in picked {
            evidence.push(format!("[{kind}] {text}"));
        }
        let mut seen = HashSet::new();
        evidence.reverse();
        evidence.retain(|e| seen.insert(e.clone()));
        evidence.truncate(80);
        evidence.reverse();
        let remaining = SUMMARY_CHARS_MAX.saturating_sub(out.chars().count() + 40);
        section(
            &mut out,
            "Decisions and tool evidence",
            &evidence,
            remaining,
        );
        self.compactions += 1;
        debug_assert!(out.chars().count() <= SUMMARY_CHARS_MAX);
        (
            out,
            Memory {
                goals,
                constraints,
                references,
                files: modified_files,
                latest: last_assistant,
                evidence,
                jobs,
            },
        )
    }

    fn dispatch(&mut self, request: Request) -> Value {
        match request {
            Request::Prune { messages } => self.prune(messages),
            Request::Digest {
                entries,
                stop_before_id,
            } => {
                let (summary, memory) = self.digest(&entries, stop_before_id.as_deref());
                json!({"summary":summary,"memory":memory})
            }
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
                self.turn = self.turn.max(node.last_turn);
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
    fn incremental_memory_preserves_verified_changes_and_latest_state() -> io::Result<()> {
        let mut state = State::new()?;
        let (first, memory)=state.digest(&[
            json!({"message":{"role":"user","content":"keep this constraint"}}),
            json!({"message":{"role":"assistant","content":[
                {"type":"toolCall","name":"read","id":"a","arguments":{"path":"reference"}},
                {"type":"toolCall","name":"edit","id":"b","arguments":{"path":"failed"}},
                {"type":"toolCall","name":"write","id":"c","arguments":{"path":"verified"}}
            ]}}),
            json!({"message":{"role":"toolResult","toolName":"read","toolCallId":"a","isError":false}}),
            json!({"message":{"role":"toolResult","toolName":"edit","toolCallId":"b","isError":true}}),
            json!({"message":{"role":"toolResult","toolName":"write","toolCallId":"c","isError":false}}),
        ],None);
        assert_eq!(memory.files, ["verified"]);
        assert!(first.contains("### Referenced files"));
        let mut entries = vec![json!({"memory":memory})];
        for i in 0..100 {
            entries.push(json!({"message":{"role":"assistant","content":[{"type":"text","text":format!("verified {i} {}","λ".repeat(1500))}]}}));
        }
        let (summary, _) = state.digest(&entries, None);
        assert!(summary.contains("verified 99"));
        assert!(summary.contains("keep this constraint"));
        assert_eq!(summary.matches("## Compacted Context").count(), 1);
        assert!(summary.chars().count() <= SUMMARY_CHARS_MAX);
        Ok(())
    }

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
        let (summary, _) = state.digest(&entries, Some("e30"));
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
