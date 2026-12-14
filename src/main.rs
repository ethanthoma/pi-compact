use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};

mod facts;
fn tokenizer_name() -> &'static str {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if fast::count("test").is_some() {
        return "toks";
    }
    "tiktoken-rs"
}
const DEFAULT_BUDGET: usize = 5_000;
const MAX_BUDGET: usize = 24_000;

#[derive(Default, Deserialize, Serialize)]
struct Check {
    command: String,
    failed: bool,
    stale: bool,
    #[serde(default)]
    source: String,
    #[serde(default)]
    generation: u64,
}

fn budget(entries: usize, files: usize, cap: usize) -> usize {
    let target = 2_000 + entries.min(3000) * 8 + files.min(50) * 100;
    target.min(cap).min(MAX_BUDGET)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod fast {
    use sha2::{Digest, Sha256};
    use std::{cell::RefCell, io::Read, thread::JoinHandle};
    use toks::{EncodeFlags, Encoder, Tier, Tokenizer};

    enum Backend {
        Loading(JoinHandle<Option<Tokenizer>>),
        Ready(Encoder),
        Fallback,
    }
    thread_local! {static BACKEND:RefCell<Backend>=const {RefCell::new(Backend::Fallback)};}
    pub fn start() {
        let path = std::env::var_os("PI_COMPACT_TOKENIZER")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(".cache/pi-compact/o200k.json"))
            });
        let Some(path) = path.filter(|p| p.is_file()) else {
            return;
        };
        let task = std::thread::spawn(move || {
            let mut data = Vec::new();
            std::fs::File::open(path)
                .ok()?
                .take(27_868_175)
                .read_to_end(&mut data)
                .ok()?;
            if data.len() != 27_868_174
                || format!("{:x}", Sha256::digest(&data))
                    != "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
            {
                return None;
            }
            Tokenizer::from_bytes(&data, Tier::Auto).ok()
        });
        BACKEND.with_borrow_mut(|b| *b = Backend::Loading(task));
    }
    pub fn count(text: &str) -> Option<usize> {
        BACKEND.with_borrow_mut(|backend| {
            if matches!(backend,Backend::Loading(task) if task.is_finished())
                && let Backend::Loading(task) = std::mem::replace(backend, Backend::Fallback)
                && let Ok(Some(model)) = task.join()
                && let Ok(encoder) = model.encoder(Default::default())
            {
                *backend = Backend::Ready(encoder);
            }
            if let Backend::Ready(e) = backend {
                e.encode_into(text.as_bytes(), EncodeFlags::NONE, &mut [])
                    .ok()
            } else {
                None
            }
        })
    }
}

fn measure(text: &str) -> usize {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if let Some(count) = fast::count(text) {
        return count;
    }
    tiktoken_rs::o200k_base_singleton().count_ordinary(text)
}

fn token_count(text: &str) -> usize {
    // Scope cached plaintext to one worker. Large rendered summaries aren't reused.
    thread_local! { static COUNTS: std::cell::RefCell<HashMap<String,usize>>=std::cell::RefCell::new(HashMap::new()); }
    if text.len() > 1024 {
        return measure(text);
    }
    COUNTS.with_borrow_mut(|cache| {
        if let Some(count) = cache.get(text) {
            return *count;
        }
        if cache.len() >= 2048 {
            cache.clear();
        }
        let count = measure(text);
        cache.insert(text.to_owned(), count);
        count
    })
}

// Keep both ends: commands often end with the flags or path that distinguish them.
fn excerpt(text: &str, limit: usize) -> String {
    if text.chars().nth(limit).is_none() {
        return text.to_owned();
    }
    let tail = limit / 3;
    let start = text
        .char_indices()
        .rev()
        .nth(tail - 1)
        .map_or(text.len(), |(i, _)| i);
    format!("{} … {}", clip(text, limit - tail - 3), &text[start..])
}
#[derive(Default, Deserialize, Serialize)]

struct Memory {
    #[serde(default)]
    facts: facts::Facts,
    #[serde(default)]
    failures: Vec<String>,
    #[serde(default)]
    checks: Vec<Check>,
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
        let clipped;
        let item = if used == 0 && token_count(item) + 3 > limit {
            let mut n = item.chars().count();
            while n > 0 && token_count(&clip(item, n)) + 3 > limit {
                n = n * 3 / 4;
            }
            clipped = clip(item, n);
            &clipped
        } else {
            item
        };
        let cost = token_count(item) + 3;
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
        token_cap: Option<usize>,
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

const MODEL_BYTES: usize = 13_540;
const PUBLIC_MODEL: &[u8; MODEL_BYTES + 40] = include_bytes!("../public.bin");
static PERSONAL: std::sync::OnceLock<[u8; MODEL_BYTES]> = std::sync::OnceLock::new();
fn weights() -> &'static [u8] {
    PERSONAL
        .get()
        .map_or(&PUBLIC_MODEL[40..], |model| model.as_slice())
}

fn decode_model(bytes: &[u8]) -> io::Result<[u8; MODEL_BYTES]> {
    use sha2::{Digest, Sha256};
    if bytes.len() != MODEL_BYTES + 40
        || &bytes[..8] != b"PICMP001"
        || Sha256::digest(&bytes[40..])[..] != bytes[8..40]
    {
        return Err(io::Error::other(
            "Invalid pi-compact model header, size or SHA-256",
        ));
    }
    let mut model = [0; MODEL_BYTES];
    model.copy_from_slice(&bytes[40..]);
    for word in model[..BI_OFFSET].as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() || value.abs() > 1e4 {
            return Err(io::Error::other("Invalid model parameter"));
        }
    }
    Ok(model)
}

fn load_model() -> io::Result<bool> {
    let explicit = std::env::var_os("PI_COMPACT_MODEL");
    let path = match explicit.as_ref() {
        Some(name) if name.is_empty() => return Ok(false),
        Some(name) => std::path::PathBuf::from(name),
        None => {
            let Some(home) = std::env::var_os("HOME") else {
                return Ok(false);
            };
            std::path::PathBuf::from(home).join(".local/share/pi-compact/models/personal.bin")
        }
    };
    let file = match std::fs::File::open(path) {
        Err(e) if explicit.is_none() && e.kind() == io::ErrorKind::NotFound => return Ok(false),
        result => result?,
    };
    let mut bytes = Vec::new();
    file.take((MODEL_BYTES + 41) as u64)
        .read_to_end(&mut bytes)?;
    let model = decode_model(&bytes)?;
    PERSONAL
        .set(model)
        .map_err(|_| io::Error::other("Model already initialized"))?;
    Ok(true)
}
const BI_IN: usize = 512;
const BI_EMB: usize = 24;
const BI_OFFSET: usize = 1_252;

fn read_f32(offset: usize) -> f32 {
    f32::from_le_bytes([
        weights()[offset],
        weights()[offset + 1],
        weights()[offset + 2],
        weights()[offset + 3],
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
    let base_ptr = weights().as_ptr().wrapping_add(BI_OFFSET);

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
        // SAFETY: b0 < 512, BI_OFFSET + 512 * 24 == weights().len(), each load reads 8 bytes in bounds.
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
        let row0 = &weights()[BI_OFFSET + b0 * BI_EMB..BI_OFFSET + (b0 + 1) * BI_EMB];
        for (slot, &q) in out.iter_mut().zip(row0.iter()) {
            *slot += f32::from(q as i8);
        }
        let max_g = word.len().min(12);
        if max_g >= 3 {
            for g in 0..=max_g - 3 {
                let bg = (fnv1a_lower(&word[g..g + 3]) as usize) & (BI_IN - 1);
                let rowg = &weights()[BI_OFFSET + bg * BI_EMB..BI_OFFSET + (bg + 1) * BI_EMB];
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

fn terms(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')))
        .filter(|s| s.len() >= 4)
}

// Keep distinct paths, flags and identifiers. Defer repetitive evidence instead
// of deleting it: a near-duplicate can still be valuable with a large budget.
fn diversify(items: &mut Vec<(usize, &'static str, String, f32)>) {
    items.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut covered = HashSet::new();
    let mut seen = HashSet::new();
    items.retain(|item| item.1 != "goal" && seen.insert(item.2.clone()));
    for (_, _, text, score) in items.iter_mut().take(256) {
        let words: HashSet<_> = terms(text).take(64).collect();
        if words.is_empty() {
            continue;
        }
        // Identifiers with numbers frequently distinguish separate runs or cases.
        let novel_id = words
            .iter()
            .any(|w| w.bytes().any(|b| b.is_ascii_digit()) && !covered.contains(*w));
        let repeated = words.iter().filter(|word| covered.contains(**word)).count();
        let overlap = repeated as f32 / words.len() as f32;
        if !novel_id && overlap >= 0.78 {
            *score -= overlap * 0.22;
        }
        if novel_id || overlap < 0.85 {
            covered.extend(words.into_iter().map(str::to_owned));
        }
    }
    items.sort_by(|a, b| b.3.total_cmp(&a.3));
}

fn count_overlap(text: &str, goals: &HashSet<&str>, files: &HashSet<&str>) -> (usize, usize) {
    let lower = text.to_ascii_lowercase();
    let mut goal = 0;
    let mut file = 0;
    for word in terms(&lower) {
        goal += usize::from(goals.contains(word));
        file += usize::from(files.contains(word));
        if goal >= 5 && file >= 5 {
            break;
        }
    }
    (goal, file)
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
    #[cfg(feature = "evaluation")]
    samples: Vec<([f32; 11], String)>,
    personal: bool,
    token_limit: usize,
    models: Models,
    tree: HashMap<String, TreeNode>,
    turn: u64,
    compactions: u64,
    chars_pruned: u64,
}

impl State {
    fn new() -> io::Result<Self> {
        Ok(Self {
            #[cfg(feature = "evaluation")]
            samples: Vec::new(),
            personal: false,
            token_limit: DEFAULT_BUDGET,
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
            mut facts,
            mut checks,
            mut failures,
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
                    failures.push(format!("Child tool reported error: {}", call["name"]));
                } else if call["status"] == "ok"
                    && matches!(call["name"].as_str(), Some("write" | "edit"))
                    && let Some(args) = call["args"]
                        .as_str()
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                {
                    for path in changed_paths(&args) {
                        facts.change(
                            &path,
                            None,
                            entry["id"].as_str().unwrap_or("codemode"),
                            &mut checks,
                        );
                        modified_files.push(path);
                    }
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
                    last_assistant = excerpt(&text, 1200);
                    raw_chunks.push((idx, "decision", excerpt(&text, 600)));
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
                    facts.observe_call(b);
                    if matches!(name, "bash" | "monitor")
                        && let Some(cmd) = args["command"].as_str()
                    {
                        let one_line = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
                        raw_chunks.push((
                            idx,
                            "action",
                            format!("{name}: {}", excerpt(&one_line, 360)),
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
                            format!("codemode: {}", excerpt(&one_line, 400)),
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
                facts.observe_result(entry, &mut checks, &mut modified_files);
                if is_err && !txt.is_empty() {
                    failures.push(format!("{tool}: {}", excerpt(&txt, 280)));
                    raw_chunks.push((
                        idx,
                        "error",
                        format!("{tool} error: {}", excerpt(&txt, 240)),
                    ));
                } else if !txt.is_empty() && matches!(tool, "search" | "find" | "bash" | "monitor")
                {
                    let one_line = txt.split_whitespace().collect::<Vec<_>>().join(" ");
                    raw_chunks.push((
                        idx,
                        "action",
                        format!("{tool} out: {}", excerpt(&one_line, 320)),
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
        failures.dedup();
        failures.drain(..failures.len().saturating_sub(4));
        jobs.drain(..jobs.len().saturating_sub(16));
        let goal_slice = &goals[goals.len().saturating_sub(4)..];
        let goal_text = goal_slice.join(" ");
        let lower_goal = goal_text.to_ascii_lowercase();
        let goal_tokens = terms(&lower_goal).collect();
        let paths = modified_files.join(" ").to_ascii_lowercase();
        let file_tokens = terms(&paths).collect();
        let mode = std::env::var("PI_COMPACT_RANKER").unwrap_or_default();
        let use_model = !matches!(mode.as_str(), "rules" | "encoder" | "train");
        let use_encoder = matches!(mode.as_str(), "encoder" | "both");
        let goal_emb =
            (use_encoder && !goal_text.is_empty()).then(|| self.models.encode_semantic(&goal_text));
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
                #[cfg(feature = "evaluation")]
                if kind != "goal" && mode == "train" {
                    self.samples.push((feats, text.clone()));
                }
                let mlp = if use_model {
                    let prediction = self.models.score_mlp(&feats);
                    if self.personal {
                        prediction
                    } else {
                        prediction.clamp(-1.0, 1.0) * 0.15
                    }
                } else {
                    0.0
                };
                let semantic = goal_emb.as_ref().map_or(0.0, |goal| {
                    dot(goal, &self.models.encode_semantic(&text)).max(0.0)
                });
                let code_terms = terms(&text)
                    .filter(|term| {
                        term.contains(['/', '_', '.']) || term.bytes().any(|b| b.is_ascii_digit())
                    })
                    .take(8)
                    .count();
                let score = r
                    + 0.35 * feats[6]
                    + 0.25 * feats[7]
                    + 0.05 * code_terms as f32
                    + mlp
                    + semantic * 0.65;
                (idx, kind, text, score)
            })
            .collect();

        diversify(&mut scored);
        let budget = self.token_limit;
        let mut picked = Vec::new();
        let mut used = 0_usize;
        for item in scored {
            if used + 32 >= budget {
                break;
            }
            let cost = token_count(&item.2) + 5;
            if used + cost > budget {
                continue;
            }
            used += cost;
            picked.push(item);
            if picked.len() >= 60 {
                break;
            }
        }
        picked.reverse();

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
        let observations: Vec<_> = checks.iter().map(|c| facts.check_summary(c)).collect();
        section(&mut out, "User Goals & Requests", &goals, 700);
        let older: Vec<_> = constraints
            .iter()
            .filter(|c| !goals.contains(c))
            .cloned()
            .collect();
        section(
            &mut out,
            "Recent errors (resolution unknown)",
            &failures,
            300,
        );
        section(&mut out, "Earlier user constraints", &older, 300);
        section(&mut out, "Pinned Context Tree", &sections, 650);
        section(&mut out, "Last check outcomes", &observations, 400);
        let changed: Vec<_> = modified_files.iter().map(|p| facts.describe(p)).collect();
        section(
            &mut out,
            "Modified Files",
            &changed,
            (budget / 6).clamp(500, 1600),
        );
        section(&mut out, "Referenced files", &references, 320);
        let statuses: Vec<_> = jobs
            .iter()
            .map(|(id, state)| format!("{id}: {state}"))
            .collect();
        section(&mut out, "Last observed monitor states", &statuses, 240);
        for (_, kind, text, _) in picked {
            evidence.push(format!("[{kind}] {text}"));
        }
        let mut seen = HashSet::new();
        evidence.reverse();
        evidence.retain(|e| seen.insert(e.clone()));
        evidence.truncate(80);
        evidence.reverse();
        let remaining = budget.saturating_sub(token_count(&out) + 16);
        section(
            &mut out,
            "Decisions and tool evidence",
            &evidence,
            remaining,
        );
        self.compactions += 1;
        // Check the rendered string as BPE merges can cross section boundaries.
        if token_count(&out) > budget {
            let bpe = tiktoken_rs::o200k_base_singleton();
            let ids = bpe.encode_ordinary(&out);
            let mut end = budget.min(ids.len());
            loop {
                if let Ok(prefix) = bpe.decode(&ids[..end])
                    && token_count(&prefix) <= budget
                {
                    out = prefix;
                    break;
                }
                if end == 0 {
                    out.clear();
                    break;
                }
                end = end.saturating_sub(4);
            }
        }
        (
            out,
            Memory {
                goals,
                facts,
                checks,
                failures,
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
                token_cap,
                stop_before_id,
            } => {
                let cap = token_cap.unwrap_or(DEFAULT_BUDGET).clamp(1, MAX_BUDGET);
                self.token_limit = if let Some(limit) = std::env::var("PI_COMPACT_TOKENS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|v| *v > 0)
                {
                    limit.min(cap)
                } else if token_cap.is_some() {
                    budget(
                        entries.len()
                            + entries
                                .first()
                                .and_then(|e| e.pointer("/memory/evidence"))
                                .and_then(Value::as_array)
                                .map_or(0, |e| e.len() * 4),
                        entries
                            .iter()
                            .filter(|e| {
                                e["message"]["isError"] == false
                                    && e["outcome"]["changed"] != false
                                    && matches!(
                                        e["message"]["toolName"].as_str(),
                                        Some("edit" | "write")
                                    )
                            })
                            .count(),
                        cap,
                    )
                } else {
                    cap
                };
                let (summary, memory) = self.digest(&entries, stop_before_id.as_deref());
                let tokens = token_count(&summary);
                #[cfg(feature = "evaluation")]
                if !self.samples.is_empty() {
                    return json!({"summary":summary,"memory":memory,"tokens":tokens,"samples":std::mem::take(&mut self.samples)});
                }
                json!({"summary":summary,"memory":memory,"tokens":tokens})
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
                "tokenizer":tokenizer_name(),
                "model": if self.personal { "personal" } else { "bundled" },
                "token_limit":self.token_limit,
                "pinned_nodes": self.tree.len(),
            }),
        }
    }
}

fn serve() -> io::Result<()> {
    let mut state = State::new()?;
    decode_model(PUBLIC_MODEL)?;
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fast::start();
    state.personal = load_model()?;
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
    fn checks_become_stale_only_on_confirmed_mutations() -> io::Result<()> {
        let mut state = State::new()?;
        let (_,memory)=state.digest(&[
            json!({"message":{"role":"assistant","content":[{"type":"toolCall","id":"1","name":"bash","arguments":{"command":"cargo test"}}]}}),
            json!({"message":{"role":"toolResult","toolCallId":"1","toolName":"bash","isError":false}}),
            json!({"message":{"role":"assistant","content":[{"type":"toolCall","id":"2","name":"edit","arguments":{"path":"test.rs"}}]}}),
            json!({"message":{"role":"toolResult","toolCallId":"2","toolName":"edit","isError":true}}),
        ],None);
        assert!(!memory.checks[0].stale);
        let (summary,memory)=state.digest(&[
            json!({"memory":memory}),
            json!({"message":{"role":"assistant","content":[{"type":"toolCall","id":"3","name":"edit","arguments":{"path":"test.rs"}}]}}),
            json!({"message":{"role":"toolResult","toolCallId":"3","toolName":"edit","isError":false}}),
        ],None);
        assert!(memory.checks[0].stale);
        assert!(summary.contains("before later edits"));
        Ok(())
    }

    #[test]
    fn check_supersession_and_budget_bounds() -> io::Result<()> {
        let mut state = State::new()?;
        let mut entries = vec![];
        for (id, command, failed) in [
            ("a", "cargo test a", true),
            ("b", "cargo test b", false),
            ("c", "cargo test a", false),
        ] {
            entries.push(json!({"message":{"role":"assistant","content":[{"type":"toolCall","id":id,"name":"bash","arguments":{"command":command}}]}}));
            entries.push(json!({"message":{"role":"toolResult","toolCallId":id,"toolName":"bash","isError":failed}}));
        }
        let (_, memory) = state.digest(&entries, None);
        assert_eq!(memory.checks.len(), 2);
        assert!(!memory.checks[1].failed);
        assert_eq!(budget(4000, 100, 100_000), MAX_BUDGET);
        assert_eq!(budget(1, 1, 800), 800);
        let mut bad = PUBLIC_MODEL.to_vec();
        bad[100] ^= 1;
        assert!(decode_model(&bad).is_err());
        Ok(())
    }

    #[test]
    fn evidence_preserves_distinct_topics_before_repeated_details() {
        let mut items = vec![
            (
                1,
                "decision",
                "parse config failed src/code.rs".to_string(),
                1.0,
            ),
            (
                2,
                "decision",
                "parse config failed src/code.rs twice".to_string(),
                0.99,
            ),
            (
                3,
                "action",
                "lib/audio.rs sample rate 44100".to_string(),
                0.9,
            ),
        ];
        diversify(&mut items);
        assert_eq!(items[1].0, 3);
    }

    #[test]
    fn terminal_command_flags_survive() {
        let cmd = format!("cargo {} --features evaluation", "build ".repeat(100));
        let clipped = excerpt(&cmd, 80);
        assert!(clipped.starts_with("cargo"));
        assert!(clipped.ends_with("--features evaluation"));
        assert_eq!(clipped.chars().count(), 80);
    }

    #[test]
    fn exact_terms_and_token_budget_handle_dense_unicode() -> io::Result<()> {
        let text = "src/lib.rs error_1001 CODEPATH";
        let lower = text.to_ascii_lowercase();
        let words = terms(&lower).collect();
        assert_eq!(
            count_overlap("codepath src/lib.rs src/lib.rx", &words, &HashSet::new()),
            (2, 0)
        );
        let mut state = State::new()?;
        let rows = vec![json!({"message":{"role":"user","content":"🧬".repeat(320)}}); 20];
        let (digest, _) = state.digest(&rows, None);
        assert!(token_count(&digest) <= DEFAULT_BUDGET);
        assert!(digest.contains("🧬"));
        Ok(())
    }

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
        assert!(token_count(&summary) <= DEFAULT_BUDGET);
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
        assert!(token_count(&summary) <= DEFAULT_BUDGET);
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
