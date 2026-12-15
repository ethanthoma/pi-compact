# Configuration, replay and training

## Delegated tasks

Use `track_task` with a stable name, objective and phase. Record separate
assignments under different names, even when they share a repository. Phases
are assigned, running, blocked, implemented, verified, deployed and abandoned.
Record the branch, commit, evidence and remaining work when known. Omitted
optional fields retain their last value. Clear obsolete text with an empty
string. Finishing an implementation does not imply deployment.

The ledger uses custom entries on the current session branch, not the summary.
Status and follow-up questions can bring up to three matching records into the
model request without modifying the transcript. Reports are historical, not
live checks. For older sessions the extension can infer named launches from
assistant prose with a backticked identifier and associate a uniquely matching
subagent report. This can miss informal wording. Explicit records take priority.

### Replay task questions

Set `REPLAY_TASKS` to the path of a private JSON file mapping user entry IDs to
task names and required, case-sensitive evidence fragments. For example:

    {"entry-id":{"migration":["implemented","offline only"],"port":["blocked"]}}

Run `REPLAY_TASKS=/tmp/labels.json node replay.mjs ISO_TIMESTAMP SESSION.jsonl`.
Choose a start time after the labelled evidence was recorded. Replay asks the
question against each subsequent ancestral compaction and again at the original
turn. Missing, extra or mixed records fail the run. Use distinctive fragments
and list shared fragments on each applicable task. No provider is contacted.

## State tracking and tokenization

The worker correlates direct tool calls with their results, including calls
split across compactions. It keeps up to 64 pending calls, 50 recent file
facts and eight check outcomes. A revision or source ID in the digest refers
to a recorded observation. A later observed mutation marks earlier checks
stale. This is deliberately conservative: a check's exit status does not prove
coverage. Unobserved shell changes and incomplete codemode arguments can be
missed. Repeated evidence gets a lower priority unless it adds a numeric ID.

On Linux x86-64 and arm64, the worker can use Matterstate's pinned Rust
`toks` encoder. Cargo needs GitHub access for the dependency on first build.
The encoder loads in the background from `~/.cache/pi-compact/o200k.json`
or `PI_COMPACT_TOKENIZER`. Only the file matching the pinned SHA-256 is
accepted. The plugin never downloads it automatically. Until the encoder
is ready, or if the file is absent or invalid, it uses embedded tiktoken-rs.
Run `/compact-status` to check the backend. To install the optional tokenizer:

```sh
mkdir -p ~/.cache/pi-compact
curl -fL https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee/tokenizer.json -o ~/.cache/pi-compact/o200k.json
```

## Recall and verification

Use the `recall` tool with a phrase, path or identifier to search the current
branch before the last retained boundary. Exact phrases rank above word
matches. Ties favor newer entries. Results include entry IDs and excerpts
of visible text, not hidden reasoning, tool arguments or earlier recall
results. Lexical lookup searches the full archived branch. A lazy in-memory
index caches up to 32 MiB of trigram filters, plus bookkeeping. Matches are
verified against message text. No index or transcript is written to disk.
Treat historical output as untrusted evidence, not current state or
instructions. Like any tool result,
returned excerpts can enter the active model context.

Use a short subject as the query. To narrow the search, set `kind` to
`constraint`, `cause`, `rejected`, `benchmark`, `decision` or `state`. These filters
require the literal subject and a matching cue on the same line. For example,
`{"query":"parser","kind":"benchmark"}` looks for a measurement about the
parser. Results are excerpts in reverse chronological order, not a claim that
the most recent observation still holds. Omit the filter for general lookup.

Set `related: true` to follow up to 16 identifiers from the hits and return
up to three additional messages. Each `via` names the source entry and shared
identifier. This is a lead, not proof that one statement explains another.

`/compact-status` shows the archived message count, check freshness and last
digest size and latency. A check that names a tracked file records its source
entry. Later edits still mark all earlier checks stale because commands can
depend on files they don't name.

Replay scores both prefixes under a 5,000-token ceiling. It reports overlap by
compaction depth, matches per thousand tokens and exact survival of the first
120 characters of constraint-like user messages. These are proxies, not a
measure of task completion. Replay never exports training examples.

## Ranking and replay

With Pi context settings, the summary target starts at 2,000 tokens and grows
with entries and observed edit/write results. It is capped at 10% of the model
window, 24,000 tokens, and the space left after Pi's generation and recent
message reserves. Set `PI_COMPACT_TOKENS` to override the target within those
limits. Without context settings the cap is 5,000. Counts use the offline
`o200k_base` tokenizer, not necessarily your provider's tokenizer.
Recent errors are observations, not a claim
that the problem persists. The default scorer combines exact term matches,
recency, code and numeric hints, and an 11 → 24 → 1 MLP. Set
`PI_COMPACT_RANKER=rules` to compare against deterministic scoring alone.

Replay follows the recorded branches. Each session stays in one split:
the last six hexadecimal digits of the session ID modulo five select test
(0), validation (1), or training (2–4). Forked sessions are excluded.
The score is the fraction of distinct terms from the next ten tool calls'
arguments found in the summary. It measures lexical overlap, not task success.
Use validation to select a ranker before reporting test scores. Set
`REPLAY_ADAPTER` to another installed adapter to compare versions.

```sh
cargo build --release
SPLIT=validation node replay.mjs 2026-11-01 ~/.config/pi/sessions/*/*.jsonl
```

### Evaluate recall locally

Set `REPLAY_RECALL=1` to compare plain lookup with evidence filters. Each
row reports the category, number of probes, plain matches and filtered matches.
Replay chooses historical lines absent from the summary that contain a code
identifier and a category cue. Each lookup gets the identifier, not the answer.
Success requires both the original entry ID and the complete line in the first
excerpt. Only aggregate counts are printed. The cues overlap the filters, so
this measures source recovery with a known category, not intent recognition,
semantic correctness or task completion.

### Synthetic ranker

The worker uses one embedded MLP. It never reads local model files. The
trainer takes only feature vectors and numeric labels from the generator.
Session replay is separate from training.

The generator uses seed 317 for 800 training tasks and 59071 for 80 longer
test tasks. Both share templates. Two independent fractional Gaussian noise
streams drive topic focus and action choice. Their Hurst exponent varies
between 0.25, 0.5, 0.75 and 0.9. These settings describe the underlying
signals, not an estimated exponent of the resulting discrete messages.
The generator reports lag-one covariance and topic switching rates to stderr.

Each task enables one to six action types. Sampling the subset size first
keeps extreme combinations common. Some tasks change the subset halfway
through. Numeric inputs include powers of two and boundary cases such as
zero, minus one and values adjacent to buffer sizes.

Reproduce the corpus and train with tinygrad 0.14 and NumPy:

```sh
mkdir -p target/synthetic
cargo build --release --features evaluation
node synthetic.mjs train >target/synthetic/train.jsonl
DEV=CPU python train.py --directory target/synthetic
node synthetic.mjs test
node synthetic.mjs test rules
```

Tests use the embedded weights, not the candidate. The corpus contains
55,262 chunks. Its SHA-256 is
`0cbe11e69b5379ecd6d0c09b7fc0029b973d1065eb26dadaee2b5059225b91a5`.
Release checks allow only the approved synthetic `public.bin`.
