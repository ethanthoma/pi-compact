# pi-compact

[![npm version](https://img.shields.io/npm/v/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=277dff)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![npm downloads](https://img.shields.io/npm/dm/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=00ae6b)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![license](https://img.shields.io/npm/l/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=875afb)](./LICENSE-MIT)

Local extractive compaction for the Pi coding agent.

Stores structured memory in Pi's compaction details. The next pass processes
entries from the previous retained boundary, without nesting old summaries.
The digest reserves space for recent user requests, assistant state, pins,
confirmed file operations, monitor states, and selected tool evidence. File
tracking covers successful direct calls and complete codemode arguments, not
shell side effects. Manual `/compact <instructions>` uses Pi's LLM compaction.

## Install

```sh
pi install npm:@ethanthoma/pi-compact
```

The npm package compiles its worker binaries locally with Cargo. Install a
current Rust toolchain and a C compiler first. If your npm policy blocks install
scripts, run `npm run build` in the installed package directory, then reload Pi.

## Usage

Runs automatically on threshold/overflow compaction. Use `/compact-status` to
check how many instant compactions have been handled in the current session.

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
`PI_COMPACT_RANKER` to `rules`, `mlp`, `encoder`, or `both` for comparisons.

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

### Bundled and personal models

The package includes trained weights. The bundled MLP and quantized encoder
come from 56,139 generated chunks (800 synthetic tasks, seed 317). They were
trained from scratch, without loading any personal recordings or checkpoints.
The synthetic benchmark uses a different seed but shares the task templates.

The worker reads an optional local override from
`~/.local/share/pi-compact/models/personal.bin`. Set `PI_COMPACT_MODEL` to an
absolute path for another model, or to an empty string to force the bundled
model. Reload Pi after changes. `/compact-status` reports which model is in use.
The worker validates the format, length, SHA-256 checksum, and finite parameter
values. Only use trusted models. A checksum is not a signature.

To reproduce the public training data from a clean checkout:

```sh
mkdir -p target/synthetic
cargo build --release --features evaluation
node synthetic.mjs train >target/synthetic/train.jsonl
DEV=CPU python train.py --directory target/synthetic
node synthetic.mjs test
```

The test exercises the embedded model, not the newly generated candidate.
The public corpus SHA-256 is
`695d5c078542102b91b0e164801a8ca0cfa48b73679863d472eef65d403ccfc4`.
Release checks allow only the approved `public.bin`. Never replace that file
with a private candidate or add private model files to Git or Nix inputs.

### Private retraining

The intermediate JSONL contains private session text. Keep it local and remove
it after training. The CPU trainer uses tinygrad 0.14 and NumPy. It writes
`target/eval/candidate.bin`, not the active weights. To evaluate a candidate,
set `PI_COMPACT_MODEL` to its absolute path before starting Pi.

```sh
umask 077
mkdir -p target/eval
cargo build --release --features evaluation
SPLIT=train PI_COMPACT_RANKER=train node replay.mjs 2026-11-01 ~/.config/pi/sessions/*/*.jsonl >target/eval/train.jsonl
DEV=CPU python train.py
```

## License

Dual-licensed under [MIT](./LICENSE-MIT) or [Apache-2.0](./LICENSE-APACHE).
