# pi-compact

[![npm version](https://img.shields.io/npm/v/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=277dff)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![npm downloads](https://img.shields.io/npm/dm/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=00ae6b)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![license](https://img.shields.io/npm/l/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=875afb)](./LICENSE-MIT)

Instant, zero-stall async background compaction for the Pi coding agent.

Pre-computes a bounded structured digest of user goals, modified files, recent
actions, and latest assistant state after each turn so automatic compaction
finishes in milliseconds instead of stalling for ~2 minutes. Manual
`/compact <instructions>` still uses Pi's full LLM compaction.

## Install

```sh
pi install npm:@ethanthoma/pi-compact
```

## Usage

Runs automatically on threshold/overflow compaction. Use `/compact-status` to
check how many instant compactions have been handled in the current session.

## License

Dual-licensed under [MIT](./LICENSE-MIT) or [Apache-2.0](./LICENSE-APACHE).
