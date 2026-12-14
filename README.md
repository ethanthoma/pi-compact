# pi-compact

[![npm version](https://img.shields.io/npm/v/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=277dff)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![npm downloads](https://img.shields.io/npm/dm/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=00ae6b)](https://www.npmjs.com/package/@ethanthoma/pi-compact)
[![license](https://img.shields.io/npm/l/%40ethanthoma%2Fpi-compact?style=flat-square&labelColor=0f111a&color=875afb)](./LICENSE-MIT)

Instant, zero-stall async background compaction for the Pi coding agent.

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

## License

Dual-licensed under [MIT](./LICENSE-MIT) or [Apache-2.0](./LICENSE-APACHE).
