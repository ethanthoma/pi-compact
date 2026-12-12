# pi-compact

[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-875afb?style=flat-square&labelColor=0f111a)](./LICENSE-MIT)

Instant, zero-stall async background compaction for Pi. Pre-computes a bounded
structured digest of goals, modified files, recent actions, and latest state
after each turn so automatic compaction finishes in milliseconds instead of
stalling for ~2 minutes. Manual `/compact <instructions>` still uses Pi's
full LLM compaction.
