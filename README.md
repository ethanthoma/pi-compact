# pi-compact

Pi keeps recent messages and replaces older ones with a local summary of your
requests, decisions, file changes and checks. Automatic compaction makes no
model API calls. Use `/compact <instructions>` for Pi’s model-generated summary.

## Install

Install a current Rust toolchain and C compiler, then run:

```sh
pi install npm:@ethanthoma/pi-compact
```

If npm blocks install scripts, run `npm run build` in the installed package
and reload Pi.

## Usage

Compaction runs automatically. Use `/compact-status` to see the active model,
token budget and last compaction time.

- Ask Pi to pin a constraint or decision with `pin_context`.
- Ask Pi to `recall` earlier messages on the current branch. Set `related: true`
  to follow shared identifiers or `kind: "benchmark"` to find measurements.
  Returned excerpts can enter the model context.

The bundled ranker was trained on synthetic data. See the [guide](https://github.com/ethanthoma/pi-compact/blob/main/GUIDE.md)
for configuration, replay and synthetic training.

## License

Dual-licensed under [MIT](./LICENSE-MIT) or [Apache-2.0](./LICENSE-APACHE).
