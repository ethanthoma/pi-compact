import assert from "node:assert/strict";
import test from "node:test";
import { build_digest, format_digest, frecency_score, prune_messages, render_context_tree } from "../index.js";

test("digest stays bounded and respects firstKeptEntryId across randomized branches", () => {
	for (let n = 0; n < 100; n++) {
		const entries = [];
		for (let i = 0; i < n; i++) {
			entries.push({
				id: `e${i}`,
				message: {
					role: i % 2 === 0 ? "user" : "assistant",
					content:
						i % 2 === 0
							? `goal ${i} ${"x".repeat(300)}`
							: [
									{ type: "text", text: `reply ${i}` },
									{ type: "toolCall", name: "edit", arguments: { path: `f${i}.rs` } },
								],
				},
			});
		}
		const cut = n > 5 ? `e${Math.floor(n / 2)}` : undefined;
		const digest = build_digest(entries, cut);
		const text = format_digest(digest);
		assert.ok(text.length <= 12_000, "summary must stay within 12k chars");
		if (cut) assert.equal(digest.entry_count, Math.floor(n / 2));
	}
});

test("prune_messages deduplicates superseded reads, trims old bash output, and preserves recent turns", () => {
	const messages = [
		{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "src/a.rs" } }] },
		{ role: "toolResult", toolCallId: "c1", isError: false, content: [{ type: "text", text: "A".repeat(2000) }] },
		{ role: "assistant", content: [{ type: "toolCall", id: "c2", name: "bash", arguments: { command: "cargo test" } }] },
		{ role: "toolResult", toolCallId: "c2", isError: false, content: [{ type: "text", text: "B".repeat(10000) }] },
		// 8 recent messages that must never be pruned
		{ role: "assistant", content: [{ type: "toolCall", id: "c3", name: "read", arguments: { path: "src/a.rs" } }] },
		{ role: "toolResult", toolCallId: "c3", isError: false, content: [{ type: "text", text: "NEW_A".repeat(500) }] },
		{ role: "user", content: "next" },
		{ role: "assistant", content: [{ type: "text", text: "ok" }] },
		{ role: "user", content: "next2" },
		{ role: "assistant", content: [{ type: "text", text: "ok2" }] },
		{ role: "user", content: "next3" },
		{ role: "assistant", content: [{ type: "text", text: "ok3" }] },
	];

	const res = prune_messages(messages);
	assert.equal(res.changed, true);
	assert.ok(res.chars_saved > 9000);
	assert.match(res.messages[1].content[0].text, /pruned superseded read of src\/a\.rs/);
	assert.match(res.messages[3].content[0].text, /pruned \d+ chars from old bash output/);
	// Latest read inside recent window is untouched
	assert.equal(res.messages[5].content[0].text, "NEW_A".repeat(500));

	// Second pass is idempotent (changed === false, preserving prompt cache)
	const second = prune_messages(res.messages);
	assert.equal(second.changed, false);
});

test("frecency_score decays with age and cools finished scopes", () => {
	const hot = { scope: "auth/oauth", notes: ["use dpop"], hits: 3, last_turn: 10, done: false };
	const cold = { scope: "auth/old", notes: ["tried basic"], hits: 3, last_turn: 10, done: true };
	const stale = { scope: "build/nix", notes: ["flake"], hits: 1, last_turn: 0, done: false };
	assert.ok(frecency_score(hot, 12) > frecency_score(cold, 12));
	assert.ok(frecency_score(hot, 12) > frecency_score(stale, 12));
	const tree = new Map([[hot.scope, hot], [cold.scope, cold], [stale.scope, stale]]);
	const rendered = render_context_tree(tree, 12, 2);
	assert.equal(rendered.length, 2);
	assert.ok(rendered.some((l) => l.includes("auth/oauth")));
});
