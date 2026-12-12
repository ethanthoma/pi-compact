import assert from "node:assert/strict";
import test from "node:test";
import { build_digest, format_digest } from "../index.js";

test("digest stays bounded and respects firstKeptEntryId across randomized branches", () => {
	for (let n = 0; n < 100; n++) {
		const entries = [];
		for (let i = 0; i < n; i++) {
			entries.push({
				id: `e${i}`,
				message: {
					role: i % 2 === 0 ? "user" : "assistant",
					content: i % 2 === 0
						? `goal ${i} ${"x".repeat(300)}`
						: [{ type: "text", text: `reply ${i}` }, { type: "toolCall", name: "edit", arguments: { path: `f${i}.rs` } }],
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
