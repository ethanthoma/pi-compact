// Replay saved branches without writing session data or invoking providers.
import { readFileSync } from "node:fs";
import register from "./index.js";

const [, , since, ...paths] = process.argv;
const start = Date.parse(since);
if (!Number.isFinite(start) || !paths.length) throw new Error("Usage: node replay.mjs ISO_TIMESTAMP SESSION.jsonl ...");
const rows = [];
function words(text) {
	return new Set(text.toLowerCase().match(/[a-z0-9_./-]{5,}/g) ?? []);
}
function recall(summary, future) {
	const tokens = words(summary);
	return [...future].filter(word => tokens.has(word)).length / future.size;
}
for (const path of paths) {
	const log = readFileSync(path, "utf8").trimEnd().split("\n").map(line => JSON.parse(line));
	const byId = new Map(log.map(e => [e.id, e]));
	for (const [index, event] of log.entries()) {
		if (event.type !== "compaction" || Date.parse(event.timestamp) < start) continue;
		const branchEntries = [];
		for (let e = byId.get(event.parentId); e && branchEntries.length < index; e = byId.get(e.parentId)) branchEntries.push(e);
		branchEntries.reverse();
		const hooks = {};
		register({ on: (key, handler) => { hooks[key] = handler; }, registerCommand() {}, registerTool() {} });
		try {
			await hooks.session_start({}, { sessionManager: { getBranch: () => branchEntries } });
			const then = performance.now();
			const { compaction } = await hooks.session_before_compact({ branchEntries, preparation: event });
			const ms = performance.now() - then;
			const { summary } = compaction;
			if ([...summary].length > 20000 || summary.includes("### Prior Compaction Summary")) throw new Error("Invalid digest");
			const original = [...event.summary];
			const next = [];
			let parent = event.id;
			for (const item of log.slice(index + 1)) {
				if (item.parentId !== parent || item.type === "compaction" || next.length >= 10) break;
				parent = item.id;
				if (item.message?.role !== "assistant") continue;
				if (!Array.isArray(item.message.content)) continue;
				for (const block of item.message.content) {
					if (next.length >= 10) break;
					if (block.type === "toolCall") next.push(JSON.stringify(block.arguments));
				}
			}
			const future = words(next.join(" "));
			rows.push({
				ms, length: [...summary].length, originalLength: original.length,
				before: recall(event.summary, future), after: recall(summary, future),
				beforeAtCap: recall(original.slice(0, 20000).join(""), future),
			});
			// Later boundaries consume the replayed checkpoint, not the historic summary.
			byId.set(event.id, { ...event, ...compaction });
		} finally {
			hooks.session_shutdown();
		}
	}
}
if (!rows.length) throw new Error("No compactions in this window");
const mean = key => {
	const values = rows.map(row => row[key]).filter(Number.isFinite);
	return values.reduce((a, b) => a + b, 0) / values.length;
};
console.log({
	count: rows.length,
	scorable: rows.filter(r => Number.isFinite(r.before)).length,
	meanCharsBefore: mean("originalLength"), meanCharsAfter: mean("length"), meanMs: mean("ms"),
	futureToolOverlapBefore: mean("before"), historicalPrefixOverlapAtCap: mean("beforeAtCap"),
	futureToolOverlapAfter: mean("after"),
});
