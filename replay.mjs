// Replay saved branches without writing session data or invoking providers.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const adapter = process.env.REPLAY_ADAPTER ? pathToFileURL(process.env.REPLAY_ADAPTER) : "./index.js";
const { default: register } = await import(adapter);

const [, , since, ...paths] = process.argv;
const start = Date.parse(since);
if (!Number.isFinite(start) || !paths.length) throw new Error("Usage: node replay.mjs ISO_TIMESTAMP SESSION.jsonl ...");
const split = process.env.SPLIT;
if (split && !["train", "test", "validation"].includes(split)) throw new Error("Unknown split");
const training = process.env.PI_COMPACT_RANKER === "train";
if (training && split !== "train") throw new Error("Training requires SPLIT=train");
const sessions = new Set();
const cold = [];
let sampleCount = 0;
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
	const id = log[0].id;
	const bucket = Number.parseInt(id.slice(-6), 16) % 5;
	if (!Number.isInteger(bucket)) throw new Error("Invalid session identifier");
	const partition = bucket === 0 ? "test" : bucket === 1 ? "validation" : "train";
	if (log[0].parentSession || (split && partition !== split) || sessions.has(id)) continue;
	const hooks = {};
	register({ on: (key, handler) => { hooks[key] = handler; }, registerCommand() {}, registerTool() {} });
	let pins;
	const byId = new Map(log.map(e => [e.id, e]));
	try {
		for (const [index, event] of log.entries()) {
			if (event.type !== "compaction" || Date.parse(event.timestamp) < start) continue;
			const branchEntries = [];
			for (let e = byId.get(event.parentId); e && branchEntries.length < index; e = byId.get(e.parentId)) branchEntries.push(e);
			branchEntries.reverse();
			const currentPins = branchEntries.filter(e => e.customType === "pi-compact-tree").map(e => e.id).join(",");
			const fresh = pins !== currentPins;
			if (fresh) await hooks.session_start({}, { sessionManager: { getBranch: () => branchEntries } });
			pins = currentPins;
			sessions.add(id);
			const then = performance.now();
			const { compaction } = await hooks.session_before_compact({ branchEntries, preparation: event });
			const ms = performance.now() - then;
			const { summary } = compaction;
			const { tokens, samples, compact_v2: memory } = compaction.details;
			if (tokens > 5000 || summary.includes("### Prior Compaction Summary")) throw new Error("Invalid digest");
			if (fresh) cold.push(ms);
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
			if (training && future.size) {
				const goal = memory.goals.slice(-4).join(" ");
				for (const [features, text] of samples ?? []) {
					const overlap = [...words(text)].filter(w => future.has(w)).length;
					console.log(JSON.stringify([features, goal, text, overlap]));
					sampleCount++;
				}
			}
			rows.push({
				id, ms: fresh ? NaN : ms, tokens, length: [...summary].length, originalLength: original.length,
				before: recall(event.summary, future), after: recall(summary, future),
				beforeAtCap: recall(original.slice(0, 20000).join(""), future),
			});
			// Later boundaries consume the replayed checkpoint, not the historic summary.
			byId.set(event.id, { ...event, ...compaction, details: { compact_v2: memory } });
		}
	} finally {
		hooks.session_shutdown();
	}
}
if (training && !sampleCount) throw new Error("No training samples. Build with --features evaluation.");
if (!rows.length) throw new Error("No compactions in this window");
const mean = key => {
	const values = rows.map(row => row[key]).filter(Number.isFinite);
	return values.reduce((a, b) => a + b, 0) / values.length;
};
const bySession = [...sessions].map(id => {
	const scores = rows.filter(r => r.id === id && Number.isFinite(r.after));
	return scores.reduce((sum, row) => sum + row.after, 0) / scores.length;
}).filter(Number.isFinite);
console.error({
	split, sessions: sessions.size, sampleCount,
	meanSessionOverlap: bySession.reduce((a,b) => a+b,0) / bySession.length,
	maxTokens: rows.reduce((max, row) => Math.max(max, row.tokens ?? 0), 0),
	coldMs: cold.reduce((a,b) => a+b,0)/cold.length, meanTokens: mean("tokens"),
	count: rows.length,
	scorable: rows.filter(r => Number.isFinite(r.before)).length,
	meanCharsBefore: mean("originalLength"), meanCharsAfter: mean("length"), meanMs: mean("ms"),
	futureToolOverlapBefore: mean("before"), historicalPrefixOverlapAtCap: mean("beforeAtCap"),
	futureToolOverlapAfter: mean("after"),
});
