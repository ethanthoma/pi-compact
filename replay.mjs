// Replay saved branches without writing session data or invoking providers.
import { CompactWorker } from "./index.js";
const scorer = new CompactWorker();
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const adapter = process.env.REPLAY_ADAPTER ? pathToFileURL(process.env.REPLAY_ADAPTER) : "./index.js";
const { default: register } = await import(adapter);

const [, , since, ...paths] = process.argv;
const start = Date.parse(since);
if (!Number.isFinite(start) || !paths.length) throw new Error("Usage: node replay.mjs ISO_TIMESTAMP SESSION.jsonl ...");
// Optional private labels: query entry ID -> task name -> required evidence strings.
// Replay the actual context hook at every preceding checkpoint, never future turns.
if (process.env.REPLAY_TASKS) {
	const labels = JSON.parse(readFileSync(process.env.REPLAY_TASKS, "utf8"));
	let checked = 0;
	for (const path of paths) {
		const entries = readFileSync(path, "utf8").trimEnd().split("\n").map(line => JSON.parse(line));
		const byId = new Map(entries.map(e => [e.id, e]));
		const hooks = {};
		register({ on(key, handler) { hooks[key] = handler; }, registerCommand() {}, registerTool() {} });
		try {
			for (const [id, expected] of Object.entries(labels)) {
				const question = byId.get(id);
				if (question?.message?.role !== "user") continue;
				const branch = [];
				for (let e = question; e && branch.length < entries.length; e = byId.get(e.parentId)) branch.push(e);
				branch.reverse();
				let checkpoints = 0;
				for (const [i, e] of branch.entries()) {
					if (e !== question && (e.type !== "compaction" || Date.parse(e.timestamp) < start)) continue;
					const ctx = { sessionManager: { getBranch: () => branch.slice(0, i + 1) } };
					const result = await hooks.context({ messages: [question.message] }, ctx);
					const recall = result?.messages.find(m => m.customType === "pi-task-recall");
					const tasks = recall ? JSON.parse(recall.content.split("\n")[1]) : [];
					if (tasks.length !== Object.keys(expected).length) throw new Error("Unexpected task count at " + e.id);
					for (const [name, required] of Object.entries(expected)) {
						const task = tasks.find(t => t.task === name);
						if (!task || !required.every(term => JSON.stringify(task).includes(term))) throw new Error("Missing task evidence at " + e.id);
						for (const [other, terms] of Object.entries(expected)) {
							if (other !== name && terms.some(term => !required.includes(term) && JSON.stringify(task).includes(term))) throw new Error("Mixed tasks at " + e.id);
						}
					}
					if (e.type === "compaction") checkpoints++;
				}
				if (!checkpoints) throw new Error("No compaction checkpoints in range");
				console.log({ checkpoints, tasks: Object.keys(expected).length });
				checked++;
			}
		} finally { hooks.session_shutdown(); }
	}
	if (!checked || checked !== Object.keys(labels).length) throw new Error("Missing or duplicate task queries");
	process.exit(0);
}
const split = process.env.SPLIT;
if (split && !["train", "test", "validation"].includes(split)) throw new Error("Unknown split");
const evaluateRecall = process.env.REPLAY_RECALL === "1";

// Build source-labelled probes independently of the tool's matching rules.
// Use an identifier as the question, never the recorded answer or future calls.
const labels = {
	constraint: /\b(?:must not|never|do not|only use|don't)\b/i,
	cause: /\b(?:root cause|because|due to)\b/i,
	rejected: /\b(?:rejected|reverted|ruled out)\b/i,
	decision: /\b(?:decided|chose|switched to)\b/i,
	benchmark: /\d+\.?\d*\s*(?:ms|seconds?|MiB|GiB)\b/i,
	state: /\b(?:now uses|replaced|removed|installed)\b/i,
};
const probes = new Map();
async function measureRecall(tool, branch, cut, prefix) {
	const ctx = { sessionManager: { getBranch: () => branch } };
	const found = new Set();
	for (let i = cut - 1; i >= 0 && found.size < Object.keys(labels).length; i--) {
		const { id, message } = branch[i];
		if (!["assistant", "user"].includes(message?.role)) continue;
		const blocks = typeof message.content === "string" ? [{ type: "text", text: message.content }] : message.content;
		for (const block of blocks) {
			if (block.type !== "text") continue;
			for (const raw of block.text.split("\n")) {
				const line = raw.trim();
				if (line.length < 20 || line.length > 300 || prefix.includes(line)) continue;
				const query = line.match(/\b[a-z][\w-]*(?:[./_-][a-z][\w-]*)+\b/i)?.[0];
				if (!query || query.length > 128) continue;
				for (const [kind, pattern] of Object.entries(labels)) {
					if (found.has(kind) || !pattern.test(line)) continue;
					found.add(kind);
					const key = JSON.stringify([id, kind, query]);
					if (probes.has(key)) continue;
					const matched = async filter => {
						const { details } = await tool.execute("replay", { query, kind: filter, limit: 1 }, null, null, ctx);
						return details.hits.some(hit => hit.id === id && hit.excerpt.includes(line));
					};
					probes.set(key, { kind, lexical: await matched(), typed: await matched(kind) });
				}
			}
		}
	}
}

const sessions = new Set();
const cold = [];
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
	if (typeof id !== "string" || !/[0-9a-f]{6}$/i.test(id)) continue;
	const bucket = Number.parseInt(id.slice(-6), 16) % 5;
	const partition = bucket === 0 ? "test" : bucket === 1 ? "validation" : "train";
	if (log[0].parentSession || (split && partition !== split) || sessions.has(id)) continue;
	const hooks = {};
	let recallTool;
	register({ on: (key, handler) => { hooks[key] = handler; }, registerCommand() {}, registerTool(tool) {
		if (tool.name === "recall") recallTool = tool;
	} });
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
			const { tokens, compact_v2: memory } = compaction.details;
			if (tokens > 5000 || summary.includes("### Prior Compaction Summary")) throw new Error("Invalid digest");
			if (fresh) cold.push(ms);
			const original = [...event.summary];
			const capped = text => scorer.call({ operation: "score_prefix", text });
			const candidate = await capped(summary);
			const historic = await capped(event.summary);
			const previous = branchEntries.filter(e => e.type === "compaction");
			const cut = branchEntries.findIndex(e => e.id === event.firstKeptEntryId);
			const constraints = new Set();
			for (const { message } of branchEntries.slice(0, cut)) {
				if (message?.role !== "user") continue;
				const text = typeof message.content === "string" ? message.content : message.content.filter(b => b.type === "text").map(b => b.text).join(" ");
				const normalized = text.replace(/\s+/g, " ").trim();
				if (/\b(must|don't|never|do not|only|always|instead|without) /i.test(normalized)) constraints.add(normalized.slice(0, 120));
			}
			const next = [];
			const horizon = 10;
			let parent = event.id;
			for (const item of log.slice(index + 1)) {
				if (item.parentId !== parent || item.type === "compaction" || next.length >= horizon) break;
				parent = item.id;
				if (item.message?.role !== "assistant") continue;
				if (!Array.isArray(item.message.content)) continue;
				for (const block of item.message.content) {
					if (next.length >= horizon) break;
					if (block.type === "toolCall") next.push(JSON.stringify(block.arguments));
				}
			}
			const future = words(next.join(" "));
			if (evaluateRecall) await measureRecall(recallTool, [...branchEntries, event], cut, candidate.prefix);
			const wordsInCandidate = words(candidate.prefix);

			rows.push({
				id, ms: fresh ? NaN : ms, tokens: candidate.tokens, length: [...summary].length, originalLength: original.length,
				before: recall(event.summary, future), after: recall(candidate.prefix, future),
				beforeAtCap: recall(historic.prefix, future),
				depth: previous.length + 1,
				constraints: [...constraints].filter(c => candidate.prefix.includes(c)).length / constraints.size,
				hitsPerK: [...future].filter(w => wordsInCandidate.has(w)).length * 1000 / candidate.tokens,
			});
			// Later boundaries consume the replayed checkpoint, not the historic summary.
			byId.set(event.id, { ...event, ...compaction, details: { compact_v2: memory } });
		}
	} finally {
		hooks.session_shutdown();
	}
}
scorer.close();
if (!rows.length) throw new Error("No compactions in this window");
const mean = key => {
	const values = (Array.isArray(key) ? key : rows.map(row => row[key])).filter(Number.isFinite);
	return values.reduce((a, b) => a + b, 0) / values.length;
};
if (evaluateRecall) {
	for (const kind of Object.keys(labels)) {
		const cases = [...probes.values()].filter(probe => probe.kind === kind);
		console.error(kind, cases.length, cases.filter(p => p.lexical).length, cases.filter(p => p.typed).length);
	}
}
const bySession = [...sessions].map(id => {
	const scores = rows.filter(r => r.id === id && Number.isFinite(r.after));
	return scores.reduce((sum, row) => sum + row.after, 0) / scores.length;
}).filter(Number.isFinite);
console.error({
	split, sessions: sessions.size,
	meanSessionOverlap: bySession.reduce((a,b) => a+b,0) / bySession.length,
	maxTokens: rows.reduce((max, row) => Math.max(max, row.tokens ?? 0), 0),
	constraintPrefixSurvival: mean(rows.map(r => r.constraints)),
	futureTermsPerK: mean(rows.map(r => r.hitsPerK)),
	depthBands: [[1,1],[2,4],[5,9],[10,Infinity]].map(([min,max]) => {
		const band = rows.filter(r => r.depth >= min && r.depth <= max && Number.isFinite(r.after));
		return { min, count: band.length, overlap: mean(band.map(r => r.after)) };
	}),
	coldMs: cold.reduce((a,b) => a+b,0)/cold.length, meanTokens: mean("tokens"),
	count: rows.length,
	scorable: rows.filter(r => Number.isFinite(r.before)).length,
	meanCharsBefore: mean("originalLength"), meanCharsAfter: mean("length"), meanMs: mean("ms"),
	futureToolOverlapBefore: mean("before"), historicalPrefixOverlapAtCap: mean("beforeAtCap"),
	futureToolOverlapAfter: mean("after"),
});
