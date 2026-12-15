// Only generated strings enter this corpus. No session, repository, or network input.
import register from "./index.js";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";

const train = process.argv[2] === "train";
const worker = spawn("target/release/pi-compact", [], {
	env: { PI_COMPACT_RANKER: train ? "train" : process.argv[3] ?? "mlp" },
	stdio: ["pipe", "pipe", "inherit"],
});

const replies = createInterface({ input: worker.stdout })[Symbol.asyncIterator]();
let seed = train ? 317 : 59071;
function random(n) {
	seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
	return Math.floor(seed * n / 4294967296);
}
// Fractional Gaussian noise: factor the covariance once per H and reuse its
// leading rows for shorter sessions. This is offline corpus generation only.
const factors = new Map();
function activity(hurst, count) {
	if (!factors.has(hurst)) {
		const rows = [];
		const power = lag => Math.abs(lag) ** (2 * hurst);
		for (let i = 0; i < 300; i++) {
			const row = new Float64Array(i + 1);
			rows.push(row);
			for (let j = 0; j <= i; j++) {
				const lag = i - j;
				let value = (power(lag + 1) - 2 * power(lag) + power(lag - 1)) / 2;
				for (let k = 0; k < j; k++) value -= row[k] * rows[j][k];
				row[j] = i === j ? Math.sqrt(value) : value / rows[j][j];
			}
			assert(row[i] > 0);
		}
		factors.set(hurst, rows);
	}
	const noise = Array.from({ length: count }, () => {
		const unit = () => (random(2 ** 32) + 0.5) / 2 ** 32;
		return Math.sqrt(-2 * Math.log(unit())) * Math.cos(2 * Math.PI * unit());
	});
	return factors.get(hurst).slice(0, count).map(row => row.reduce((v, weight, i) => v + weight * noise[i], 0));
}

function swarm(size) {
	const kinds = [0, 1, 2, 3, 4, 5];
	for (let i = kinds.length - 1; i > 0; i--) {
		const j = random(i + 1);
		[kinds[i], kinds[j]] = [kinds[j], kinds[i]];
	}
	return kinds.slice(0, size);
}

const regimes = [0.25, 0.5, 0.75, 0.9];
const profiles = regimes.map(h => ({ h, pairs: 0, product: 0, switches: 0, retained: 0, required: 0 }));
// Gaussian quantiles keep marginal event probabilities nearly uniform.
const cuts = [
	[], [], [0], [-0.431, 0.431], [-0.674, 0, 0.674],
	[-0.842, -0.253, 0.253, 0.842], [-0.967, -0.431, 0, 0.431, 0.967],
];
const boundaries = [0, 1, -1, 255, 256, 257, 4095, 4096, 4097, 2147483647, 4294967295];

const topics = ["parser", "catalog", "cache", "journal", "layout", "queue", "schema", "render", "audio", "filter", "ledger", "codec"];
const assistant = text => ({ message: { role: "assistant", content: [{ type: "text", text }] } });
const result = (text, isError) => ({ message: { role: "toolResult", toolName: "bash", content: text, isError } });
try {
	for (let id = 1; id <= (train ? 800 : 80); id++) {
		const topic = topics[random(topics.length)];
		const route = `src/${topic}_${random(90)}.rs`;
		const goal = `Fix ${topic} in ${route} without changing the public interface`;
		const entries = [{ message: { role: "user", content: goal } }];
		const need = new Map();
		const count = train ? 40 + random(60) : 300;
		const profile = profiles[(id - 1) % profiles.length];
		const focus = activity(profile.h, count);
		const actions = activity(profile.h, count);
		// Balance the number of enabled features rather than flipping six coins.
		const size = 1 + Math.floor((id - 1) / profiles.length) % 6;
		let enabled = swarm(size);
		const shift = random(2) ? Math.floor(count / 2) : -1;
		const threshold = [-0.5, 0, 0.67, 1.25][random(4)];
		const distractor = topics[(topics.indexOf(topic) + 1 + random(topics.length - 1)) % topics.length];
		for (let i = 0; i < count; i++) {
			if (i === shift) enabled = swarm(1 + random(6));
			const relevant = focus[i] > threshold;
			if (i > 0) {
				profile.product += focus[i] * focus[i - 1];
				profile.pairs++;
				profile.switches += Number(relevant !== (focus[i - 1] > threshold));
			}
			const module = relevant ? topic : distractor;
			const path = relevant ? route : `src/${module}_${random(90)}.rs`;
			const key = `case_${id}_${i}`;
			const limit = random(2) ? boundaries[random(boundaries.length)] : 2 ** random(16);
			const kind = enabled[cuts[enabled.length].filter(cut => actions[i] > cut).length];
			const messages = [
				assistant(`Root cause: ${module} lost ${key} above ${limit} items in ${path}.`),
				result(`${key} failed: ${path} expected ${limit}, got ${limit + 1}`, true),
				assistant(`Keep ${module} invariant ${key}: ${path} must preserve ordering at ${limit}.`),
				result(`inspected ${path}: ${key} (${limit} bytes)`, false),
				assistant(`Checking ${key} next.`),
				{ message: { role: "assistant", content: [{ type: "toolCall", name: "bash", arguments: { command: `cargo test ${module} -- ${key} --exact` } }] } },
			];
			entries.push(messages[kind]);
			// The generated follow-up requires the root cause, failing case, invariant or exact rerun.
			if (relevant && ![3, 4].includes(kind)) need.set(key, [5, 3, 5, 0, 0, 2][kind]);
		}
		worker.stdin.write(JSON.stringify({ id, request: { operation: "digest", entries } }) + "\n");
		const reply = JSON.parse((await replies.next()).value);
		assert.equal(reply.ok, true);
		assert.equal(reply.id, id);
		const { samples, summary, tokens } = reply.value;
		assert(tokens <= 5000);
		if (train) {
			assert.equal(samples.length, count);
			for (const [features, text] of samples) {
				const key = text.match(/case_\d+_\d+/)[0];
				console.log(JSON.stringify([features, need.get(key) ?? 0]));
			}
		} else {
			const seen = new Set(summary.match(/case_\d+_\d+/g));
			for (const key of need.keys()) profile.retained += Number(seen.has(key));
			profile.required += need.size;
		}
	}
	if (!train) {
		const tools = new Map();
		const hooks = {};
		register({ registerTool: tool => tools.set(tool.name, tool), registerCommand() {}, appendEntry() {}, on(name, callback) { hooks[name] = callback; } });
		const pin = note => tools.get("pin_context").execute("pin", { scope: "test", note });
		assert.equal((await pin("🚀".repeat(768))).isError, false);
		await assert.rejects(pin("x".repeat(769)), /at most 768/);
		const lookup = async branch => (await tools.get("recall").execute("test", { query: "build result" }, null, null,
			{ sessionManager: { getBranch: () => branch } })).details.hits.map(h => h.id);
		const message = (id, content, role = "user", toolName) => ({ type: "message", id, message: { role, content, toolName } });
		const branch = [message("exact", "build result"), message("partial", "build"),
			message("private", [{ type: "thinking", thinking: "build result" }], "assistant"),
			message("nested", "build result", "toolResult", "recall"), message("kept", "build result")];
		assert.deepEqual(await lookup(branch), []);
		assert.deepEqual(await lookup([...branch, { type: "compaction", firstKeptEntryId: "kept" }]), ["exact", "partial"]);
		assert.deepEqual(await lookup([...branch, { type: "compaction", firstKeptEntryId: "missing" }]), []);
		const boundary = { type: "compaction", firstKeptEntryId: "kept" };
		const old = message("old", "x".repeat(17 * 4096 - 3) + "build result");
		const huge = message("noise", "noise".repeat(1_700_000));
		const kept = message("kept", "build result");
		assert.deepEqual(await lookup([old, huge, kept, boundary]), ["old"]);
		assert.deepEqual(await lookup([huge, kept, boundary]), []);
		assert.deepEqual(await lookup([old, huge, kept, boundary]), ["old"]);
		const controller = new AbortController();
		controller.abort();
		await assert.rejects(tools.get("recall").execute("test", { query: "build" }, controller.signal, null,
			{ sessionManager: { getBranch: () => [huge, kept, boundary] } }), { name: "AbortError" });
		const lookupRelated = async (query, entries) => (await tools.get("recall").execute("test", { query, related: true, limit: 1 }, null, null,
			{ sessionManager: { getBranch: () => [...entries, message("kept", query), { type: "compaction", firstKeptEntryId: "kept" }] } })).details;
		try {
			const chain = await lookupRelated("rejected alternative", [
				message("bench", "src/parse.rs measured 372 ms"), message("wrong", "src/other.rs measured 70 ms"),
				message("decision", "Rejected alternative in src/parse.rs because startup was slow"),
			]);
			assert.equal(chain.related[0].id, "bench");
			assert.equal(chain.related[0].via.id, "decision");
			const history = [message("timing", "src/codec.rs measured 371 ms during initialization"),
				message("reason", "rejected cold reload of src/codec.rs because startup was slow")];
			for (let round = 0; round < 30; round++) {
				for (let i = 0; i < 50; i++) {
					history.push(message(round + "/" + i, "data/" + round + "/module_" + i + ".rs measured 72 ms during parsing"));
				}
				history.push({ type: "compaction", firstKeptEntryId: round + "/49" });
			}
			const recovered = await lookupRelated("rejected cold reload", history);
			assert.equal(recovered.hits[0].id, "reason");
			assert.equal(recovered.related[0].id, "timing");
			const absent = await lookupRelated("unknown_variable_634", history);
			assert.equal(absent.hits.length + absent.related.length, 0);
			const facts = {
				constraint: "must not upload private data", cause: "startup broke because the cache was empty",
				rejected: "ruled out a remote service", benchmark: "median 73.42 ms",
				decision: "selected a local cache", state: "now uses revision 92",
			};
			let checked = 0;
			for (const topic of ["parser", "journal", "renderer", "network", "catalog", "compactor"]) {
				const entries = [message("stale", topic + " currently uses revision 1"),
					...Object.entries(facts).map(([kind, fact]) => message(kind, topic + ": " + fact)),
					message("noise", topic + " diagnostics\nother module: median 12 ms"),
					message("kept", ""), boundary];
				for (const [kind, fact] of Object.entries(facts)) {
					const { details } = await tools.get("recall").execute("test", { query: topic, kind, limit: 1 }, null, null,
						{ sessionManager: { getBranch: () => entries } });
					assert.equal(details.hits[0]?.id, kind);
					assert(details.hits[0].excerpt.includes(fact));
					checked++;
				}
			}
			console.log({ checked });
		} finally {
			hooks.session_shutdown();
		}
	}
	if (!train) {
		let id = 1000;
		let memory;
		async function advance(...events) {
			const entries = memory ? [{ memory }, ...events] : events;
			worker.stdin.write(JSON.stringify({ id: ++id, request: { operation: "digest", entries, token_cap: 4096 } }) + "\n");
			const reply = JSON.parse((await replies.next()).value);
			assert.equal(reply.id, id);
			assert(reply.ok && reply.value.tokens <= 4096);
			memory = reply.value.memory;
			return reply.value.summary;
		}
		for (let round = 0; round < 40; round++) {
			const path = "src/" + topics[random(topics.length)] + ".rs";
			const call = (name, args) => ({ message: { role: "assistant", content: [{ type: "toolCall", id: name + round, name, arguments: args }] } });
			const finish = (name, isError, outcome) => ({ id: name + "-result-" + round, outcome, message: { role: "toolResult", toolName: name, toolCallId: name + round, isError } });
			const command = "cargo test module_" + (round % 3);
			await advance(call("bash", { command }), finish("bash", false), call("edit", { path }));
			const branch = structuredClone(memory);
			await advance(finish("edit", true));
			assert.equal(memory.checks.at(-1).stale, false);
			memory = branch;
			await advance(finish("edit", false, { path, changed: false }));
			assert.equal(memory.checks.at(-1).stale, false);
			memory = branch;
			const revision = "rev_" + round;
			const summary = await advance(finish("edit", false, { path, revision, changed: true }));
			assert.equal(memory.checks.at(-1).stale, true);
			assert.equal(memory.facts.files.at(-1).revision, revision);
			assert(summary.includes("@edit-result-" + round));
			await advance(call("read", { path }), finish("read", false, {path, revision}));
			assert.equal(memory.facts.files.at(-1).source, "edit-result-" + round);
		}
		console.log("40 forked scenarios, 200 checkpoint transitions passed");
	}
} finally {
	worker.stdin.end();
}
if (!train) {
	const retained = profiles.reduce((sum, p) => sum + p.retained, 0);
	const required = profiles.reduce((sum, p) => sum + p.required, 0);
	console.log({ retained, required, recall: retained / required });
}
for (const profile of profiles) {
	const { h, product, pairs, switches, retained, required } = profile;
	const covariance = product / pairs;
	assert(Math.abs(covariance - (2 ** (2 * h - 1) - 1)) < 0.16);
	console.error({ h, covariance, switchRate: switches / pairs, ...(!train && { retained, required }) });
}
