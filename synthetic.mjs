// Only generated strings enter this corpus. No session, repository, or network input.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";

const train = process.argv[2] === "train";
const worker = spawn("target/release/pi-compact", [], {
	env: { PI_COMPACT_MODEL: "", PI_COMPACT_RANKER: train ? "train" : process.argv[3] ?? "mlp" },
	stdio: ["pipe", "pipe", "inherit"],
});
const replies = createInterface({ input: worker.stdout })[Symbol.asyncIterator]();
let seed = train ? 317 : 59071;
function random(n) {
	seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
	return Math.floor(seed * n / 4294967296);
}
const topics = ["parser", "catalog", "cache", "journal", "layout", "queue", "schema", "render", "audio", "filter", "ledger", "codec"];
const assistant = text => ({ message: { role: "assistant", content: [{ type: "text", text }] } });
const result = (text, isError) => ({ message: { role: "toolResult", toolName: "bash", content: text, isError } });
let retained = 0, required = 0;
try {
	for (let id = 1; id <= (train ? 800 : 80); id++) {
		const topic = topics[random(topics.length)];
		const route = `src/${topic}_${random(90)}.rs`;
		const goal = `Fix ${topic} in ${route} without changing the public interface`;
		const entries = [{ message: { role: "user", content: goal } }];
		const need = new Map();
		const count = train ? 40 + random(60) : 300;
		for (let i = 0; i < count; i++) {
			const relevant = random(4) === 0;
			const module = relevant ? topic : topics[random(topics.length)];
			const path = relevant ? route : `src/${module}_${random(90)}.rs`;
			const key = `case_${id}_${i}`;
			const limit = 1 << random(15);
			const kind = random(6);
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
				console.log(JSON.stringify([features, goal, text, need.get(key) ?? 0]));
			}
		} else {
			const seen = new Set(summary.match(/case_\d+_\d+/g));
			for (const key of need.keys()) retained += Number(seen.has(key));
			required += need.size;
		}
	}
} finally {
	worker.stdin.end();
}
if (!train) console.log({ retained, required, recall: retained / required });
