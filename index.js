import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const BI_META = JSON.parse(readFileSync(new URL("./bi_encoder.json", import.meta.url), "utf8"));
const BI_Q = new Int8Array(Buffer.from(BI_META.q_b64, "base64"));

/**
 * Fast INT8 char-trigram + word-hash semantic bi-encoder (512 -> 24, L2-normalized).
 * @param {string} text
 * @returns {Float32Array}
 */
export function encode_semantic(text) {
	const d_in = BI_META.d_in;
	const d_emb = BI_META.d_emb;
	const out = new Float32Array(d_emb);
	const s = text.toLowerCase();
	for (const m of s.matchAll(/[a-z0-9_]{3,}/g)) {
		const w = m[0];
		let h = 2166136261;
		for (let i = 0; i < w.length; i++) h = Math.imul(h ^ w.charCodeAt(i), 16777619) >>> 0;
		const b0 = h % d_in;
		for (let r = 0; r < d_emb; r++) out[r] += BI_Q[r * d_in + b0];
		for (let i = 0; i + 3 <= Math.min(w.length, 12); i++) {
			let hg = 2166136261;
			for (let k = 0; k < 3; k++) hg = Math.imul(hg ^ w.charCodeAt(i + k), 16777619) >>> 0;
			const bg = hg % d_in;
			for (let r = 0; r < d_emb; r++) out[r] += 0.5 * BI_Q[r * d_in + bg];
		}
	}
	let norm = 0;
	for (let r = 0; r < d_emb; r++) norm += out[r] * out[r];
	norm = Math.sqrt(norm) || 1;
	for (let r = 0; r < d_emb; r++) out[r] /= norm;
	return out;
}

/**
 * Cosine similarity between two L2-normalized 24-dim semantic vectors.
 * @param {Float32Array} a
 * @param {Float32Array} b
 * @returns {number}
 */
function dot24(a, b) {
	let s = 0;
	for (let i = 0; i < a.length; i++) s += a[i] * b[i];
	return s;
}

const SUMMARY_CHARS_MAX = 20_000;
const PRIOR_SUMMARY_CHARS_MAX = 6_000;
const OLD_BASH_TRIM_CHARS = 4_000;
const RECENT_KEEP_MESSAGES = 8;

const DECISION_RE =
	/\b(error|fail(ed|ure)?|panic(ked)?|root cause|fixed|revert(ed)?|because|constraint|blocked|regression|decision|workaround|verified|passed|commit)\b/i;

// Tinygrad-trained 2-layer MLP (11 -> 24 -> 1, ReLU) fitted on 71,347 chunks
// (20,421 real Pi session chunks x2 + 30,505 Swarm/high-Hurst 1/f synthetic chunks).
const CHUNK_MLP = {"w1":[[0.02187,0.22406,-0.06365,-0.2338,-0.22237,0.02947,0.27302,-0.19617,0.34456,0.25604,0.12083],[-0.10913,-0.08246,-0.01494,-0.10327,0.46556,0.04891,0.53426,0.09972,0.36797,0.08404,0.45831],[-0.17373,-0.12735,0.13143,-0.20944,-0.30498,0.08851,-0.27645,0.14339,0.12804,0.10457,-0.17025],[-0.32467,0.32432,-0.13733,-0.11006,0.12717,0.3507,0.26301,-0.20792,0.25086,0.30157,0.53701],[0.13805,0.13763,0.14831,0.32505,-0.31719,0.08392,0.03737,0.38429,-0.0513,-0.32872,0.07486],[0.3916,0.19259,-0.50028,0.5119,0.0157,0.0775,-0.29174,-0.16869,0.1598,-0.0258,-0.18011],[-0.59134,0.37031,0.41133,0.24429,0.12333,-0.10609,-1.16963,0.72386,0.01879,0.43533,-0.15222],[0.15144,-0.01427,0.29282,0.49896,0.23857,-0.2028,-0.43047,0.61322,-0.2203,-0.08387,-0.13683],[0.53309,-0.24508,0.20888,0.21562,0.26464,0.03204,0.01116,-0.23088,-0.00032,-0.42711,-0.65587],[0.15043,0.00572,-0.0289,-0.36527,0.09985,0.05038,0.21863,-0.36452,0.28102,0.2679,0.27025],[-0.1549,-0.00888,-0.12019,-0.13242,0.11109,-0.34859,0.12396,0.02815,0.02947,-0.17589,-0.22817],[-0.26189,0.29989,-0.30911,-0.38089,-0.1124,0.36443,0.393,-0.12803,-0.11319,-0.16046,0.65034],[0.55746,-0.22242,-0.32601,0.21305,0.30338,-0.23378,0.69008,1.83254,0.40526,0.19053,-0.92634],[0.42891,-0.39053,-0.20382,-0.25419,-0.04253,0.21269,-0.11106,-0.01832,0.04383,0.11965,-0.22276],[0.02937,0.14466,-0.35907,-0.0388,0.12806,0.29053,0.51025,0.05253,0.35507,-0.14221,0.16087],[0.36697,0.0345,0.15004,0.38517,0.0614,-0.05893,-0.56033,-0.5387,0.04401,0.0788,-0.16388],[-0.0415,-0.40204,0.68878,0.46134,-0.15005,0.05417,0.47981,0.70278,-0.32297,-0.64039,-0.40192],[-0.28063,-0.26481,0.0639,0.00533,-0.1154,0.42272,-0.09389,-0.28555,0.32201,0.23495,0.82529],[0.43906,0.20721,0.07544,0.25304,-0.02577,-0.13462,-0.08619,0.14445,0.3046,-0.01871,-0.3953],[-0.14501,0.10492,0.00436,-0.05874,-0.0255,0.2497,0.37671,-0.24699,0.31833,0.22412,0.55741],[0.0806,0.27113,0.22008,0.21523,0.42904,-0.14415,-0.32546,0.17667,-0.08246,0.12336,-0.5436],[0.85236,-0.41857,0.34839,0.32263,0.14165,-0.12622,-0.76084,-0.58045,-0.76381,0.46001,-0.33876],[-0.4828,0.3557,0.10176,-0.12712,0.28103,-0.07633,-0.07061,-0.10363,0.03875,0.2067,-0.1294],[0.58446,0.11921,0.34064,0.34388,0.19664,-0.0674,-0.65798,0.52603,-0.37211,0.05672,-0.36705]],"b1":[-0.06017,-0.02285,-0.37078,-0.0544,0.24894,0.31888,0.10155,0.3554,0.41438,-0.242,-0.39124,0.20297,-0.01528,-0.09945,-0.0159,-0.13841,0.04148,-0.16423,0.56772,0.05891,0.52275,0.10668,0.19076,0.33019],"w2":[0.0208,0.35344,0.05995,0.30289,-0.01901,-0.16068,-0.82601,-0.28694,-0.53839,0.11635,0.01511,0.37503,1.09234,0.03142,0.01904,-0.1502,-0.50743,0.71045,-0.62234,0.44908,-0.46088,-0.71366,-0.09588,-0.55638],"b2":-0.0997};

/**
 * Forward pass of the 11->24->1 ReLU chunk-importance MLP (<0.01ms per chunk).
 * @param {number[]} x
 * @returns {number}
 */
function score_mlp(x) {
	let out = CHUNK_MLP.b2;
	for (let h = 0; h < 24; h++) {
		const row = CHUNK_MLP.w1[h];
		let acc = CHUNK_MLP.b1[h];
		for (let i = 0; i < 11; i++) acc += row[i] * x[i];
		if (acc > 0) out += CHUNK_MLP.w2[h] * acc;
	}
	return out;
}

/**
 * @typedef {{
 *   index: number,
 *   kind: "goal" | "decision" | "error" | "action",
 *   text: string,
 *   score: number,
 * }} ScoredChunk
 *
 * @typedef {{
 *   prior_summary: string,
 *   goals: string[],
 *   modified_files: string[],
 *   highlights: ScoredChunk[],
 *   last_assistant: string,
 *   entry_count: number,
 * }} RollingDigest
 */

/**
 * Fast ASCII word tokenizer for lexical overlap scoring.
 * @param {string} text
 * @returns {Set<string>}
 */
function tokenize(text) {
	/** @type {Set<string>} */
	const tokens = new Set();
	for (const match of text.toLowerCase().matchAll(/[a-z0-9_./-]{4,}/g)) {
		tokens.add(match[0]);
	}
	return tokens;
}

/**
 * Tier 1 deterministic pre-pruning for `context` hook.
 * - Replaces superseded `read` toolResults for the same file path (outside recent turns).
 * - Collapses old (>4 KiB) `bash` toolResults to head + tail.
 * Returns `{ changed, messages, chars_saved }` so callers only return `{ messages }`
 * when something actually changed (preserving prompt-cache prefix otherwise).
 *
 * @param {any[]} messages
 * @returns {{ changed: boolean, messages: any[], chars_saved: number }}
 */
export function prune_messages(messages) {
	assert.ok(Array.isArray(messages), "messages must be an array");
	if (messages.length <= RECENT_KEEP_MESSAGES) {
		return { changed: false, messages, chars_saved: 0 };
	}

	/** @type {Map<string, { name: string, path: string | null }>} */
	const call_meta = new Map();
	/** @type {Map<string, number>} */
	const latest_read_idx = new Map();

	for (let i = 0; i < messages.length; i++) {
		const msg = messages[i];
		if (msg?.role === "assistant" && Array.isArray(msg.content)) {
			for (const b of msg.content) {
				if (b?.type !== "toolCall") continue;
				const path = typeof b.arguments?.path === "string" ? b.arguments.path : null;
				call_meta.set(b.id, { name: String(b.name ?? ""), path });
			}
		} else if (msg?.role === "toolResult" && !msg.isError) {
			const meta = call_meta.get(msg.toolCallId);
			if (meta?.name === "read" && meta.path) {
				latest_read_idx.set(meta.path, i);
			}
		}
	}

	const cutoff = messages.length - RECENT_KEEP_MESSAGES;
	let changed = false;
	let chars_saved = 0;

	const out = messages.map((msg, idx) => {
		if (idx >= cutoff || msg?.role !== "toolResult" || !Array.isArray(msg.content)) {
			return msg;
		}
		const meta = call_meta.get(msg.toolCallId);
		const text_block = msg.content.find(
			(/** @type {any} */ b) => b?.type === "text" && typeof b.text === "string",
		);
		if (!text_block) return msg;

		if (
			meta?.name === "read" &&
			meta.path &&
			!msg.isError &&
			latest_read_idx.get(meta.path) !== idx &&
			text_block.text.length > 200
		) {
			const stub = `[pruned superseded read of ${meta.path}; newer read appears later]`;
			chars_saved += text_block.text.length - stub.length;
			changed = true;
			return { ...msg, content: [{ type: "text", text: stub }] };
		}

		if (meta?.name === "bash" && text_block.text.length > OLD_BASH_TRIM_CHARS) {
			const head = text_block.text.slice(0, 600);
			const tail = text_block.text.slice(-1200);
			const omitted = text_block.text.length - head.length - tail.length;
			const trimmed = `${head}\n\n[... pruned ${omitted} chars from old bash output ...]\n\n${tail}`;
			chars_saved += text_block.text.length - trimmed.length;
			changed = true;
			return { ...msg, content: [{ type: "text", text: trimmed }] };
		}

		return msg;
	});

	return { changed, messages: out, chars_saved };
}

/**
 * Tier 2 fast extractive chunk-importance scorer + structured digest builder.
 * Carries forward prior compaction summaries, extracts modified files (including
 * apply_patch), scores all candidate chunks by goal overlap, active-file affinity,
 * structure/decision signal, and recency, and packs the highest-signal chunks
 * into the 12 KiB budget in chronological order.
 *
 * @param {any[]} entries
 * @param {string | undefined} [stop_before_id]
 * @returns {RollingDigest}
 */
export function build_digest(entries, stop_before_id) {
	assert.ok(Array.isArray(entries), "entries must be an array");
	let prior_summary = "";
	/** @type {string[]} */
	const goals = [];
	/** @type {Set<string>} */
	const modified_files = new Set();
	/** @type {Array<{ index: number, kind: "goal" | "decision" | "error" | "action", text: string }>} */
	const raw_chunks = [];
	let last_assistant = "";
	let entry_count = 0;

	for (const entry of entries) {
		if (stop_before_id && entry?.id === stop_before_id) break;
		const idx = entry_count++;

		if (entry?.type === "compaction" && typeof entry.summary === "string") {
			prior_summary = entry.summary.trim().slice(0, PRIOR_SUMMARY_CHARS_MAX);
			continue;
		}
		const msg = entry?.message;
		if (!msg) continue;

		if (msg.role === "user") {
			const text = extract_text(msg.content).replace(/\s+/g, " ").trim();
			if (text) {
				const clipped = text.slice(0, 320);
				goals.push(clipped);
				raw_chunks.push({ index: idx, kind: "goal", text: clipped });
			}
		} else if (msg.role === "assistant" && Array.isArray(msg.content)) {
			const text = extract_text(msg.content).replace(/\n{3,}/g, "\n\n").trim();
			if (text) {
				last_assistant = text.slice(0, 1200);
				raw_chunks.push({ index: idx, kind: "decision", text: text.slice(0, 500) });
			}
			for (const block of msg.content) {
				if (block?.type !== "toolCall") continue;
				const name = String(block.name ?? "");
				const args = block.arguments ?? {};
				if ((name === "edit" || name === "write") && typeof args.path === "string") {
					modified_files.add(args.path);
					raw_chunks.push({ index: idx, kind: "action", text: `${name} ${args.path}` });
				} else if (name === "read" && typeof args.path === "string") {
					modified_files.add(args.path);
				} else if ((name === "search" || name === "find") && typeof args.query === "string") {
					raw_chunks.push({
						index: idx,
						kind: "action",
						text: `${name}: ${args.query.slice(0, 80)}${args.root ? ` in ${args.root}` : ""}`,
					});
				} else if ((name === "edit" || name === "apply_patch") && typeof args.patch === "string") {
					for (const m of args.patch.matchAll(/^\*\*\* (?:Update|Add|Delete) File:\s*(.+)$/gm)) {
						modified_files.add(m[1].trim());
					}
				} else if (name === "codemode" && typeof args.code === "string") {
					raw_chunks.push({
						index: idx,
						kind: "action",
						text: `codemode: ${args.code.replace(/\s+/g, " ").slice(0, 140)}`,
					});
				} else if (name === "bash" && typeof args.command === "string") {
					raw_chunks.push({
						index: idx,
						kind: "action",
						text: `bash: ${args.command.replace(/\s+/g, " ").slice(0, 120)}`,
					});
				} else if (name === "monitor" && args.operation === "run" && typeof args.command === "string") {
					raw_chunks.push({
						index: idx,
						kind: "action",
						text: `monitor: ${args.command.replace(/\s+/g, " ").slice(0, 120)}`,
					});
				}
			}
		} else if (msg.role === "toolResult") {
			const txt = extract_text(msg.content).trim();
			if (msg.isError && txt) {
				raw_chunks.push({
					index: idx,
					kind: "error",
					text: `${msg.toolName ?? "tool"} error: ${txt.split("\n")[0]?.trim().slice(0, 180)}`,
				});
			} else if (
				txt &&
				(msg.toolName === "search" ||
					msg.toolName === "find" ||
					msg.toolName === "bash" ||
					msg.toolName === "monitor")
			) {
				raw_chunks.push({
					index: idx,
					kind: "action",
					text: `${msg.toolName} out: ${txt.replace(/\s+/g, " ").slice(0, 260)}`,
				});
			}
		}
	}

	const goal_text = goals.slice(-4).join(" ");
	const goal_tokens = tokenize(goal_text);
	const goal_emb = goal_text ? encode_semantic(goal_text) : null;
	const file_tokens = tokenize([...modified_files].join(" "));
	const total = Math.max(1, entry_count);

	/** @type {ScoredChunk[]} */
	const scored = raw_chunks.map((chunk) => {
		const toks = tokenize(chunk.text);
		let goal_overlap = 0;
		let file_overlap = 0;
		for (const t of toks) {
			if (goal_tokens.has(t)) goal_overlap += 1;
			if (file_tokens.has(t)) file_overlap += 1;
		}
		const r = chunk.index / total;
		const score = score_mlp([
			chunk.kind === "goal" ? 1 : 0,
			chunk.kind === "decision" ? 1 : 0,
			chunk.kind === "error" ? 1 : 0,
			chunk.kind === "action" ? 1 : 0,
			r,
			r * r,
			Math.min(5, goal_overlap) / 5,
			Math.min(5, file_overlap) / 5,
			DECISION_RE.test(chunk.text) ? 1 : 0,
			chunk.text.includes("\n- ") || chunk.text.includes("**") ? 1 : 0,
			Math.log1p(chunk.text.length) / 6,
		]);
		const sem = goal_emb ? Math.max(0, dot24(goal_emb, encode_semantic(chunk.text))) : 0;
		return { ...chunk, score: score + sem * 0.65 };
	});

	// Greedily pack highest-signal unique chunks up to budget, then restore chronological order.
	const budget = Math.max(4_000, SUMMARY_CHARS_MAX - prior_summary.length - last_assistant.length - 1_500);
	/** @type {ScoredChunk[]} */
	const picked = [];
	/** @type {Set<string>} */
	const seen_text = new Set();
	let used = 0;
	for (const chunk of scored.sort((a, b) => b.score - a.score)) {
		if (seen_text.has(chunk.text)) continue;
		const cost = chunk.text.length + 14;
		if (used + cost > budget) continue;
		seen_text.add(chunk.text);
		picked.push(chunk);
		used += cost;
		if (picked.length >= 60) break;
	}
	picked.sort((a, b) => a.index - b.index);

	return {
		prior_summary,
		goals: goals.slice(-10),
		modified_files: [...modified_files].slice(-50),
		highlights: picked,
		last_assistant,
		entry_count,
	};
}

/**
 * @param {unknown} content
 * @returns {string}
 */
function extract_text(content) {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((b) => b && typeof b === "object" && b.type === "text" && typeof b.text === "string")
		.map((b) => b.text)
		.join("\n");
}

/**
 * Format a RollingDigest into a bounded compaction summary string.
 * @param {RollingDigest} digest
 * @returns {string}
 */
export function format_digest(digest) {
	const sections = ["## Compacted Context (pi-compact)"];
	if (digest.prior_summary) {
		sections.push("### Prior Compaction Summary", digest.prior_summary);
	}
	if (digest.goals.length > 0) {
		sections.push(
			"### User Goals & Requests",
			...digest.goals.map((g) => `- ${g}`),
		);
	}
	if (digest.modified_files.length > 0) {
		sections.push(
			"### Modified Files",
			...digest.modified_files.map((f) => `- \`${f}\``),
		);
	}
	if (digest.highlights.length > 0) {
		sections.push(
			"### High-Signal Decisions, Errors & Actions",
			...digest.highlights.map((h) => `- [${h.kind}] ${h.text}`),
		);
	}
	if (digest.last_assistant) {
		sections.push("### Latest Assistant State", digest.last_assistant);
	}
	const out = sections.join("\n").slice(0, SUMMARY_CHARS_MAX);
	assert.ok(out.length <= SUMMARY_CHARS_MAX, "compaction summary must stay bounded");
	return out;
}
/**
 * @typedef {{
 *   scope: string,
 *   notes: string[],
 *   hits: number,
 *   last_turn: number,
 *   done: boolean,
 * }} TreeNode
 */

/**
 * Compute frecency score (frequency * recency decay, cooled when marked done).
 * @param {TreeNode} node
 * @param {number} current_turn
 * @returns {number}
 */
export function frecency_score(node, current_turn) {
	const age = Math.max(0, current_turn - node.last_turn);
	const base = node.hits / (1 + age * 0.15);
	return node.done ? base * 0.25 : base;
}

/**
 * Render top frecency-ranked hierarchical context tree nodes.
 * @param {Map<string, TreeNode>} tree
 * @param {number} current_turn
 * @param {number} [limit]
 * @returns {string[]}
 */
export function render_context_tree(tree, current_turn, limit = 16) {
	return [...tree.values()]
		.sort((a, b) => frecency_score(b, current_turn) - frecency_score(a, current_turn))
		.slice(0, limit)
		.sort((a, b) => a.scope.localeCompare(b.scope))
		.map((node) => {
			const tag = node.done ? " [done]" : "";
			return `- \`${node.scope}\`${tag}: ${node.notes.slice(-3).join(" | ")}`;
		});
}

/** @param {import("@earendil-works/pi-coding-agent").ExtensionAPI} pi */
export default function register(pi) {
	/** @type {RollingDigest | null} */
	let cached_digest = null;
	/** @type {Map<string, TreeNode>} */
	const context_tree = new Map();
	let turn_counter = 0;
	let compactions_handled = 0;
	let total_chars_pruned = 0;

	pi.registerTool({
		name: "pin_context",
		label: "Pin Context",
		description:
			"Pin a high-signal decision, invariant, or rejected hypothesis into the hierarchical frecency-ranked context tree (e.g. scope: 'auth/oauth' or 'monitor/wakeups'). Pinned nodes survive compaction verbatim and decay automatically via frecency when marked done or unused.",
		promptSnippet: "Pin key decisions/invariants into the compaction-safe context tree",
		parameters: /** @type {any} */ ({
			type: "object",
			properties: {
				scope: {
					type: "string",
					minLength: 1,
					maxLength: 120,
					description: "Hierarchical scope path (e.g. 'root', 'auth/oauth', 'build/nix')",
				},
				note: {
					type: "string",
					minLength: 1,
					maxLength: 400,
					description: "Concise decision, constraint, or dead-end to preserve",
				},
				done: {
					type: "boolean",
					description: "Mark this subtask scope as finished so it cools off via frecency",
				},
			},
			required: ["scope", "note"],
		}),
		async execute(_id, params) {
			const scope = String(params.scope).trim().replace(/^\/+|\/+$/g, "") || "root";
			const note = String(params.note).trim();
			const existing = context_tree.get(scope);
			/** @type {TreeNode} */
			const node = existing
				? {
						scope,
						notes: existing.notes.includes(note)
							? existing.notes
							: [...existing.notes.slice(-4), note],
						hits: existing.hits + 1,
						last_turn: turn_counter,
						done: Boolean(params.done ?? existing.done),
					}
				: {
						scope,
						notes: [note],
						hits: 1,
						last_turn: turn_counter,
						done: Boolean(params.done),
					};
			context_tree.set(scope, node);
			pi.appendEntry("pi-compact-tree", node);
			const payload = { kind: "pinned", scope, hits: node.hits, done: node.done, total_nodes: context_tree.size };
			return {
				content: [{ type: /** @type {"text"} */ ("text"), text: `Pinned [${scope}]: ${note}` }],
				details: payload,
				structuredContent: payload,
				isError: false,
			};
		},
	});

	pi.on("session_start", (_event, ctx) => {
		for (const entry of ctx.sessionManager.getEntries()) {
			if (entry?.type === "custom" && entry.customType === "pi-compact-tree" && entry.data?.scope) {
				context_tree.set(entry.data.scope, entry.data);
			}
		}
	});

	pi.on("context", async (event) => {
		const res = prune_messages(event.messages);
		if (!res.changed) return;
		total_chars_pruned += res.chars_saved;
		return { messages: res.messages };
	});

	pi.on("agent_end", (_event, ctx) => {
		turn_counter += 1;
		setImmediate(() => {
			try {
				cached_digest = build_digest(ctx.sessionManager.getBranch());
			} catch {
				cached_digest = null;
			}
		});
	});

	pi.on("session_before_compact", async (event) => {
		if (event.reason === "manual" && event.customInstructions) return;
		const digest =
			build_digest(event.branchEntries, event.preparation.firstKeptEntryId) ??
			cached_digest;
		const tree_lines = render_context_tree(context_tree, turn_counter);
		const tree_block =
			tree_lines.length > 0
				? `### Pinned Context Tree (by frecency)\n${tree_lines.join("\n")}\n\n`
				: "";
		const summary = `${tree_block}${format_digest(digest)}`.slice(0, SUMMARY_CHARS_MAX);
		compactions_handled += 1;
		return {
			compaction: {
				summary,
				firstKeptEntryId: event.preparation.firstKeptEntryId,
				tokensBefore: event.preparation.tokensBefore,
			},
		};
	});

	pi.registerCommand("compact-status", {
		description: "Show pi-compact async compaction, pre-pruning, and context tree status",
		async handler(_args, ctx) {
			ctx.ui.notify(
				`pi-compact active (${compactions_handled} instant compactions, ${(total_chars_pruned / 1000).toFixed(1)}k chars pre-pruned, ${context_tree.size} pinned tree nodes)`,
				"info",
			);
		},
	});
}
