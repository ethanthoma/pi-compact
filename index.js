import assert from "node:assert/strict";

const SUMMARY_CHARS_MAX = 20_000;
const PRIOR_SUMMARY_CHARS_MAX = 6_000;
const OLD_BASH_TRIM_CHARS = 4_000;
const RECENT_KEEP_MESSAGES = 8;

const DECISION_RE =
	/\b(error|fail(ed|ure)?|panic(ked)?|root cause|fixed|revert(ed)?|because|constraint|blocked|regression|decision|workaround|verified|passed|commit)\b/i;

// Learned logistic weights fitted on 20,289 real Pi session chunks (70/30 split):
// [bias, is_goal, is_decision, is_error, is_tool_out, recency, recency^2, goal_overlap, file_overlap, decision_re, structure, log_len]
const CHUNK_WEIGHTS = [
	-0.9533, -0.6738, 0.472, -0.2338, -0.5177, -0.0077, 0.3468, 1.6784, -0.0654,
	0.7415, 0.0105, 1.207,
];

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

	const goal_tokens = tokenize(goals.slice(-4).join(" "));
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
		const w = CHUNK_WEIGHTS;
		const score =
			w[0] +
			(chunk.kind === "goal" ? w[1] : 0) +
			(chunk.kind === "decision" ? w[2] : 0) +
			(chunk.kind === "error" ? w[3] : 0) +
			(chunk.kind === "action" ? w[4] : 0) +
			r * w[5] +
			r * r * w[6] +
			(Math.min(5, goal_overlap) / 5) * w[7] +
			(Math.min(5, file_overlap) / 5) * w[8] +
			(DECISION_RE.test(chunk.text) ? w[9] : 0) +
			(chunk.text.includes("\n- ") || chunk.text.includes("**") ? w[10] : 0) +
			(Math.log1p(chunk.text.length) / 6) * w[11];
		return { ...chunk, score };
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
