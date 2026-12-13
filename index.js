import assert from "node:assert/strict";

const SUMMARY_CHARS_MAX = 12_000;
const OLD_BASH_TRIM_CHARS = 4_000;
const RECENT_KEEP_MESSAGES = 8;

/**
 * @typedef {{
 *   goals: string[],
 *   modified_files: string[],
 *   recent_actions: string[],
 *   last_assistant: string,
 *   entry_count: number,
 * }} RollingDigest
 */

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

	// Map toolCallId -> { name, path } from assistant toolCalls.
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

		// 1. Deduplicate superseded `read` of the same file.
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

		// 2. Collapse old verbose `bash` output to head + tail.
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
 * Extract a bounded, structured rolling digest from Pi session branch entries.
 * Runs locally in milliseconds so automatic compaction never stalls for 2 minutes.
 *
 * @param {any[]} entries
 * @param {string | undefined} [stop_before_id]
 * @returns {RollingDigest}
 */
export function build_digest(entries, stop_before_id) {
	assert.ok(Array.isArray(entries), "entries must be an array");
	/** @type {string[]} */
	const goals = [];
	/** @type {Set<string>} */
	const modified_files = new Set();
	/** @type {string[]} */
	const recent_actions = [];
	let last_assistant = "";
	let entry_count = 0;

	for (const entry of entries) {
		if (stop_before_id && entry?.id === stop_before_id) break;
		entry_count += 1;

		if (entry?.type === "compaction" && typeof entry.summary === "string") {
			goals.push(`[prior summary] ${entry.summary.slice(0, 600).replace(/\s+/g, " ").trim()}`);
			continue;
		}
		const msg = entry?.message;
		if (!msg) continue;

		if (msg.role === "user") {
			const text = extract_text(msg.content).replace(/\s+/g, " ").trim();
			if (text) goals.push(text.slice(0, 240));
		} else if (msg.role === "assistant" && Array.isArray(msg.content)) {
			const text = extract_text(msg.content).replace(/\s+/g, " ").trim();
			if (text) last_assistant = text.slice(0, 800);
			for (const block of msg.content) {
				if (block?.type !== "toolCall") continue;
				const name = String(block.name ?? "");
				const args = block.arguments ?? {};
				if ((name === "edit" || name === "write") && typeof args.path === "string") {
					modified_files.add(args.path);
					recent_actions.push(`${name} ${args.path}`);
				} else if (name === "bash" && typeof args.command === "string") {
					recent_actions.push(`bash: ${args.command.replace(/\s+/g, " ").slice(0, 100)}`);
				} else if (name === "monitor" && args.operation === "run" && typeof args.command === "string") {
					recent_actions.push(`monitor: ${args.command.replace(/\s+/g, " ").slice(0, 100)}`);
				}
			}
		}
	}

	return {
		goals: goals.slice(-12),
		modified_files: [...modified_files].slice(-40),
		recent_actions: recent_actions.slice(-20),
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
	if (digest.recent_actions.length > 0) {
		sections.push(
			"### Recent Actions",
			...digest.recent_actions.map((a) => `- ${a}`),
		);
	}
	if (digest.last_assistant) {
		sections.push("### Latest Assistant State", digest.last_assistant);
	}
	const out = sections.join("\n").slice(0, SUMMARY_CHARS_MAX);
	assert.ok(out.length <= SUMMARY_CHARS_MAX, "compaction summary must stay bounded");
	return out;
}

/** @param {import("@earendil-works/pi-coding-agent").ExtensionAPI} pi */
export default function register(pi) {
	/** @type {RollingDigest | null} */
	let cached_digest = null;
	let compactions_handled = 0;
	let total_chars_pruned = 0;

	pi.on("context", async (event) => {
		const res = prune_messages(event.messages);
		if (!res.changed) return;
		total_chars_pruned += res.chars_saved;
		return { messages: res.messages };
	});

	pi.on("agent_end", (_event, ctx) => {
		// Pre-compute rolling digest asynchronously after each turn with zero blocking.
		setImmediate(() => {
			try {
				cached_digest = build_digest(ctx.sessionManager.getBranch());
			} catch {
				cached_digest = null;
			}
		});
	});

	pi.on("session_before_compact", async (event) => {
		// Let explicit manual `/compact <instructions>` use Pi's full LLM compaction.
		if (event.reason === "manual" && event.customInstructions) return;
		const digest =
			build_digest(event.branchEntries, event.preparation.firstKeptEntryId) ??
			cached_digest;
		const summary = format_digest(digest);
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
		description: "Show pi-compact async compaction and pre-pruning status",
		async handler(_args, ctx) {
			ctx.ui.notify(
				`pi-compact active (${compactions_handled} instant compactions, ${(total_chars_pruned / 1000).toFixed(1)}k chars pre-pruned)`,
				"info",
			);
		},
	});
}
