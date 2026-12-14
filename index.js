import { spawn } from "node:child_process";

const nix_bin = "@piCompact@/bin/pi-compact";
const binary =
	process.env.PI_COMPACT_BIN ??
	(nix_bin.startsWith("/")
		? nix_bin
		: new URL("target/release/pi-compact", import.meta.url).pathname);

/**
 * Thin persistent NDJSON worker client for the Rust `pi-compact` core.
 */
class CompactWorker {
	/** @type {import("node:child_process").ChildProcessWithoutNullStreams | null} */
	#child = null;
	#next_id = 1;
	/** @type {Map<number, { accept: (v: any) => void, reject: (e: Error) => void }>} */
	#pending = new Map();
	#buf = "";

	/** @param {boolean} active */
	#set_active(active) {
		const child = this.#child;
		if (!child) return;
		if (active) {
			child.ref();
			for (const s of [child.stdin, child.stdout, child.stderr]) /** @type {any} */ (s)?.ref?.();
		} else {
			child.unref();
			for (const s of [child.stdin, child.stdout, child.stderr]) /** @type {any} */ (s)?.unref?.();
		}
	}

	#ensure() {
		if (this.#child && !this.#child.killed && this.#child.exitCode === null) return this.#child;
		const child = spawn(binary, [], { stdio: ["pipe", "pipe", "pipe"] });
		this.#child = child;
		this.#buf = "";
		this.#set_active(false);
		const fail = (/** @type {Error} */ err) => {
			if (this.#child === child) this.#child = null;
			for (const e of this.#pending.values()) e.reject(err);
			this.#pending.clear();
		};
		child.on("error", fail);
		child.stdin.on("error", fail);
		child.stderr.resume();
		child.stdout.setEncoding("utf8");
		child.stdout.on("data", (/** @type {string} */ chunk) => {
			this.#buf += chunk;
			let nl = this.#buf.indexOf("\n");
			while (nl !== -1) {
				const line = this.#buf.slice(0, nl);
				this.#buf = this.#buf.slice(nl + 1);
				nl = this.#buf.indexOf("\n");
				if (!line) continue;
				const parsed = JSON.parse(line);
				// Rust processes requests in order and uses ID zero on decode errors.
				const id = parsed.id === 0 ? this.#pending.keys().next().value : parsed.id;
				const entry = this.#pending.get(id);
				if (entry) {
					this.#pending.delete(id);
					if (this.#pending.size === 0) this.#set_active(false);
					if (parsed.ok) entry.accept(parsed.value);
					else entry.reject(new Error(parsed.error ?? "pi-compact error"));
				}
			}
		});
		child.on("close", (code) => fail(new Error(`pi-compact exited ${code}`)));
		return child;
	}

	/**
	 * @param {object} request
	 * @returns {Promise<any>}
	 */
	call(request) {
		const id = this.#next_id++;
		const line = `${JSON.stringify({ id, request })}\n`;
		// Rust's 32 MiB frame limit includes the newline.
		if (Buffer.byteLength(line) > 32 * 1024 * 1024) {
			return Promise.reject(new RangeError("pi-compact request exceeds 32 MiB"));
		}
		const child = this.#ensure();
		return new Promise((accept, reject) => {
			this.#pending.set(id, { accept, reject });
			this.#set_active(true);
			child.stdin.write(line);
		});
	}

	close() {
		if (!this.#child) return;
		const c = this.#child;
		this.#child = null;
		c.stdin.end();
		c.kill();
	}
}

/** @param {import("@earendil-works/pi-coding-agent").ExtensionAPI} pi */
export default function register(pi) {
	const worker = new CompactWorker();

	pi.registerTool({
		name: "pin_context",
		label: "Pin Context",
		description:
			"Pin a high-signal decision, invariant, or rejected hypothesis into the hierarchical frecency-ranked context tree (e.g. scope: 'auth/oauth' or 'monitor/wakeups'). Pinned nodes survive compaction verbatim and decay automatically via frecency when marked done or unused.",
		promptSnippet: "Pin key decisions/invariants into the compaction-safe context tree",
		parameters: /** @type {any} */ ({
			type: "object",
			properties: {
				scope: { type: "string", minLength: 1, maxLength: 120 },
				note: { type: "string", minLength: 1, description: "One decision or invariant, up to 400 characters." },
				done: { type: "boolean" },
			},
			required: ["scope", "note"],
		}),
		async execute(_id, params) {
			const length = Array.from(params.note).length;
			if (length > 400) throw new Error(`Note is ${length} characters. Split it into notes of at most 400 characters.`);
			const res = await worker.call({ operation: "pin", ...params });
			pi.appendEntry("pi-compact-tree", res.node);
			return {
				content: [{ type: /** @type {"text"} */ ("text"), text: `Pinned [${res.node.scope}]: ${params.note}` }],
				details: res,
				structuredContent: res,
				isError: false,
			};
		},
	});

	pi.on("session_start", async (_event, ctx) => {
		for (const entry of ctx.sessionManager.getBranch()) {
			if (entry?.type === "custom" && entry.customType === "pi-compact-tree" && entry.data?.scope) {
				await worker.call({ operation: "restore_pin", node: entry.data }).catch(() => {});
			}
		}
	});
	pi.on("context", async (event) => {
		if (event.messages.length <= 8) return;
		let res;
		try {
			res = await worker.call({ operation: "prune", messages: event.messages });
		} catch (error) {
			if (error instanceof RangeError) return;
			throw error;
		}
		if (res.changed) return { messages: res.messages };
	});

	pi.on("agent_end", () => {
		void worker.call({ operation: "tick_turn" }).catch(() => {});
	});

	pi.on("session_before_compact", async (event) => {
		if (event.customInstructions) return;
		const entries = [];
		const branch = event.branchEntries;
		const boundary = branch.findIndex(e => e.id === event.preparation.firstKeptEntryId);
		if (boundary < 0) return;
		const previous = branch.findLast(e => e.type === "compaction");
		const memory = previous?.details?.compact_v2;
		const start = memory ? branch.findIndex(e => e.id === previous.firstKeptEntryId) : -1;
		if (start > boundary) return;
		if (start >= 0) entries.push({ memory });
		for (const entry of branch.slice(Math.max(start, 0), boundary)) {
			if (entry.type === "compaction") {
				if (!memory && entry === previous && !entry.summary.includes("## Compacted Context (pi-compact)")) {
					entries.push({type: entry.type, summary: entry.summary});
				}
				continue;
			}
			if (entry.type === "custom_message" && entry.customType === "pi-monitor") {
				for (const item of entry.details?.events ?? []) {
					entries.push({job: {id:item.id, state:item.completion?.state ?? item.kind}});
				}
			}
			if (!entry.message) continue;
			const { role, content, toolName, isError } = entry.message ?? {};
			const blocks = [];
			for (const block of Array.isArray(content) ? content : []) {
				if (block.type === "text" && typeof block.text === "string") {
					let text = block.text;
					if (role === "toolResult" && text.length > 320) {
						// Never split a surrogate pair at the clipping boundary.
						text = text.slice(0, 320).replace(/[\uD800-\uDBFF]$/, "");
					}
					blocks.push({ type: "text", text });
					if (role === "toolResult" && block.text.length > 320) break;
				} else if (role === "assistant" && block.type === "toolCall") {
					const { path, patch, command, query, code } = block.arguments ?? {};
					blocks.push({ id: block.id, type: block.type, name: block.name, arguments: { path, patch, command, query, code } });
				}
			}
			const details = entry.message.details;
			const calls = toolName === "codemode" && Array.isArray(details?.calls)
				? details.calls.filter(c => ["edit", "write"].includes(c.name) || c.status === "error").slice(-100).map(c => ({name:c.name,status:c.status,args:c.args})) : [];
			const job = toolName === "monitor" && details?.id ? {id:details.id,state:details.state} : undefined;
			entries.push({job, calls, message: { role, toolCallId:entry.message.toolCallId, toolName, isError, content: typeof content === "string" ? content : blocks } });
		}
		const res = await worker.call({ operation: "digest", entries });
		return {
			compaction: {
				details: { compact_v2: res.memory },
				summary: res.summary,
				firstKeptEntryId: event.preparation.firstKeptEntryId,
				tokensBefore: event.preparation.tokensBefore,
			},
		};
	});

	pi.registerCommand("compact-status", {
		description: "Show pi-compact Rust core status",
		async handler(_args, ctx) {
			const s = await worker.call({ operation: "status" });
			ctx.ui.notify(
				`pi-compact (Rust) active (${s.compactions} instant compactions, ${(s.chars_pruned / 1000).toFixed(1)}k chars pre-pruned, ${s.pinned_nodes} pinned tree nodes)`,
				"info",
			);
		},
	});

	pi.on("session_shutdown", () => {
		worker.close();
	});
}
