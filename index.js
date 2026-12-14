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
	/** @type {Map<number, { accept: (v: any) => void, reject: (e: Error) => void, timer: ReturnType<typeof setTimeout> }>} */
	#pending = new Map();
	/** @type {Map<string, any>} */
	#pins = new Map();
	#buf = "";

	/** @param {any[]} branch */
	restore(branch) {
		this.close();
		this.#pins.clear();
		for (const entry of branch) {
			if (entry.type === "custom" && entry.customType === "pi-compact-tree" && entry.data?.scope) {
				this.#pins.set(entry.data.scope, entry.data);
			}
		}
	}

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
		if (this.#child) return this.#child;
		const child = spawn(binary, [], { stdio: ["pipe", "pipe", "pipe"] });
		this.#child = child;
		this.#buf = "";
		this.#set_active(false);
		const fail = (/** @type {Error} */ err) => {
			if (this.#child === child) this.close(err);
		};
		child.on("error", (/** @type {NodeJS.ErrnoException} */ err) => fail(err.code === "ENOENT"
			? new Error("pi-compact binary missing. Run npm run build in the package directory or set PI_COMPACT_BIN.") : err));
		child.stdout.on("error", fail);
		child.stdin.on("error", fail);
		child.stderr.resume();
		child.stdout.setEncoding("utf8");
		child.stdout.on("data", (/** @type {string} */ chunk) => {
			if (this.#child !== child) return;
			this.#buf += chunk;
			let nl = this.#buf.indexOf("\n");
			while (nl !== -1) {
				const line = this.#buf.slice(0, nl);
				this.#buf = this.#buf.slice(nl + 1);
				nl = this.#buf.indexOf("\n");
				if (!line) continue;
				let parsed;
				try {
					parsed = JSON.parse(line);
				} catch {
					return fail(new Error("Invalid pi-compact response"));
				}
				if (typeof parsed?.ok !== "boolean") return fail(new Error("Invalid pi-compact envelope"));
				// Rust processes requests in order and uses ID zero on decode errors.
				const id = parsed.id === 0 ? this.#pending.keys().next().value : parsed.id;
				const entry = this.#pending.get(id);
				if (!entry) return fail(new Error("Unexpected pi-compact response ID"));
				clearTimeout(entry.timer);
				this.#pending.delete(id);
				if (this.#pending.size === 0) this.#set_active(false);
				if (parsed.ok) {
					if (parsed.value?.kind === "pinned") this.#pins.set(parsed.value.node.scope, parsed.value.node);
					entry.accept(parsed.value);
				} else entry.reject(new Error(parsed.error ?? "pi-compact error"));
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
		const fresh = !this.#child;
		const child = this.#ensure();
		// The worker processes frames in order. Replay only the latest pin per scope.
		if (fresh && this.#pins.size) {
			const restored = Array.from(this.#pins.values(), node => this.#send(child, { operation: "restore_pin", node }));
			return Promise.all([...restored, this.#send(child, request)]).then(results => results.at(-1));
		}
		return this.#send(child, request);
	}

	/** @param {import("node:child_process").ChildProcessWithoutNullStreams} child @param {object} request @returns {Promise<any>} */
	#send(child, request) {
		const id = this.#next_id++;
		const line = JSON.stringify({ id, request }) + "\n";
		// Rust's 32 MiB frame limit includes the newline.
		if (Buffer.byteLength(line) > 32 * 1024 * 1024) {
			return Promise.reject(new RangeError("pi-compact request exceeds 32 MiB"));
		}
		return new Promise((accept, reject) => {
			const timer = setTimeout(() => {
				if (this.#child === child) this.close(new Error("pi-compact worker timed out after 10 seconds"));
			}, 10_000);
			this.#pending.set(id, { accept, reject, timer });
			this.#set_active(true);
			child.stdin.write(line);
		});
	}

	close(error = new Error("pi-compact worker closed")) {
		const child = this.#child;
		this.#child = null;
		for (const pending of this.#pending.values()) {
			clearTimeout(pending.timer);
			pending.reject(error);
		}
		this.#pending.clear();
		child?.kill("SIGKILL");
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

	pi.on("session_start", (_event, ctx) => {
		worker.restore(ctx.sessionManager.getBranch());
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

	pi.on("session_before_compact", async (event, ctx) => {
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
					if (role === "toolResult" && text.length > 640) {
						const head = text.slice(0, 400).replace(/[\uD800-\uDBFF]$/, "");
						const tail = text.slice(-240).replace(/^[\uDC00-\uDFFF]/, "");
						text = head + " … " + tail;
					}
					blocks.push({ type: "text", text });
					if (role === "toolResult" && block.text.length > 640) break;
				} else if (role === "assistant" && block.type === "toolCall") {
					const { path, patch, command, query, code } = block.arguments ?? {};
					blocks.push({ id: block.id, type: block.type, name: block.name, arguments: { path, patch, command, query, code } });
				}
			}
			const details = entry.message.details;
			const calls = toolName === "codemode" && Array.isArray(details?.calls)
				? details.calls.filter(c => ["edit", "write"].includes(c.name) || c.status === "error").slice(-100).map(c => ({name:c.name,status:c.status,args:c.args})) : [];
			const job = toolName === "monitor" && details?.id ? {id:details.id,state:details.state} : undefined;
			const outcome = role === "toolResult" && ["edit", "write", "read", "apply_patch"].includes(toolName) && details
				? { kind: details.kind, path: details.path, revision: details.revision, changed: details.changed,
					files: Array.isArray(details.files) ? details.files.slice(0, 50).map(({ path, revision, changed }) => ({ path, revision, changed })) : undefined }
				: undefined;
			entries.push({ id: entry.id, outcome, job, calls, message: {
				role, toolCallId: entry.message.toolCallId, toolName, isError,
				content: typeof content === "string" ? content : blocks,
			} });
		}
		const settings = event.preparation.settings;
		const window = ctx?.model?.contextWindow;
		const available = window && settings ? window - settings.reserveTokens - settings.keepRecentTokens : undefined;
		if (available !== undefined && available <= 0) return;
		const token_cap = available === undefined ? undefined : Math.min(24_000, Math.ceil(window / 10), available);
		const res = await worker.call({ operation: "digest", entries, token_cap });
		return {
			compaction: {
				details: { compact_v2: res.memory, tokens: res.tokens, samples: res.samples },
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
				`pi-compact: ${s.model} model, ${s.tokenizer}, ${s.token_limit} token budget, ${s.compactions} compactions, ${s.pinned_nodes} pins`,
				"info",
			);
		},
	});

	pi.on("session_shutdown", () => {
		worker.close();
	});
}
