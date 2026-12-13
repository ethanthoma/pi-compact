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
		child.stdout.on("data", (/** @type {Buffer} */ chunk) => {
			this.#buf += chunk.toString("utf8");
			let nl = this.#buf.indexOf("\n");
			while (nl !== -1) {
				const line = this.#buf.slice(0, nl);
				this.#buf = this.#buf.slice(nl + 1);
				nl = this.#buf.indexOf("\n");
				if (!line) continue;
				const parsed = JSON.parse(line);
				const entry = this.#pending.get(parsed.id);
				if (entry) {
					this.#pending.delete(parsed.id);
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
				note: { type: "string", minLength: 1, maxLength: 400 },
				done: { type: "boolean" },
			},
			required: ["scope", "note"],
		}),
		async execute(_id, params) {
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
		for (const entry of ctx.sessionManager.getEntries()) {
			if (entry?.type === "custom" && entry.customType === "pi-compact-tree" && entry.data?.scope) {
				await worker.call({ operation: "restore_pin", node: entry.data }).catch(() => {});
			}
		}
	});
	pi.on("context", async (event) => {
		if (event.messages.length <= 8) return;
		const res = await worker.call({ operation: "prune", messages: event.messages });
		if (res.changed) return { messages: res.messages };
	});

	pi.on("agent_end", () => {
		void worker.call({ operation: "tick_turn" }).catch(() => {});
	});

	pi.on("session_before_compact", async (event) => {
		if (event.reason === "manual" && event.customInstructions) return;
		// Pre-trim huge toolResult bodies before IPC so megabytes of old reads never cross stdio.
		const slim = event.branchEntries.map((e) => {
			if (e?.message?.role === "toolResult" && Array.isArray(e.message.content)) {
				const t = e.message.content.find((/** @type {any} */ b) => b?.type === "text" && typeof b.text === "string");
				if (t && t.text.length > 320) {
					return { ...e, message: { ...e.message, content: [{ type: "text", text: t.text.slice(0, 320) }] } };
				}
			}
			return e;
		});
		const res = await worker.call({
			operation: "digest",
			entries: slim,
			stop_before_id: event.preparation.firstKeptEntryId,
		});
		return {
			compaction: {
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
