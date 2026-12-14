import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const approved = "b95b18cb6c6b703d29d54bc197c22277670e9a868e49cb261dbd27d31c09e998";
assert.equal(createHash("sha256").update(readFileSync("public.bin")).digest("hex"), approved, "Unapproved model");
const expected = ["public.bin", "Cargo.lock", "Cargo.toml", "LICENSE-APACHE", "LICENSE-MIT", "README.md", "index.js", "package.json", "src/facts.rs", "src/main.rs"].sort();
const [pack] = JSON.parse(execFileSync("npm", ["pack", "--dry-run", "--ignore-scripts", "--json"], { encoding: "utf8" }));
assert.deepEqual(pack.files.map(file => file.path).sort(), expected, "Unexpected npm payload");

for (const path of expected) {
	if (path === "public.bin") continue;
	const bytes = readFileSync(path);
	assert(!bytes.includes(0), `Unexpected binary contents: ${path}`);
	assert(!bytes.includes('"type":"session","version":'), `Possible session recording: ${path}`);
}
const source = expected.filter(path => path.endsWith(".rs")).map(path => readFileSync(path, "utf8")).join("\n");
assert.deepEqual([...source.matchAll(/include_bytes\s*!\s*\(([^)]+)\)/g)].map(m => m[1]), ['"../public.bin"']);
console.log("Verified source allowlist and bundled synthetic model");
