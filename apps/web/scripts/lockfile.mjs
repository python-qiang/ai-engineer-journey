// The lockfile must only point at the public npm registry: installs through a private proxy write the proxy's
// host into every "resolved" URL, and this repository is public.
//   node scripts/lockfile.mjs check   exit 1 if any resolved URL is not on registry.npmjs.org
//   node scripts/lockfile.mjs fix     rewrite them (npm maps registry.npmjs.org back to the configured registry on install)
import { readFileSync, writeFileSync } from "node:fs";

const PUBLIC = "https://registry.npmjs.org/";
const path = new URL("../package-lock.json", import.meta.url);
const text = readFileSync(path, "utf8");
const resolved = /"resolved": "(https?:\/\/[^"]+?\/)((?:@[^/"]+\/)?[^/"]+\/-\/[^"]+)"/g;
const foreign = [...text.matchAll(resolved)].filter((m) => m[1] !== PUBLIC);

if (process.argv[2] === "fix") {
  writeFileSync(path, text.replace(resolved, (_, _host, rest) => `"resolved": "${PUBLIC}${rest}"`));
  console.log(`rewrote ${foreign.length} resolved URLs to ${PUBLIC}`);
} else if (foreign.length) {
  console.error(`${foreign.length} resolved URLs are not on ${PUBLIC}; run: npm run lock:fix`);
  process.exit(1);
}
