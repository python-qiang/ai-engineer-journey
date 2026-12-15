import path from "node:path";

import type { NextConfig } from "next";

const config: NextConfig = {
  // the repository root has its own package-lock.json (week 1 JS exercises); this app is its own root
  turbopack: { root: path.resolve(__dirname) },
  outputFileTracingRoot: path.resolve(__dirname),
  poweredByHeader: false,
  // the BFF streams SSE through; compression would buffer it
  compress: false,
};

export default config;
