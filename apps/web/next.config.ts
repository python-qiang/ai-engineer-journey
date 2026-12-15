import path from "node:path";

import type { NextConfig } from "next";

const config: NextConfig = {
  // the repository root has its own package-lock.json (week 1 JS exercises); this app is its own root
  turbopack: { root: path.resolve(__dirname) },
  outputFileTracingRoot: path.resolve(__dirname),
  poweredByHeader: false,
  // the BFF streams SSE through; compression would buffer it
  compress: false,
  // 19b: headers that do not change per request (the CSP needs a nonce per page, so it is set in proxy.ts).
  // HSTS is not here: it only makes sense on https, which the TLS-terminating reverse proxy in front adds.
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), payment=(), usb=()" },
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "X-Frame-Options", value: "DENY" },
        ],
      },
    ];
  },
};

export default config;
