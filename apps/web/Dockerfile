# ChangeWitness web (Next.js BFF + UI). Build from apps/web:
#   docker build -t changewitness-web .
#   docker build --build-arg NPM_REGISTRY=<an npmjs mirror> -t changewitness-web .   # behind a company proxy
# It holds no secrets: the browser's session cookie is forwarded to BACKEND_URL; the API keys live in the backend.
FROM node:22-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070 AS build
WORKDIR /app
# the lockfile's resolved URLs are registry.npmjs.org; npm swaps that host for --registry when one is given
ARG NPM_REGISTRY=https://registry.npmjs.org/
COPY package.json package-lock.json .npmrc ./
RUN npm ci --registry "$NPM_REGISTRY"
COPY . .
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM node:22-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 HOSTNAME=0.0.0.0 PORT=3000
WORKDIR /app
# standalone output: server.js plus only the modules it imports (no dev dependencies, no source)
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
# the image's own `node` user (uid 1000); the files stay owned by root, so the app cannot rewrite itself
USER node
EXPOSE 3000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
    CMD node -e "fetch('http://127.0.0.1:3000/login').then(r => process.exit(r.ok ? 0 : 1), () => process.exit(1))"
CMD ["node", "server.js"]
