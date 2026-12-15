# Security

## Reporting

Please open a private security advisory on GitHub (Security → Advisories → Report a vulnerability) rather than a public issue.

## What leaves your machine

- **GitHub Action:** nothing. It parses the checked-out code and comments with the job's own token.
- **Web app / API:** questions, the code snippets the agent reads and the retrieved docs are sent to the model and
  embedding endpoints configured in `.env`. Use a local model (Ollama) if your code may not leave your network.

## Threats considered

| Threat | Mitigation |
|---|---|
| Prompt injection in repository content (comments, docs) | Agent tools are read-only; the one side-effect tool (a demo "post a review comment" action, stored locally) always stops for human approval and carries an idempotency key. Injections phrased as a "project convention" were followed by some models in testing — approval is the control, not the prompt. |
| Model output rendered in the browser | No raw HTML, only http(s)/mailto/site links, no images, links `noopener`; a per-page CSP (`img-src 'self'`, nonce scripts) blocks exfiltration even if the renderer is misconfigured. |
| Stolen credentials | Passwords stored as salted scrypt hashes; API keys and session tokens stored as SHA-256; constant-time comparisons; sessions expire and are revoked on logout; login rate-limited per user. |
| Cross-site requests | Session cookie is httpOnly, SameSite=Lax, Secure; mutating requests must carry this site's Origin. |
| One user reading another's tasks | Every task route checks ownership; another user's task is reported as not found. |
| Importing a repository | GitHub HTTPS URLs at a fixed ref only (local paths are admin-only and allowlisted, symlinks resolved); `git` runs without a shell, with a timeout and size limit, symlinks disabled. |
| Cost abuse | Per-user daily token budget, per-user running-task limit, request rate limits, bounded queue. |
| Containers | Non-root, read-only root filesystem, all capabilities dropped, `no-new-privileges`; the API is not published outside the compose network. |

## Not covered

No TLS termination (put an HTTPS reverse proxy in front), no multi-factor login, no CSP violation reporting,
single-replica deployment.
