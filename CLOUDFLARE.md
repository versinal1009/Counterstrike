# Hosting AWAAZ on Cloudflare (Containers)

The whole app (website + model server + sample library) runs in one Docker container on Cloudflare.
A small Worker (`cloudflare/src/index.ts`) sends every request to it. GitHub Actions builds and deploys it
on every push to `main` — no Docker needed on your laptop.

| File | What it is |
|---|---|
| `Dockerfile` | Python 3.11 + ffmpeg + the app; compiles the audio code at build time |
| `cloudflare/wrangler.jsonc` | Worker + container config (instance `standard-1`: 1/2 vCPU, 4 GiB RAM) |
| `cloudflare/src/index.ts` | Worker: forwards all requests to the container (port 8080), keeps it warm 30 min |
| `.github/workflows/deploy-cloudflare.yml` | Builds and deploys on every push to `main` |

## One-time setup
1. **Cloudflare account** → dash.cloudflare.com. Containers need the **Workers Paid plan ($5/month)**:
   Workers & Pages → Plans → Workers Paid.
2. **Account ID**: dash.cloudflare.com → Workers & Pages → copy *Account ID* from the right sidebar.
3. **API token**: My Profile → API Tokens → Create Token → template **"Edit Cloudflare Workers"** →
   Account Resources: your account → Continue → Create → copy the token (shown once).
4. **GitHub secrets**: github.com/versinal1009/counterstrike → Settings → Secrets and variables → Actions →
   New repository secret, twice:
   - `CLOUDFLARE_API_TOKEN` = the token
   - `CLOUDFLARE_ACCOUNT_ID` = the account ID
5. **Deploy**: Actions tab → "Deploy to Cloudflare" → Run workflow (later pushes to `main` deploy automatically).
   First build ≈ 5–10 min. The log ends with the URL: `https://awaaz.<your-subdomain>.workers.dev`.

## Notes
- First visit after the container slept can take ~30–60 s while it starts; then it stays warm for 30 min
  (`sleepAfter` in `cloudflare/src/index.ts`). Open the site once a few minutes before judging.
- MP4 / M4A uploads work here (ffmpeg is in the image).
- Logs: Cloudflare dashboard → Workers & Pages → awaaz → Logs.
- Manual deploy from a machine with Docker: `cd cloudflare && npm install && npx wrangler deploy`.
