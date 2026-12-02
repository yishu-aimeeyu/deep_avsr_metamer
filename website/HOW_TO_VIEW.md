# How to view the Deep AVSR Metamer Explorer

This is the real website folder: `~/mms_project/website/`

The site needs a local HTTP server (the browser blocks `fetch()` on raw files,
and OOD's Files app only shows raw HTML source — it does not render the page).

The trick to making this painless: **always run the server on the login node**
(always reachable, independent of which compute node you're on) and use an
**uncommon local port** so it never collides with something else on your Mac.

---

## One-time setup (in your Mac's Terminal app)

Add an alias so opening the site is a single word forever:

```bash
echo 'alias metamers="lsof -ti:8899 | xargs kill 2>/dev/null; ssh aimeeyu@orcd-login.mit.edu '\''bash ~/mms_project/website/serve.sh'\'' && ssh -f -N -L 8899:localhost:8899 aimeeyu@orcd-login.mit.edu && sleep 1 && open http://localhost:8899"' >> ~/.zshrc
source ~/.zshrc
```

---

## Every time after that (in your Mac's Terminal)

```bash
metamers
```

That's it. Browser opens to http://localhost:8899 with the site rendered.

---

## Or the full one-liner (if you skip the alias)

Run in your Mac's Terminal:

```bash
lsof -ti:8899 | xargs kill 2>/dev/null; ssh aimeeyu@orcd-login.mit.edu 'bash ~/mms_project/website/serve.sh' && ssh -f -N -L 8899:localhost:8899 aimeeyu@orcd-login.mit.edu && sleep 1 && open http://localhost:8899
```

What it does:
1. Frees local port 8899 on your Mac
2. Starts the server on the login node via `serve.sh` (auto-kills any stale server)
3. Opens a background SSH tunnel (`-f -N`)
4. Opens the browser

---

## Stop the tunnel later

```bash
lsof -ti:8899 | xargs kill          # in your Mac's Terminal (closes the tunnel)
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Blank white page | Server not running / wrong target | Just re-run `metamers` — it restarts everything |
| "Address already in use" | Old tunnel still open on your Mac | `metamers` now kills it first; or `lsof -ti:8899 \| xargs kill` |
| "Connection refused" | Server died on the cluster | Re-run `metamers` (restarts server on login node) |
| Raw HTML source shown | Opened via OOD Files app | Don't use OOD Files — use `metamers` (tunnel renders it) |
| Audio won't play | WAV path issue | Confirm `audio/` folder exists in `~/mms_project/website/` |

---

## Notes

- `serve.sh` lives in this folder and starts `python3 -m http.server 8899`,
  killing any stale server on that port first. Server log: `/tmp/metamer_web.log`.
- Port 8899 is arbitrary but uncommon — change it in both the `serve.sh` call and
  the `-L` flag if you ever need a different one.
- If you regenerate data, the page picks it up automatically (it fetches
  `data.json` from the same server) — no rebuild step needed.
- There is an older duplicate at `~/mms_project/model_metamers_pytorch/website/`
  (title "Deep AVSR Audio Metamers"). Ignore it — this folder is the current one.
