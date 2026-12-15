# wrist01-transcriptor

Transcription service and website for **wrist01**, a Pebble watch app that records voice notes offline and files
the text later (Index note, Nextcloud, webhook). Independent project, not affiliated with Core Devices.

The service takes a recording as a job, transcribes it with [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
and keeps the text in memory until the phone picks it up. It is built to be run for other people:

- **Nothing is persisted.** Audio and text live in RAM only (audio while queued, text until pickup or `--result-ttl`).
  Nothing is written to disk, content is never logged.
- **Stateless sign-in.** `/setup` (behind Cloudflare Turnstile) issues a signed bearer token; there is no user table.
- **Limits** per token and per client IP (30 s per clip by default), one transcription at a time, `429` + `Retry-After` when busy.
- **The model only lives in RAM while it is needed.** A worker process is started on demand and stopped after `--idle-seconds`.
- **Proxy aware.** Forwarding headers are only believed from `--trusted-proxies`.

## API

```
POST   /jobs          X-Format: ima-adpcm-244-v1, X-Sample-Rate: 8000|16000, X-Recording-Id: <id>,
                      [X-Languages: de,en], Authorization: Bearer <token>
                      body: concatenated 244-byte blocks (int16 predictor, u8 index, u8 0, 240 bytes of 4-bit codes)
                      -> 202 {"id": "..."}   the same recording id returns the same job
GET    /jobs/<id>     -> 200 {"state": "queued|running"} | {"state": "done", "text", "language", "seconds"} | {"state": "failed"}
                      404 = unknown or expired (submit again)
DELETE /jobs/<id>     -> 200
POST   /transcribe    same request as /jobs, answers synchronously with the text
GET    /setup         token page (Turnstile)        GET /  /terms  /privacy  /imprint   website
```

## Security log

One line per security-relevant event on stdout (`--no-audit-log` turns it off), for spotting and tracing abuse only:

```
ts=2026-12-15T17:21:55Z ev=request ip=203.0.113.9 method=POST path=/jobs status=401
ts=2026-12-15T17:21:55Z ev=auth_failed ip=203.0.113.9 where=upload
ts=2026-12-15T17:21:55Z ev=job_accepted ip=203.0.113.9 tid=kay2gsBnqV46ugJ8 seconds=8.2
ts=2026-12-15T17:21:59Z ev=pickup ip=203.0.113.9 tid=kay2gsBnqV46ugJ8 state=done
```

Every URL call gets an `ev=request` line (method, path without query string, job ids shown as `:id`, status code;
`/health` probes at most once a minute per address). Other events: `register_ok`, `register_denied`, `auth_failed`, `rate_limited`, `rejected`, `job_accepted`, `job_repeat`,
`job_finished`, `pickup`, `job_deleted`, `unknown_job`, `transcribed`. Repeated denials from one address are summarised
to one line per minute (`suppressed=N`). Never logged: audio, text, the token, recording or job ids, headers or query strings. `tid` is the random token id, the value for `--revoked-file`. Set `WRIST01_SITE_LOG_RETENTION`
(shown in the privacy policy) to the retention of your log collection.

## Run locally

```sh
pip install faster-whisper numpy
cp .env.example .env          # fill in WRIST01_SECRET and the Turnstile keys
python3 service.py --model small          # add --dev-register to skip Turnstile (tests only, never in production)
python3 -m unittest discover -s tests
```

All options: `python3 service.py --help`. Settings can also come from `WRIST01_*` environment variables
(`.env` next to `service.py` is read for local runs).

## Run it just for yourself (fixed token)

No Turnstile, no sign-up page, no signing key: set one fixed token and use the same value in the wrist01 app settings
(Token) with your own server URL.

```sh
export WRIST01_STATIC_TOKEN=$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')   # keep it, it is your password
python3 service.py --model medium --host 0.0.0.0 --daily-seconds 100000 --ip-per-minute 60 --ip-daily-seconds 100000
```

- Only `Authorization: Bearer <that token>` is accepted. `/setup` and `/register` answer 404.
- Setting `WRIST01_STATIC_TOKEN` and no `WRIST01_SECRET` switches this mode on. With both set, the fixed token works next to the
  signed tokens from `/setup`.
- The limits still apply (they are the defaults for a public service): raise them as above for personal use.
- Serve it over HTTPS (reverse proxy), the token travels in a header.

## Container

`ghcr.io/edv-bartl/wrist01-transcriptor` is built by the GitHub Actions workflow on every push to `main`
(tags: short commit sha and `latest`). The image runs as a non-root user on a read-only filesystem; the model cache
is `/cache` (mount a volume, the model is downloaded from Hugging Face on first use).

## Website texts

`site/*.html` contain **drafts** of terms, privacy policy and imprint with placeholders (`{{OPERATOR}}`, ...), filled from
`WRIST01_SITE_*` variables. They are not legal advice: have them reviewed before you run a public instance.

## License

MIT, see [LICENSE](LICENSE). The speech models you download have their own licenses.
