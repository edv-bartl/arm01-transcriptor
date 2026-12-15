#!/usr/bin/env python3
"""wrist01 transcription service.

Receives a recording from the watch app (via the phone's PebbleKit JS), transcribes it with
faster-whisper and returns the text. It is built to be run for other people, so:

  * Nothing is persisted. Audio and text are only ever held in RAM (while a job is queued and,
    for the text, until it is picked up or --result-ttl passes). Nothing is written to disk and no
    audio, text or identifier is ever logged.
  * Stateless sign-in. /setup (behind Cloudflare Turnstile) hands out a signed bearer token
    (random id + expiry + HMAC). /transcribe only checks that signature; there is no user table.
    Counters (per-token limits) live in memory only and are keyed by the random token id.
  * Global limits: one transcription at a time, a short wait queue, hard caps on size/duration.
    When busy the service answers 429 + Retry-After and the watch simply tries again later.

Request  POST /transcribe
  Authorization:  Bearer <token from /setup>
  X-Format:       ima-adpcm-244-v1 (blocks of 244 bytes: int16 predictor, u8 index, u8 0, 240 data bytes)
  X-Sample-Rate:  8000 | 16000
  X-Languages:    optional, up to 5 ISO codes, e.g. "de" or "de,en,it". One = used as is,
                  several = Whisper picks the likeliest of those; omitted = auto-detect
  body:           the concatenated blocks
Response 200 application/json: {"text": "...", "language": "de", "seconds": 12.3}

Asynchronous variant (the text may take a while, the phone picks it up later):
  POST   /jobs        same headers/body as /transcribe plus  X-Recording-Id: <id from the watch>
                      -> 202 {"id": "...", "state": "queued"}. Re-sending the same recording id returns the
                      existing job instead of a second one (idempotent, costs no budget).
  GET    /jobs/<id>   -> 200 {"state": "queued"|"running"} | {"state": "done", "text", "language", "seconds"}
                      | {"state": "failed", "error"};  404 = unknown/expired (the phone re-submits).
  DELETE /jobs/<id>   -> 200, forgets the job (the phone calls it once the text is safe).
The audio exists in RAM only while the job is queued/running. Results are kept in RAM for --result-ttl
seconds (default 1 h) and never written to disk; a restart forgets everything, which is fine because
the phone keeps the recording until it has the text.

Run:  WRIST01_SECRET=... python3 service.py --model medium --port 8100
Put it behind a TLS reverse proxy (nginx/caddy); do not expose plain HTTP.
"""
import argparse, ipaddress, re, base64, functools, hashlib, hmac, json, os, struct, subprocess, sys, threading, time, urllib.parse, urllib.request
from collections import defaultdict
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

def load_env_file():
    """Local convenience: KEY=VALUE lines from $WRIST01_ENV_FILE or .env next to this file, never overriding real variables."""
    here = os.path.dirname(os.path.abspath(__file__))
    lines = []
    for path in [os.environ.get("WRIST01_ENV_FILE")] if os.environ.get("WRIST01_ENV_FILE") else [os.path.join(here, ".env")]:
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except OSError:
            return
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()

BLOCK_SIZE, BLOCK_SAMPLES = 244, 480
STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
        73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
        449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
        2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
        9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
        32767]
INDEX_ADJ = [-1, -1, -1, -1, 2, 4, 6, 8]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--model", default="medium")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--max-seconds", type=int, default=30, help="max length of one clip; longer uploads get 413")
ap.add_argument("--daily-seconds", type=int, default=900, help="audio seconds per user per day")
ap.add_argument("--per-minute", type=int, default=6, help="requests per user per minute")
ap.add_argument("--ip-per-minute", type=int, default=10,
                help="requests per client IP per minute (counted before the token is even checked)")
ap.add_argument("--ip-daily-seconds", type=int, default=1200, help="audio seconds per client IP per day")
ap.add_argument("--ip-poll-per-minute", type=int, default=60, help="GET/DELETE /jobs per client IP per minute")
ap.add_argument("--queue-max", type=int, default=50, help="jobs waiting in total (RAM: about 120 KB each)")
ap.add_argument("--jobs-per-token", type=int, default=5, help="jobs queued or running per token")
ap.add_argument("--result-ttl", type=int, default=3600, help="seconds a finished (or waiting) job stays in RAM")
ap.add_argument("--queue-wait", type=int, default=20, help="seconds a request may wait for the model")
ap.add_argument("--token-days", type=int, default=365, help="token lifetime")
ap.add_argument("--register-per-day", type=int, default=5, help="new tokens per client IP per day")
ap.add_argument("--trusted-proxies", default=os.environ.get("WRIST01_TRUSTED_PROXIES", ""),
                help="comma separated CIDRs of reverse proxies (ingress, Cloudflare tunnel, ...) whose forwarding "
                     "headers are believed. Empty = headers are ignored and the TCP peer is the client. "
                     "Env: WRIST01_TRUSTED_PROXIES")
ap.add_argument("--ip-headers", default=os.environ.get("WRIST01_IP_HEADERS", "CF-Connecting-IP,X-Forwarded-For"),
                help="headers to read the client IP from, in order (only when the peer is a trusted proxy). "
                     "Env: WRIST01_IP_HEADERS")
ap.add_argument("--revoked-file", default="", help="file with one revoked token id per line")
ap.add_argument("--idle-seconds", type=int, default=300,
                help="after this long without any request the worker process (and with it the model) is stopped; 0 = never")
ap.add_argument("--vad", action="store_true",
                help="enable Whisper's silence filter (off by default: it discarded quiet watch recordings entirely)")
ap.add_argument("--no-audit-log", action="store_true",
                help="turn the security log off (by default one line per security-relevant event is printed, see audit())")
ap.add_argument("--dev-register", action="store_true", help="hand out tokens WITHOUT Turnstile (testing only)")
args = ap.parse_args()

# Environment: WRIST01_SECRET (>=32 chars, signs tokens), WRIST01_TURNSTILE_SECRET, WRIST01_TURNSTILE_SITEKEY
# Single-user mode: WRIST01_STATIC_TOKEN=<fixed token> (and no WRIST01_SECRET) accepts exactly that token. No Turnstile,
# no /setup, no /register. For running the service for yourself; put the same token into the wrist01 app settings.
SECRET = os.environ.get("WRIST01_SECRET", "").encode()
STATIC_TOKEN = os.environ.get("WRIST01_STATIC_TOKEN", "").strip()
STATIC_ONLY = bool(STATIC_TOKEN) and not SECRET
if STATIC_TOKEN and not re.fullmatch(r"[A-Za-z0-9._~+/=-]{24,200}", STATIC_TOKEN):
    raise SystemExit("WRIST01_STATIC_TOKEN must be 24-200 characters from A-Z a-z 0-9 . _ ~ + / = - , e.g. "
                     "python3 -c 'import secrets;print(secrets.token_urlsafe(32))'")
STATIC_DIGEST = hashlib.sha256(STATIC_TOKEN.encode()).digest() if STATIC_TOKEN else b""
if not STATIC_ONLY and len(SECRET) < 32:
    raise SystemExit("set WRIST01_SECRET to at least 32 random characters, e.g. "
                     "python3 -c 'import secrets;print(secrets.token_urlsafe(48))' "
                     "(or WRIST01_STATIC_TOKEN for a single fixed token)")
TURNSTILE_SECRET = os.environ.get("WRIST01_TURNSTILE_SECRET", "")
TURNSTILE_SITEKEY = os.environ.get("WRIST01_TURNSTILE_SITEKEY", "")
if not STATIC_ONLY and not args.dev_register and not (TURNSTILE_SECRET and TURNSTILE_SITEKEY):
    raise SystemExit("set WRIST01_TURNSTILE_SECRET and WRIST01_TURNSTILE_SITEKEY (or use --dev-register for tests)")

lock = threading.Lock()
model_gate = threading.Semaphore(1)         # one transcription at a time
usage = defaultdict(lambda: {"day": 0, "seconds": 0.0, "stamps": []})


# ---------------------------------------------------------------- audit log --
# Security log, stdout only: WHAT happened and from WHICH address, nothing else. Purpose: spotting abuse (token guessing,
# floods, probing) and tracing it to a token id so that it can be revoked. Never logged: recording or text content,
# the token itself, recording/job ids or request headers. URL paths are logged (query string cut, job ids masked, length
# capped) and every value is cleaned, so a client cannot inject anything into a line.
_audit_seen = {}                         # (event, ip) -> [last time, suppressed count]
VERSION = "0.1.0"
# Set by the image build (CI run number and commit); "dev" when run from a checkout.
BUILD = re.sub(r"[^A-Za-z0-9._-]", "", os.environ.get("WRIST01_BUILD", "dev"))[:12] or "dev"
COMMIT = re.sub(r"[^A-Za-z0-9]", "", os.environ.get("WRIST01_COMMIT", ""))[:7]
VERSION_TEXT = f"v{VERSION} build {BUILD}" + (f" ({COMMIT})" if COMMIT else "")
_SAFE = re.compile(r"[^A-Za-z0-9._:-]")
_SAFE_PATH = re.compile(r"[^A-Za-z0-9._:/-]")      # a logged URL path may also contain slashes


def log_path(raw: str) -> str:
    """The path of a request for the log: no query string, no job id (the id is the handle to somebody's text),
    capped in length. What a client sent is cleaned by audit()."""
    path = raw.split("?", 1)[0].split("#", 1)[0]
    if re.match(r"^/jobs/[^/]+$", path):
        path = "/jobs/:id"
    return path[:80]


def audit(event: str, ip: str = "", tid: str = "", throttle: bool = False, **fields):
    if args.no_audit_log:
        return
    now = time.time()
    suppressed = 0
    if throttle:                         # denials can be flooded: one line per (event, address) per minute + a count
        with lock:
            seen = _audit_seen.get((event, ip))
            if seen and now - seen[0] < 60:
                seen[1] += 1
                return
            suppressed = seen[1] if seen else 0
            _audit_seen[(event, ip)] = [now, 0]
            if len(_audit_seen) > 5000:
                for k in [k for k, v in _audit_seen.items() if now - v[0] >= 60]:
                    del _audit_seen[k]
    parts = ["ts=" + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "ev=" + _SAFE.sub("_", event)]
    if ip:
        parts.append("ip=" + _SAFE.sub("_", ip))
    if tid:
        parts.append("tid=" + _SAFE.sub("_", tid))
    parts += [k + "=" + (_SAFE_PATH if k == "path" else _SAFE).sub("_", str(v)) for k, v in fields.items()]
    if suppressed:
        parts.append(f"suppressed={suppressed}")
    print(" ".join(parts), flush=True)


# ------------------------------------------------------------------ tokens --
def b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64u_dec(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_token() -> str:
    payload = json.dumps({"v": 1, "id": b64u(os.urandom(12)),
                          "exp": int(time.time()) + args.token_days * 86400},
                         separators=(",", ":")).encode()
    return b64u(payload) + "." + b64u(hmac.new(SECRET, payload, hashlib.sha256).digest())


_revoked = {"mtime": 0.0, "ids": frozenset()}


def revoked_ids():
    if not args.revoked_file:
        return frozenset()
    try:
        m = os.stat(args.revoked_file).st_mtime
        if m != _revoked["mtime"]:
            with open(args.revoked_file) as f:
                _revoked["ids"] = frozenset(l.strip() for l in f if l.strip() and not l.startswith("#"))
            _revoked["mtime"] = m
    except OSError:
        pass
    return _revoked["ids"]


def verify_token(header: str):
    """Returns the token id if the bearer token is genuine, unexpired and not revoked, else None."""
    if not header.startswith("Bearer ") or len(header) > 600:
        return None
    if STATIC_TOKEN and hmac.compare_digest(hashlib.sha256(header[7:].strip().encode()).digest(), STATIC_DIGEST):
        return "static"
    if not SECRET:
        return None
    try:
        p, sig = header[7:].strip().split(".")
        payload = b64u_dec(p)
        expected = hmac.new(SECRET, payload, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, b64u_dec(sig)):
            return None
        d = json.loads(payload)
        if d.get("v") != 1 or d["exp"] < time.time() or d["id"] in revoked_ids():
            return None
        return str(d["id"])
    except Exception:
        return None


TURNSTILE_HOSTNAMES = [h.strip().lower() for h in os.environ.get("WRIST01_TURNSTILE_HOSTNAMES", "").split(",") if h.strip()]


def turnstile_ok(response: str, ip: str = "") -> bool:
    """Server-side siteverify. Cloudflare rejects a token it has already seen, so a replay fails here."""
    if args.dev_register:
        return True
    if not response or len(response) > 2048:
        return False
    fields = {"secret": TURNSTILE_SECRET, "response": response}
    if ip:
        fields["remoteip"] = ip
    data = urllib.parse.urlencode(fields).encode()
    try:
        with urllib.request.urlopen("https://challenges.cloudflare.com/turnstile/v0/siteverify",
                                    data=data, timeout=10) as r:
            result = json.load(r)
    except Exception:
        return False
    if not result.get("success"):
        return False
    # Optional: the widget must have been solved on one of our own hostnames (WRIST01_TURNSTILE_HOSTNAMES).
    return not TURNSTILE_HOSTNAMES or str(result.get("hostname", "")).lower() in TURNSTILE_HOSTNAMES


reg_stamps = defaultdict(list)      # hashed client IP -> timestamps; memory only

# ------------------------------------------------------------ client IP ----
def parse_cidrs(text: str):
    nets = []
    for part in text.split(","):
        part = part.strip()
        if part:
            nets.append(ipaddress.ip_network(part, strict=False))
    return nets


def in_nets(ip, nets) -> bool:
    return any(ip.version == n.version and ip in n for n in nets)


def to_ip(text: str):
    try:
        return ipaddress.ip_address(text.strip().strip("[]"))
    except ValueError:
        return None


def resolve_client_ip(peer: str, headers, trusted, header_names) -> str:
    """The client IP for rate limiting. Forwarding headers are only believed when the direct
    TCP peer is a trusted proxy; otherwise anybody could claim any address and dodge the limits."""
    p = to_ip(peer)
    if p is None or not trusted or not in_nets(p, trusted):
        return peer
    for name in header_names:
        value = headers.get(name, "")
        if not value:
            continue
        if name.lower() == "x-forwarded-for":
            # the chain is "client, proxy1, proxy2": walk from the right, skip our own proxies
            for item in reversed(value.split(",")):
                ip = to_ip(item)
                if ip is not None and not in_nets(ip, trusted):
                    return str(ip)
        else:
            ip = to_ip(value.split(",")[0])
            if ip is not None:
                return str(ip)
    return peer


def limit_key(ip: str) -> str:
    """IPv6 users get whole /64 networks, so one person cannot dodge the limits with many addresses."""
    a = to_ip(ip)
    if a is not None and a.version == 6:
        return str(ipaddress.ip_network(f"{a}/64", strict=False))
    return ip


try:
    TRUSTED = parse_cidrs(args.trusted_proxies)
except ValueError as e:
    sys.exit(f"--trusted-proxies: {e}")
IP_HEADERS = [h.strip() for h in args.ip_headers.split(",") if h.strip()]

REG_SALT = os.urandom(16)


def register_allowed(ip: str) -> bool:
    k = hashlib.sha256(REG_SALT + limit_key(ip).encode()).hexdigest()
    now = time.time()
    with lock:
        reg_stamps[k] = [t for t in reg_stamps[k] if now - t < 86400]
        if len(reg_stamps[k]) >= args.register_per_day:
            return False
        reg_stamps[k].append(now)
    return True


SETUP_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>wrist01 – Get a token</title>
<style>body{font-family:system-ui,sans-serif;max-width:34rem;margin:2rem auto;padding:0 1rem;line-height:1.5}
button{font-size:1.1rem;padding:.6rem 1.1rem}textarea{width:100%;box-sizing:border-box;font:0.85rem monospace;height:7rem}
#msg{margin:1rem 0;font-weight:600}small{color:#555}</style></head><body>
<p><a href="/">wrist01</a></p>
<h1>Get a token</h1>
<p>You use the token to access the transcription service from the wrist01 app. Confirm that you are not a robot.
No account is created.</p>
__WIDGET__
<p id="msg"></p>
<div id="out" hidden>
<p>Copy the token into the wrist01 settings (Pebble app → wrist01 → settings → Token).</p>
<textarea id="tok" readonly></textarea>
<p><button onclick="copyTok()">Copy</button></p>
<p><small>The token is valid for __DAYS__ days. Keep it like a password.</small></p>
</div>
<p><small>By getting a token you accept the <a href="/terms">terms of use</a> and acknowledge the
<a href="/privacy">privacy policy</a>.</small></p>
<script>
let asked=false;      // one token per page view: Turnstile calls back again whenever it refreshes its own token
async function done(resp){
  if(asked) return;
  asked=true;
  const m=document.getElementById('msg'); m.textContent='…';
  try{
    const r=await fetch('/register',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({response:resp})});
    const j=await r.json();
    if(!r.ok||!j.token){m.textContent='Failed: '+(j.error||r.status)+' (reload the page to try again)';return;}
    m.textContent='';
    document.getElementById('tok').value=j.token;
    document.getElementById('out').hidden=false;
  }catch(e){m.textContent='Network error (reload the page to try again)';asked=false;}
}
function copyTok(){const t=document.getElementById('tok');t.select();document.execCommand('copy');}
</script></body></html>"""

WIDGET_TURNSTILE = ('<script src="https://challenges.cloudflare.com/turnstile/v0/api.js" async defer></script>'
                    '<div class="cf-turnstile" data-sitekey="__KEY__" data-callback="done" data-refresh-expired="manual"></div>')
WIDGET_DEV = '<button onclick="done(\'dev\')">Get a token (test only)</button>'


# ------------------------------------------------------------------ site ----
SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")
CSP_SITE = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
CSP_SETUP = ("default-src 'none'; script-src 'unsafe-inline' https://challenges.cloudflare.com; "
             "frame-src https://challenges.cloudflare.com; style-src 'unsafe-inline'; connect-src 'self'; "
             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
ROUTES = {"/": "index", "/terms": "terms", "/privacy": "privacy", "/imprint": "imprint"}
TITLES = {"index": "wrist01 – voice notes from your wrist", "terms": "wrist01 – Terms of use",
          "privacy": "wrist01 – Privacy policy", "imprint": "wrist01 – Imprint"}
NAV = [("/", "Home"), ("/setup", "Get a token"), ("/terms", "Terms"), ("/privacy", "Privacy"), ("/imprint", "Imprint")]
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>body{font-family:system-ui,sans-serif;max-width:44rem;margin:0 auto;padding:0 1rem 3rem;line-height:1.55;color:#222}
nav{padding:1rem 0;border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:.4rem 1.2rem}nav a{text-decoration:none}
.lead{font-size:1.2rem;color:#444}pre{background:#f4f4f4;padding:.8rem;overflow-x:auto;font-size:.8rem}
h2{margin-top:2rem}footer{margin-top:3rem;color:#666;font-size:.85rem}</style></head><body>
<nav>__NAV__</nav><main>__BODY__</main>
<footer>wrist01 – __FOOT__<br><small>__VERSION__</small></footer></body></html>"""


def site_vars() -> dict:
    env = lambda k, d: os.environ.get("WRIST01_SITE_" + k) or d      # empty counts as unset
    todo = "[please fill in]"
    v = {"OPERATOR": env("OPERATOR", todo), "ADDRESS": env("ADDRESS", todo), "EMAIL": env("EMAIL", todo),
         "HOSTING": env("HOSTING", todo), "LEGAL_EXTRA": env("LEGAL_EXTRA", ""),
         "INFRA_LOGS": env("INFRA_LOGS", ""), "LOG_RETENTION": env("LOG_RETENTION", todo), "CLOUDFLARE_NOTE": env("CLOUDFLARE_NOTE", ""),
         "DATE": env("DATE", time.strftime("%d %B %Y")),
         "MAX_SECONDS": str(args.max_seconds), "DAILY_MIN": str(args.daily_seconds // 60),
         "IP_DAILY_MIN": str(args.ip_daily_seconds // 60), "TTL_MIN": str(args.result_ttl // 60)}
    return {k: html_escape(x) for k, x in v.items()}


def render_site() -> dict:
    """path -> finished HTML bytes. Rendered once at start; the page texts live in site/*.html."""
    vars_ = site_vars()
    nav = "".join(f'<a href="{h}">{t}</a>' for h, t in NAV if not (STATIC_ONLY and h == "/setup"))
    pages = {}
    for path, name in ROUTES.items():
        with open(os.path.join(SITE_DIR, f"{name}.html"), encoding="utf-8") as f:
            body = f.read()
        if STATIC_ONLY:                                  # no token page on a single-user server
            body = "".join(l for l in body.splitlines(True) if 'href="/setup"' not in l)
        for k, x in vars_.items():
            body = body.replace("{{" + k + "}}", x)
        page = (PAGE.replace("__TITLE__", TITLES[name]).replace("__NAV__", nav)
                .replace("__FOOT__", "independent project, not affiliated with Core Devices").replace("__VERSION__", html_escape(VERSION_TEXT)).replace("__BODY__", body))
        pages[path] = page.encode()
    return pages


def decode_adpcm(body: bytes) -> np.ndarray:
    out = np.empty((len(body) // BLOCK_SIZE) * BLOCK_SAMPLES, dtype=np.int16)
    pos = 0
    for off in range(0, len(body), BLOCK_SIZE):
        pred = int.from_bytes(body[off:off + 2], "little", signed=True)
        idx = min(88, body[off + 2])
        data = body[off + 4:off + BLOCK_SIZE]
        for b in data:
            for code in (b & 15, b >> 4):
                step = STEP[idx]
                diff = step >> 3
                if code & 4: diff += step
                if code & 2: diff += step >> 1
                if code & 1: diff += step >> 2
                pred += -diff if code & 8 else diff
                pred = 32767 if pred > 32767 else -32768 if pred < -32768 else pred
                idx = max(0, min(88, idx + INDEX_ADJ[code & 7]))
                out[pos] = pred
                pos += 1
    return out


def resample_16k(pcm: np.ndarray, rate: int) -> np.ndarray:
    x = pcm.astype(np.float32) / 32768.0
    if rate == 16000:
        return x
    n = len(x) * 2          # 8 kHz -> 16 kHz, linear interpolation
    return np.interp(np.arange(n) / 2.0, np.arange(len(x)), x).astype(np.float32)


ip_usage = defaultdict(lambda: {"day": 0, "seconds": 0.0, "stamps": []})


def ip_key(ip: str) -> str:
    return hashlib.sha256(REG_SALT + b"t" + limit_key(ip).encode()).hexdigest()


def ip_check(ip: str, limit: int = 0, kind: str = ""):
    """Per-IP request rate (booked before the token is checked). `kind` keeps polling apart from uploads.
    Returns None if allowed, else (status, message, retry_after). RAM only, keyed by salted hash."""
    now = time.time()
    day = int(now // 86400)
    k = ip_key(ip) + kind
    limit = limit or args.ip_per_minute
    with lock:
        if len(ip_usage) > 20000:                       # forget idle entries
            for key in [x for x, v in ip_usage.items() if not v["stamps"] or now - v["stamps"][-1] > 3600]:
                del ip_usage[key]
        u = ip_usage[k]
        if u["day"] != day:
            u["day"], u["seconds"] = day, 0.0
        u["stamps"] = [t for t in u["stamps"] if now - t < 60]
        if len(u["stamps"]) >= limit:
            return 429, "too many requests (IP)", 60
        u["stamps"].append(now)
    return None


def ip_check_seconds(ip: str, seconds: float):
    """Books the audio seconds of an accepted clip against the IP's daily budget."""
    now = time.time()
    day = int(now // 86400)
    with lock:
        u = ip_usage[ip_key(ip)]
        if u["day"] != day:
            u["day"], u["seconds"] = day, 0.0
        if u["seconds"] + seconds > args.ip_daily_seconds:
            return 429, "daily limit reached (IP)", 3600
        u["seconds"] += seconds
    return None


def ip_refund(ip: str, seconds: float):
    with lock:
        u = ip_usage[ip_key(ip)]
        u["seconds"] = max(0.0, u["seconds"] - seconds)


def check_limits(uid: str, seconds: float):
    """Returns None if allowed (and books the usage), else (status, message, retry_after)."""
    now = time.time()
    day = int(now // 86400)
    with lock:
        u = usage[uid]
        if u["day"] != day:
            u["day"], u["seconds"] = day, 0.0
        u["stamps"] = [t for t in u["stamps"] if now - t < 60]
        if len(u["stamps"]) >= args.per_minute:
            return 429, "too many requests", 30
        if u["seconds"] + seconds > args.daily_seconds:
            return 429, "daily limit reached", 3600
        u["stamps"].append(now)
        u["seconds"] += seconds
    return None


def refund(uid: str, seconds: float):
    with lock:
        usage[uid]["seconds"] = max(0.0, usage[uid]["seconds"] - seconds)


# ----------------------------------------------- worker process on demand ----
LANGS_RE = re.compile(r"^[a-z]{2,3}(,[a-z]{2,3}){0,4}$")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
_worker = None
last_activity = time.time()
active = 0


def start_worker():
    global _worker
    print(f"starting worker (model {args.model}) ...", flush=True)
    t = time.time()
    # the worker never sees our secrets
    env = {k: v for k, v in os.environ.items() if not k.startswith("WRIST01_")}
    proc = subprocess.Popen([sys.executable, "-I", WORKER, args.model, str(args.threads), "1" if args.vad else "0"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    if proc.stdout.readline() != b"R\n":
        proc.kill()
        raise RuntimeError("worker failed to start")
    _worker = proc
    print(f"worker ready in {time.time() - t:.1f}s", flush=True)


def stop_worker():
    global _worker
    proc, _worker = _worker, None
    if proc is None:
        return
    try:
        proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    print("worker stopped", flush=True)


def transcribe(audio, lang):
    """Called while holding model_gate. Returns (text, language)."""
    if _worker is None or _worker.poll() is not None:
        start_worker()
    try:
        lang_b = (lang or "").encode()[:32].ljust(32, b"\0")
        raw = audio.tobytes()
        _worker.stdin.write(struct.pack("<I", len(raw)) + lang_b + raw)
        _worker.stdin.flush()
        n = struct.unpack("<I", _worker.stdout.read(4))[0]
        out = json.loads(_worker.stdout.read(n))
    except Exception:
        stop_worker()
        raise
    if "error" in out:
        raise RuntimeError(out["error"])
    return out["text"], out["language"]


# ------------------------------------------------------------- jobs (RAM) ----
RID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
JID_RE = re.compile(r"^[A-Za-z0-9_-]{16,32}$")
jobs = {}                      # id -> job dict
job_keys = {}                  # (token id, recording id) -> job id
job_queue = []                 # ids waiting, oldest first
job_cv = threading.Condition()


def job_pending_for(uid):
    return sum(1 for j in jobs.values() if j["uid"] == uid and j["state"] in ("queued", "running"))


def drop_job(jid):
    j = jobs.pop(jid, None)
    if j:
        job_keys.pop((j["uid"], j["rid"]), None)
        if jid in job_queue:
            job_queue.remove(jid)


def sweep_jobs():
    """Caller holds job_cv. Forget jobs older than the TTL (finished ones count from the finish)."""
    now = time.time()
    for jid in [i for i, j in jobs.items() if now - (j["done_at"] or j["created"]) > args.result_ttl]:
        drop_job(jid)


def enqueue_job(uid, rid, body, rate, languages, seconds, ip):
    """Returns (job id, None) or (None, (status, message, retry_after))."""
    with job_cv:
        sweep_jobs()
        if len(job_queue) >= args.queue_max:
            return None, (429, "busy", 60)
        if job_pending_for(uid) >= args.jobs_per_token:
            return None, (429, "too many open jobs", 60)
        jid = base64.urlsafe_b64encode(os.urandom(16)).decode().rstrip("=")
        jobs[jid] = {"id": jid, "uid": uid, "rid": rid, "state": "queued", "audio": body, "rate": rate,
                     "languages": languages, "seconds": seconds, "ip": ip, "created": time.time(),
                     "done_at": None, "text": "", "language": "", "error": ""}
        job_keys[(uid, rid)] = jid
        job_queue.append(jid)
        job_cv.notify()
    return jid, None


def job_worker():
    global active, last_activity
    while True:
        with job_cv:
            while not job_queue:
                job_cv.wait(timeout=30)
                sweep_jobs()
            jid = job_queue.pop(0)
            j = jobs.get(jid)
            if j is None or j["state"] != "queued":
                continue
            j["state"] = "running"
        with lock:
            active += 1
        try:
            with model_gate:
                audio = resample_16k(decode_adpcm(j["audio"]), j["rate"])
                text, language = transcribe(audio, j["languages"])
            j["text"], j["language"], j["state"] = text, language, "done"
        except Exception:
            refund(j["uid"], j["seconds"])
            ip_refund(j["ip"], j["seconds"])
            j["error"], j["state"] = "internal", "failed"
        finally:
            audit("job_finished", j["ip"], j["uid"], state=j["state"], seconds=round(j["seconds"], 1))
            j["audio"] = None                     # the recording is gone as soon as it is processed
            j["ip"] = ""
            j["done_at"] = time.time()
            with lock:
                active -= 1
                last_activity = time.time()


def tracked(fn):
    """Counts in-flight requests and remembers when the last one finished."""
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        global active, last_activity
        with lock:
            active += 1
        try:
            return fn(self, *a, **kw)
        finally:
            with lock:
                active -= 1
                last_activity = time.time()
    return wrapper


def idle_watcher():
    while True:
        time.sleep(5)
        if args.idle_seconds <= 0:
            continue
        with lock:
            idle, busy = time.time() - last_activity, active > 0
        with job_cv:
            busy = busy or bool(job_queue)
        if busy or idle < args.idle_seconds:
            continue
        if _worker is not None and model_gate.acquire(blocking=False):
            try:
                stop_worker()
            finally:
                model_gate.release()


SITE_PAGES = {}


class H(BaseHTTPRequestHandler):
    server_version = "wrist01"

    def log_message(self, *a):          # the stdlib's own format would contain the raw request line
        pass

    def log_request(self, code="-", size="-"):
        """One audit line per URL call: method, path (no query string, job ids masked), status, IP."""
        try:
            audit("request", self.client_ip(), method=self.command or "-", path=log_path(self.path or ""),
                  status=code, throttle=log_path(self.path or "") == "/health")   # probes: one line a minute
        except Exception:
            pass

    def html(self, code, body, csp=CSP_SITE, cache="public, max-age=300"):
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", csp)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code, obj=None, retry=None):
        body = json.dumps(obj or {}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if retry:
            self.send_header("Retry-After", str(retry))
        self.end_headers()
        self.wfile.write(body)

    def client_ip(self):
        return resolve_client_ip(self.client_address[0], self.headers, TRUSTED, IP_HEADERS)

    @tracked
    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True, "version": VERSION, "build": BUILD})
        if self.path == "/setup":
            if STATIC_ONLY:
                return self.reply(404, {"error": "not available: this server uses a fixed token"})
            widget = WIDGET_DEV if args.dev_register else WIDGET_TURNSTILE.replace("__KEY__", TURNSTILE_SITEKEY)
            body = SETUP_PAGE.replace("__WIDGET__", widget).replace("__DAYS__", str(args.token_days)).encode()
            return self.html(200, body, csp=CSP_SETUP, cache="no-store")
        path = self.path.split("?", 1)[0]
        site = SITE_PAGES.get(path.rstrip("/") or "/")
        if site is not None:
            return self.html(200, site)
        if self.path.startswith("/jobs/"):
            j = self.job_for_request()
            if j is None:
                return
            if j["state"] == "done":
                audit("pickup", self.client_ip(), j["uid"], state="done")
                return self.reply(200, {"state": "done", "text": j["text"], "language": j["language"],
                                        "seconds": round(j["seconds"], 1)})
            if j["state"] == "failed":
                audit("pickup", self.client_ip(), j["uid"], state="failed")
                return self.reply(200, {"state": "failed", "error": j["error"]})
            return self.reply(200, {"state": j["state"]})
        self.reply(404)

    def do_register(self):
        ip = self.client_ip()
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 4096:
                audit("register_denied", ip, reason="body", throttle=True)
                return self.reply(400, {"error": "body"})
            resp = json.loads(self.rfile.read(n)).get("response", "")
        except Exception:
            audit("register_denied", ip, reason="body", throttle=True)
            return self.reply(400, {"error": "body"})
        if not register_allowed(ip):
            audit("register_denied", ip, reason="too_many", throttle=True)
            return self.reply(429, {"error": "too many registrations"}, 3600)
        if not turnstile_ok(str(resp), ip):
            audit("register_denied", ip, reason="turnstile", throttle=True)
            return self.reply(403, {"error": "verification failed"})
        audit("register_ok", ip)
        self.reply(200, {"token": issue_token()})

    def deny(self, code, message, ip, uid="", event="rejected", retry=None, **fields):
        audit(event, ip, uid, throttle=True, **fields)
        return self.reply(code, {"error": message}, retry)

    def intake(self, jobs_api):
        """Everything both upload endpoints share. Returns a dict, or None after having replied."""
        ip = self.client_ip()
        limited = ip_check(ip)                       # first: also throttles token guessing
        if limited:
            return self.deny(limited[0], limited[1], ip, event="rate_limited", retry=limited[2], scope="ip")
        uid = verify_token(self.headers.get("Authorization", ""))
        if not uid:
            return self.deny(401, "token", ip, event="auth_failed", where="upload")
        if self.headers.get("X-Format") != "ima-adpcm-244-v1":
            return self.deny(400, "format", ip, uid, reason="format")
        try:
            rate = int(self.headers.get("X-Sample-Rate", "8000"))
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.deny(400, "header", ip, uid, reason="header")
        if rate not in (8000, 16000) or n <= 0 or n % BLOCK_SIZE:
            return self.deny(400, "body", ip, uid, reason="body")
        seconds = n // BLOCK_SIZE * BLOCK_SAMPLES / rate
        if seconds > args.max_seconds:
            return self.deny(413, "too long", ip, uid, reason="too_long")
        languages = (self.headers.get("X-Languages") or "").strip().lower()
        if languages and not LANGS_RE.match(languages):
            return self.deny(400, "X-Languages", ip, uid, reason="languages")
        rid = self.headers.get("X-Recording-Id", "")
        if jobs_api and not RID_RE.match(rid):
            return self.deny(400, "X-Recording-Id", ip, uid, reason="recording_id")
        body = self.rfile.read(n)
        if jobs_api:                                 # the same recording again: hand out the job we have
            existing = None
            with job_cv:
                sweep_jobs()
                jid = job_keys.get((uid, rid))
                if jid and jid in jobs:
                    existing = (jid, jobs[jid]["state"])
            if existing:                             # outside job_cv: audit() takes another lock
                audit("job_repeat", ip, uid, throttle=True)
                return self.reply(202, {"id": existing[0], "state": existing[1]})
        limited = check_limits(uid, seconds)
        if limited:
            return self.deny(limited[0], limited[1], ip, uid, event="rate_limited", retry=limited[2], scope="token")
        limited = ip_check_seconds(ip, seconds)
        if limited:
            refund(uid, seconds)
            return self.deny(limited[0], limited[1], ip, uid, event="rate_limited", retry=limited[2], scope="ip_daily")
        return {"uid": uid, "ip": ip, "rate": rate, "seconds": seconds, "languages": languages,
                "rid": rid, "body": body}

    @tracked
    def do_POST(self):
        if self.path == "/register":
            if STATIC_ONLY:
                return self.reply(404, {"error": "not available: this server uses a fixed token"})
            return self.do_register()
        if self.path == "/jobs":
            c = self.intake(True)
            if c is None:
                return
            jid, err = enqueue_job(c["uid"], c["rid"], c["body"], c["rate"], c["languages"], c["seconds"], c["ip"])
            if err:
                refund(c["uid"], c["seconds"])
                ip_refund(c["ip"], c["seconds"])
                return self.deny(err[0], err[1], c["ip"], c["uid"], event="rate_limited", retry=err[2], scope="queue")
            audit("job_accepted", c["ip"], c["uid"], seconds=round(c["seconds"], 1))
            return self.reply(202, {"id": jid, "state": "queued"})
        if self.path != "/transcribe":
            return self.reply(404)
        c = self.intake(False)
        if c is None:
            return
        uid, ip, seconds = c["uid"], c["ip"], c["seconds"]
        if not model_gate.acquire(timeout=args.queue_wait):
            refund(uid, seconds)
            ip_refund(ip, seconds)
            return self.reply(429, {"error": "busy"}, 30)
        try:
            audio = resample_16k(decode_adpcm(c["body"]), c["rate"])
            text, language = transcribe(audio, c["languages"])
        except Exception:
            refund(uid, seconds)
            ip_refund(ip, seconds)
            return self.reply(500, {"error": "internal"})
        finally:
            model_gate.release()
        audit("transcribed", ip, uid, seconds=round(seconds, 1))
        self.reply(200, {"text": text, "language": language, "seconds": round(seconds, 1)})

    def job_for_request(self):
        """Auth + lookup for GET/DELETE /jobs/<id>. Returns the job or None after having replied."""
        ip = self.client_ip()
        limited = ip_check(ip, args.ip_poll_per_minute, "p")
        if limited:
            return self.deny(limited[0], limited[1], ip, event="rate_limited", retry=limited[2], scope="poll")
        uid = verify_token(self.headers.get("Authorization", ""))
        if not uid:
            return self.deny(401, "token", ip, event="auth_failed", where="job")
        jid = self.path[len("/jobs/"):]
        with job_cv:
            sweep_jobs()                              # expired results are gone, whatever else happens
            j = jobs.get(jid) if JID_RE.match(jid) else None
            found = dict(j, audio=None) if j is not None and j["uid"] == uid else None
        if found is None:                             # outside job_cv: audit() takes another lock
            return self.deny(404, "unknown", ip, uid, event="unknown_job")
        return found

    @tracked
    def do_DELETE(self):
        if not self.path.startswith("/jobs/"):
            return self.reply(404)
        j = self.job_for_request()
        if j is None:
            return
        with job_cv:
            if jobs.get(j["id"], {}).get("state") == "queued":
                drop_job(j["id"])
            elif j["state"] in ("done", "failed"):
                drop_job(j["id"])
        audit("job_deleted", self.client_ip(), j["uid"])
        self.reply(200, {"ok": True})


class Server(ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    SITE_PAGES = render_site()
    srv = Server((args.host, args.port), H)
    threading.Thread(target=idle_watcher, daemon=True).start()
    threading.Thread(target=job_worker, daemon=True).start()
    print(f"ready version={VERSION} build={BUILD}" + (f" commit={COMMIT}" if COMMIT else ""), flush=True)
    srv.serve_forever()
