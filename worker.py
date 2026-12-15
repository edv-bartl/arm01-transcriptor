#!/usr/bin/env python3
"""Transcription worker. Started on demand by service.py, killed after the idle period, so the
model (and the heavy libraries) are only in RAM while somebody actually needs them.

stdin : repeated  <u32 n_bytes><32-byte language list "de" or "de,en,it", NUL padded (empty = auto)><n_bytes of float32 16 kHz mono>
stdout: b"R\n" once the model is loaded, then per request <u32 n><n bytes of JSON>
"""
import json, struct, sys

real_out = sys.stdout.buffer
sys.stdout = sys.stderr                     # keep library chatter off the protocol channel
model_name, threads, vad = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"

import numpy as np                           # noqa: E402
from faster_whisper import WhisperModel      # noqa: E402

model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
real_out.write(b"R\n")
real_out.flush()
inp = sys.stdin.buffer


def read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = inp.read(n - len(buf))
        if not chunk:
            sys.exit(0)                      # parent closed the pipe
        buf += chunk
    return buf


while True:
    n = struct.unpack("<I", read_exact(4))[0]
    allowed = [l for l in read_exact(32).rstrip(b"\0").decode().split(",") if l]
    audio = np.frombuffer(read_exact(n), dtype=np.float32)
    try:
        lang = None
        if len(allowed) == 1:
            lang = allowed[0]
        elif allowed:                        # several languages: pick the likeliest of those only
            probs = dict(model.detect_language(audio)[2])
            lang = max(allowed, key=lambda l: probs.get(l, 0.0))
        segs, info = model.transcribe(audio, language=lang, beam_size=5, vad_filter=vad,
                                      condition_on_previous_text=False)
        out = {"text": " ".join(s.text.strip() for s in segs).strip(), "language": info.language}
    except Exception as e:                   # noqa: BLE001
        out = {"error": type(e).__name__}
    data = json.dumps(out).encode()
    real_out.write(struct.pack("<I", len(data)) + data)
    real_out.flush()
