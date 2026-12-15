#!/usr/bin/env python3
"""Encode a WAV/any audio file into the watch's block format (for testing service.py).
   python3 encode_adpcm.py in.wav out.adpcm [rate=8000]"""
import subprocess, sys
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
STEP = [7,8,9,10,11,12,13,14,16,17,19,21,23,25,28,31,34,37,41,45,50,55,60,66,73,80,88,97,107,118,130,143,157,173,190,209,230,253,279,307,337,371,408,449,494,544,598,658,724,796,876,963,1060,1166,1282,1411,1552,1707,1878,2066,2272,2499,2749,3024,3327,3660,4026,4428,4871,5358,5894,6484,7132,7845,8630,9493,10442,11487,12635,13899,15289,16818,18500,20350,22385,24623,27086,29794,32767]
ADJ = [-1,-1,-1,-1,2,4,6,8]
src, dst = sys.argv[1], sys.argv[2]
rate = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
pcm = np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',src,'-f','s16le','-ac','1','-ar',str(rate),'-'],
                                   capture_output=True, check=True).stdout, dtype=np.int16)
pcm = np.concatenate([pcm, np.full((-len(pcm)) % 480, pcm[-1] if len(pcm) else 0, dtype=np.int16)])
pred, idx, out = 0, 0, bytearray()
for b in range(0, len(pcm), 480):
    out += pred.to_bytes(2, 'little', signed=True) + bytes([idx, 0])
    codes = []
    for s in pcm[b:b+480]:
        step = STEP[idx]; diff = int(s) - pred; code = 0
        if diff < 0: code = 8; diff = -diff
        vp = step >> 3
        if diff >= step: code |= 4; diff -= step; vp += step
        step >>= 1
        if diff >= step: code |= 2; diff -= step; vp += step
        step >>= 1
        if diff >= step: code |= 1; vp += step
        pred = max(-32768, min(32767, pred + (-vp if code & 8 else vp)))
        idx = max(0, min(88, idx + ADJ[code & 7]))
        codes.append(code)
    out += bytes(codes[i] | (codes[i+1] << 4) for i in range(0, 480, 2))
open(dst, 'wb').write(out)
print(f'{len(out)} bytes, {len(pcm)/rate:.1f} s')
