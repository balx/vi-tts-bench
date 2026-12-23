"""VieNeu-TTS v3 Turbo or Nano, cloning the reference voice:
    uv run --project models/vieneu models/vieneu/gen.py runs/vieneu-v3-turbo [--mode v3nano]"""
import json, os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
ap.add_argument('--mode', default='v3turbo')
a = ap.parse_args()
import numpy as np, soundfile as sf
from vieneu import Vieneu
tts = Vieneu(mode=a.mode)
SR = 48000 if a.mode == 'v3turbo' else 24000
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True); np.random.seed(k)
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        y = np.asarray(tts.infer(s['text'], ref_audio=f"data/refs/{s['voice']}.wav"), dtype=np.float32)
        sf.write(f"{d}/{s['id']}.wav", y, SR); print(k, s['id'], round(len(y) / SR, 2), flush=True)
