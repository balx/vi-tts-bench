"""KorvaTTS (preset voices): uv run --project models/korvatts models/korvatts/gen.py runs/korvatts"""
import json, os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
a = ap.parse_args()
import numpy as np, soundfile as sf
from korvatts import TTS
VOICE = {'female': 'phuong_linh', 'male': 'hoang_nam'}  # news and announcement presets
tts = TTS()
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True)
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        y, _ = tts.synthesize(s['text'], voice=VOICE[s['voice']], lang='vi', seed=k)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        sf.write(f"{d}/{s['id']}.wav", y, 44100); print(k, s['id'], round(len(y) / 44100, 2), flush=True)
