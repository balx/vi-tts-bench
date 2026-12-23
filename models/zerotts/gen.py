"""ZeroTTS (preset voices: this release cannot clone from audio): uv run --project models/zerotts models/zerotts/gen.py runs/zerotts"""
import json, os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
a = ap.parse_args()
import numpy as np, soundfile as sf
from zerotts import ZeroTTS
VOICE = {'female': 'baotrang', 'male': 'quangminh'}  # the news-reading presets, closest to the FLEURS read speech
tts = ZeroTTS.from_pretrained('zeroweight-ai/ZeroTTS')
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True); np.random.seed(k)
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        y = np.asarray(tts.synthesize(s['text'], voice=VOICE[s['voice']]), dtype=np.float32).reshape(-1)
        sf.write(f"{d}/{s['id']}.wav", y, tts.sample_rate); print(k, s['id'], round(len(y) / tts.sample_rate, 2), flush=True)
