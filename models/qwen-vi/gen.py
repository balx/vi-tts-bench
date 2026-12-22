"""Qwen3-TTS 1.7B fine-tuned for Vietnamese (beyoru), via mlx-audio on Apple silicon:
    uv run --project models/qwen-vi models/qwen-vi/gen.py runs/qwen3-tts-vi"""
import json, os, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
ap.add_argument('--repo', default='beyoru/Qwen3-TTS-12Hz-1.7B-Vi')
a = ap.parse_args()
import numpy as np, soundfile as sf, mlx.core as mx
from mlx_audio.tts.utils import load_model
m = load_model(a.repo)
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
ref_text = {v: open(f'data/refs/{v}.txt', encoding='utf-8').read().strip() for v in {s['voice'] for s in S}}
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True); mx.random.seed(k); np.random.seed(k)
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        y = np.concatenate([np.array(g.audio) for g in m.generate(text=s['text'], ref_audio=f"data/refs/{s['voice']}.wav",
                            ref_text=ref_text[s['voice']], lang_code='auto', split_pattern='')]).astype(np.float32)
        sf.write(f"{d}/{s['id']}.wav", y, m.sample_rate); print(k, s['id'], round(len(y) / m.sample_rate, 2), flush=True)
