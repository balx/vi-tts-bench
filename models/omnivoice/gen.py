"""Any OmniVoice checkpoint (G-OmniVoice, KhanhTTS, base OmniVoice), cloning the reference voice:
    uv run --project models/omnivoice models/omnivoice/gen.py runs/g-omnivoice --repo g-group-ai-lab/g-omnivoice"""
import json, os, sys, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
ap.add_argument('--cpu', action='store_true', help='run on the CPU only (for the speed column)')
ap.add_argument('--repo', required=True)
ap.add_argument('--steps', type=int, help='diffusion steps (model default: 32)')
a = ap.parse_args()
import numpy as np, soundfile as sf, torch
from omnivoice import OmniVoice, OmniVoiceGenerationConfig
dev = 'cpu' if a.cpu else 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
m = OmniVoice.from_pretrained(a.repo, device_map=dev, dtype=torch.float32 if dev == 'cpu' else torch.float16)
cfg = dict(generation_config=OmniVoiceGenerationConfig(num_step=a.steps)) if a.steps else {}
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
ref_text = {v: open(f'data/refs/{v}.txt', encoding='utf-8').read().strip() for v in {s['voice'] for s in S}}
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True); T = {}; torch.manual_seed(k); np.random.seed(k)
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        t0 = time.time()
        y = m.generate(text=s['text'], ref_audio=f"data/refs/{s['voice']}.wav", ref_text=ref_text[s['voice']], **cfg)[0]
        T[s['id']] = [round(time.time() - t0, 3), round(len(y) / 24000, 3)]  # seconds to generate, seconds of audio
        sf.write(f"{d}/{s['id']}.wav", y, 24000); print(k, s['id'], round(len(y) / 24000, 2), flush=True)
    json.dump(T, open(f'{d}/time.json', 'w'), indent=0)
