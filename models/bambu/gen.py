"""Bambu Breeze (Kokoro fine-tune, preset voices, deterministic so one take), ONNX on CPU:
    uv run --project models/bambu models/bambu/gen.py runs/bambu-breeze --takes 1"""
import json, os, sys, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--takes', type=int, default=3)
ap.add_argument('--sentences', default='data/sentences.jsonl'); ap.add_argument('--only', default='')
ap.add_argument('--cpu', action='store_true', help='run on the CPU only (for the speed column)')
ap.add_argument('--revision', default='main')
a = ap.parse_args()
import numpy as np, soundfile as sf
from huggingface_hub import snapshot_download
# real files, not cache symlinks: the code finds kokoro_config.json next to its own (resolved) path
root = snapshot_download('Achilles822/bambu-breeze', revision=a.revision, local_dir='runs/cache/bambu-breeze',
                         allow_patterns=['code/*', 'voices/*', 'onnx/bambu_bert.onnx', 'onnx/bambu_synth.onnx'], ignore_patterns=['*.t7'])
sys.path[:0] = [f'{root}/code', f'{root}/code/src']
from bambu_onnx import Bambu
from may_kokoro.tokens import encode_ids
VOICE = {'female': 'vi_nu2_bac', 'male': 'vi_nam1_bac'}  # the voices the model card recommends first
tts = Bambu(f'{root}/onnx')  # onnxruntime picks the thread count, as for the other ONNX models
S = [json.loads(l) for l in open(a.sentences, encoding='utf-8')]
for k in range(1, a.takes + 1):
    d = f'{a.out}/take{k}'; os.makedirs(d, exist_ok=True); T = {}
    for s in S:
        if a.only and s['id'] not in a.only.split(','): continue
        t0 = time.time()
        y = np.asarray(tts(encode_ids(s['text'], 'vi'), np.load(f"{root}/voices/{VOICE[s['voice']]}.npy")), dtype=np.float32).reshape(-1)
        T[s['id']] = [round(time.time() - t0, 3), round(len(y) / 24000, 3)]  # seconds to generate, seconds of audio
        sf.write(f"{d}/{s['id']}.wav", y, 24000); print(k, s['id'], round(len(y) / 24000, 2), flush=True)
    json.dump(T, open(f'{d}/time.json', 'w'), indent=0)
