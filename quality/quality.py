"""Naturalness and voice similarity for runs: uv run --project quality quality/quality.py runs/g-omnivoice [runs/...]
- naturalness: UTMOSv2 (predicted listener score, 1-5) for every clip, cached in take<k>/utmos.json
- voice similarity: cosine of WavLM-SV speaker embeddings between each clip and the reference it cloned
  (data/refs/<voice>.wav), cached in take<k>/sim.json; only for models whose voice is "cloned" in models.json
score/score.py reads both caches into results/ and RESULTS.md."""
import glob, json, os, sys
import numpy as np, soundfile as sf, soxr, torch

dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
S = {s['id']: s for s in map(json.loads, open('data/sentences.jsonl', encoding='utf-8'))}
meta = json.load(open('models.json', encoding='utf-8'))
_utmos = _sv = None


def load16(p):
    y, sr = sf.read(p, dtype='float32')
    return soxr.resample(y.mean(1) if y.ndim > 1 else y, sr, 16000)


def embed(y):
    global _sv
    if _sv is None:
        from transformers import AutoFeatureExtractor, WavLMForXVector
        _sv = (AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv'),
               WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval())
    fe, m = _sv
    with torch.no_grad():
        e = m(**fe(y, sampling_rate=16000, return_tensors='pt')).embeddings[0]
    return torch.nn.functional.normalize(e, dim=-1)


def cached(path, ids, fn):
    out = json.load(open(path)) if os.path.exists(path) else {}
    for i in ids:
        if i not in out:
            out[i] = round(float(fn(i)), 4)
            json.dump(out, open(path, 'w'), indent=0)
    return out


for run in (r.rstrip('/') for r in sys.argv[1:]):
    cloned = meta.get(os.path.basename(run), {}).get('voice') == 'cloned'
    refs = {v: embed(load16(f'data/refs/{v}.wav')) for v in ('female', 'male')} if cloned else {}
    for take in sorted(glob.glob(f'{run}/take*')):
        ids = [i for i in S if os.path.exists(f'{take}/{i}.wav')]
        if _utmos is None:
            import utmosv2
            _utmos = utmosv2.create_model(pretrained=True, device=dev)
        u = cached(f'{take}/utmos.json', ids, lambda i: _utmos.predict(input_path=f'{take}/{i}.wav', device=dev, verbose=False))
        line = f'{take} utmos {np.mean(list(u.values())):.3f}'
        if cloned:
            s = cached(f'{take}/sim.json', ids, lambda i: (embed(load16(f'{take}/{i}.wav')) @ refs[S[i]['voice']]).item())
            line += f' sim {np.mean(list(s.values())):.3f}'
        print(line, flush=True)
