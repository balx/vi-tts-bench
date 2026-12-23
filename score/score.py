"""Score runs with Whisper large-v3 and rebuild RESULTS.md:
    uv run --project score score/score.py runs/g-omnivoice [runs/...]
Each runs/<model>/take<k>/<id>.wav is transcribed once (cached in take<k>/asr.json), compared with data/sentences.jsonl,
and summarised in results/<model>.json. RESULTS.md is rebuilt from every results/*.json."""
import glob, json, os, random, re, sys, unicodedata
import numpy as np, soundfile as sf, soxr
from num2words import num2words

S = [json.loads(l) for l in open('data/sentences.jsonl', encoding='utf-8')]


TONES = {chr(c) for c in (0x300, 0x301, 0x303, 0x309, 0x323)}  # huyền, sắc, ngã, hỏi, nặng


def canon(w):  # one spelling per syllable: the tone mark moves to the end, so old-style "huỷ" equals new-style "hủy"
    d = unicodedata.normalize('NFD', w)
    return unicodedata.normalize('NFC', ''.join(c for c in d if c not in TONES)) + ''.join(c for c in d if c in TONES)


def words(s):  # the texts spell numbers out; Whisper writes digits, so digits become words first
    s = unicodedata.normalize('NFC', s).lower().replace('%', ' phần trăm ')
    s = re.sub(r'\d+', lambda m: ' ' + num2words(int(m.group()), lang='vi') + ' ', s.replace('-', ' '))
    return [canon(w) for w in re.sub(r'[^\w\s]', ' ', s).split()]


def toneless(ws):  # drop tone and vowel marks: what is left are word errors that are not tone or diacritic errors
    return [''.join(c for c in unicodedata.normalize('NFD', w.replace('đ', 'd')) if not unicodedata.combining(c)) for w in ws]


def edits(a, b):  # word-level Levenshtein distance
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


assert edits('a b c'.split(), 'a c d'.split()) == 2 and toneless(['đường']) == ['duong']
assert words('Huỷ 19 người, 100%') == words('hủy mười chín người một trăm phần trăm')
_whisper = None


def transcribe(take):
    global _whisper
    cache = f'{take}/asr.json'
    asr = json.load(open(cache, encoding='utf-8')) if os.path.exists(cache) else {}
    todo = [s for s in S if s['id'] not in asr and os.path.exists(f"{take}/{s['id']}.wav")]
    if todo and _whisper is None:
        from faster_whisper import WhisperModel
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
        _whisper = WhisperModel('large-v3', device='cuda' if gpu else 'cpu', compute_type='float16' if gpu else 'int8')
    for s in todo:
        y, sr = sf.read(f"{take}/{s['id']}.wav", dtype='float32')
        if y.ndim > 1: y = y.mean(1)
        y = np.pad(soxr.resample(y, sr, 16000), 9600)  # 0.6 s of silence each side, so the first word is not clipped
        segs, _ = _whisper.transcribe(y, language='vi', beam_size=5, condition_on_previous_text=False)
        asr[s['id']] = ' '.join(x.text.strip() for x in segs)
        json.dump(asr, open(cache, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
        print(take, s['id'], asr[s['id']], flush=True)
    return asr


def score(run):
    takes = sorted(glob.glob(f'{run}/take*'))
    per = {s['id']: [] for s in S}
    for t in takes:
        asr = transcribe(t)
        for s in S:
            if s['id'] not in asr: continue
            a, b = words(s['text']), words(asr[s['id']])
            per[s['id']].append(dict(take=os.path.basename(t), asr=asr[s['id']], err=edits(a, b),
                                      err_toneless=edits(toneless(a), toneless(b)), first_ok=bool(b) and a[0] == b[0]))
    n = sum(len(words(s['text'])) for s in S)
    missing = [i for i, r in per.items() if len(r) != len(takes)]
    if missing: sys.exit(f'{run}: missing takes for {missing}')
    mean = lambda k: sum(r[k] for rs in per.values() for r in rs) / len(takes)
    # 95% interval of the WER over the choice of sentences: resample the 60 sentences with replacement
    rng, ids, nw = random.Random(0), list(per), {s['id']: len(words(s['text'])) for s in S}
    boot = sorted(sum(e for i in pick for e in (r['err'] for r in per[i])) / len(takes) / sum(nw[i] for i in pick)
                  for pick in ([rng.choice(ids) for _ in ids] for _ in range(2000)))
    def cache_mean(name):  # mean over every clip, only when every take has a value for every sentence
        vals = [json.load(open(f'{t}/{name}.json')) if os.path.exists(f'{t}/{name}.json') else {} for t in takes]
        return round(sum(sum(v.values()) for v in vals) / sum(len(v) for v in vals), 3) if all(len(v) == len(S) for v in vals) else None

    rtf = None  # CPU seconds per second of audio, from runs/speed/<model> (s01 and s02 warm up each voice and are left out)
    tp = f'runs/speed/{os.path.basename(run)}/take1/time.json'
    if os.path.exists(tp):
        t = {i: v for i, v in json.load(open(tp)).items() if i not in ('s01', 's02')}
        rtf = round(sum(v[0] for v in t.values()) / sum(v[1] for v in t.values()), 3)
    return dict(utmos=cache_mean('utmos'), similarity=cache_mean('sim'), cpu_rtf=rtf,
                wer_95=[round(boot[50], 4), round(boot[1949], 4)], model=os.path.basename(run), takes=len(takes), sentences=len(S), words=n,
                wer=round(mean('err') / n, 4), wer_toneless=round(mean('err_toneless') / n, 4),
                first_word_miss=round(1 - mean('first_ok') / len(S), 4),
                wer_best_of_takes=round(sum(min(r['err'] for r in rs) for rs in per.values()) / n, 4),
                sentences_detail=per)


for run in sys.argv[1:]:
    r = score(run.rstrip('/'))
    os.makedirs('results', exist_ok=True)
    json.dump(r, open(f"results/{r['model']}.json", 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(r['model'], {k: v for k, v in r.items() if k != 'sentences_detail'})

meta = json.load(open('models.json', encoding='utf-8'))
rows = sorted((r for r in (json.load(open(p, encoding='utf-8')) for p in glob.glob('results/*.json')) if r['model'] in meta), key=lambda r: r['wer'])
pct = lambda x: f'{100 * x:.1f}%'
num = lambda x, d=2: '-' if x is None else f'{x:.{d}f}'
out = ['# Results', '', '<!-- generated by score/score.py; do not edit -->', '',
       f"{rows[0]['sentences'] if rows else 0} sentences from the FLEURS Vietnamese test split, scored by Whisper large-v3. Lower is better.", '',
       '| Model | Voice | WER | 95% interval | WER, tones ignored | First word missed | WER, best of takes | Naturalness | Voice similarity | CPU RTF | Takes | License |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    m = meta.get(r['model'], {})
    name = f"[{m.get('name', r['model'])}]({m['url']})" if m.get('url') else m.get('name', r['model'])
    out.append(f"| {name} | {m.get('voice', '')} | {pct(r['wer'])} | {pct(r['wer_95'][0])}-{pct(r['wer_95'][1])} | {pct(r['wer_toneless'])} | {pct(r['first_word_miss'])} | "
               f"{pct(r['wer_best_of_takes'])} | {num(r.get('utmos'))} | {num(r.get('similarity'), 3)} | {num(r.get('cpu_rtf'), 2)} | "
               f"{r['takes']} | {m.get('license', '')} |")
open('RESULTS.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
