"""Build the test set from FLEURS Vietnamese (CC-BY 4.0, google/fleurs): python3 data/make.py
Writes data/sentences.jsonl, data/refs/{female,male}.{wav,txt} (the voices every model clones),
and runs/human/take1/<id>.wav (FLEURS' own recordings of the test sentences: the human baseline).
Streams the FLEURS archives and keeps only the files it needs. Standard library only."""
import csv, io, json, os, random, re, tarfile, urllib.request

HF = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data/vi_vn/'
N = 60
REFS = {'female': '11745257020725448014.wav', 'male': '7730682980880324486.wav'}  # train split, 6-10 s, read cleanly (Whisper large-v3 transcribes them without error)


def tsv(split):
    cols = ['sid', 'file', 'raw', 'norm', 'phones', 'samples', 'gender']
    data = urllib.request.urlopen(HF + split + '.tsv').read().decode()
    return [dict(zip(cols, r)) for r in csv.reader(io.StringIO(data), delimiter='\t', quoting=csv.QUOTE_NONE)]


def extract(split, want):  # {member basename: destination path}
    with urllib.request.urlopen(HF + f'audio/{split}.tar.gz') as f, tarfile.open(fileobj=f, mode='r|gz') as t:
        for m in t:
            dst = want.pop(os.path.basename(m.name), None)
            if dst:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                open(dst, 'wb').write(t.extractfile(m).read())
            if not want: return
    assert not want, f'not in {split}: {list(want)}'


test, first = tsv('test'), {}
for r in test: first.setdefault(r['sid'], r)  # one human recording per sentence
pool = sorted((r for r in first.values() if not re.search(r'\d', r['raw']) and len(r['norm'].split()) <= 30), key=lambda r: int(r['sid']))
pick = sorted(random.Random(0).sample(pool, N), key=lambda r: int(r['sid']))
with open('data/sentences.jsonl', 'w', encoding='utf-8') as f:
    for i, r in enumerate(pick, 1):
        f.write(json.dumps(dict(id=f's{i:02d}', text=r['raw'], voice='female' if i % 2 else 'male', fleurs_id=int(r['sid'])), ensure_ascii=False) + '\n')
extract('test', {r['file']: f'runs/human/take1/s{i:02d}.wav' for i, r in enumerate(pick, 1)})

train = {r['file']: r for r in tsv('train')}
for v, fn in REFS.items(): open(f'data/refs/{v}.txt', 'w', encoding='utf-8').write(train[fn]['raw'] + '\n')
extract('train', {fn: f'data/refs/{v}.wav' for v, fn in REFS.items()})
print('sentences', len(pick), 'words', sum(len(r['norm'].split()) for r in pick))
