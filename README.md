# vi-tts-bench

An open benchmark for Vietnamese text-to-speech. Each model reads the same 60 sentences in a female and a male voice, and Whisper large-v3 checks every word, diacritics included.

**Results: [RESULTS.md](RESULTS.md)**

## Why

Vietnamese has six tones written as diacritics. A model that says *ma* where the text says *mã* has said a different word. Most TTS model cards report their own scores on their own data. This benchmark uses one public test set, one scorer and one set of reference voices for every model, and puts real human recordings of the same sentences on the board as the floor.

## How it works

- **Sentences:** 60 sentences from the [FLEURS](https://huggingface.co/datasets/google/fleurs) Vietnamese test split (CC-BY 4.0), 1,396 words, picked at random (seed 0) among sentences without digits and up to 30 words. See [data/sentences.jsonl](data/sentences.jsonl).
- **Voices:** models that can clone a voice clone the same two references from the FLEURS train split, one female and one male ([data/refs](data/refs)). Models that only ship preset voices use one female and one male preset, named in their `gen.py`; the board marks them "preset". Sentences alternate between female and male.
- **Takes:** each model reads every sentence 3 times (seeds 1-3), because sampling-based TTS varies from take to take. Deterministic models (Bambu Breeze) read it once.
- **Human recordings:** FLEURS' own recordings of the 60 sentences, scored the same way. Every model scores better than them: synthetic speech is clean and reads the text exactly, while the FLEURS readers misread words and recorded in ordinary rooms. The row is a reminder that this benchmark measures how clearly each word comes across to Whisper, not how human the voice sounds.

## Metrics

| Column | Meaning |
|---|---|
| Voice | cloned: the model cloned the FLEURS reference voices. preset: the model's own voices, which it was tuned on, so the comparison favours it slightly. |
| WER | Word error rate against the text, after lowercasing and removing punctuation. Diacritics count: a wrong tone is a wrong word. Mean over takes. |
| WER, tones ignored | The same with all diacritics removed (and đ read as d). The gap between the two columns is tone and vowel-mark errors. |
| First word missed | Share of sentences whose first word was dropped or wrong, a common failure of voice-cloning models. |
| 95% interval | Range of the WER when the 60 sentences are resampled (bootstrap, 2,000 rounds). Models whose intervals overlap are not clearly different. |
| WER, best of takes | Picking each sentence's best take: what you get if you generate several takes and keep the best one. |
| Naturalness | Mean [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) score (predicted listener rating, 1-5) over every clip. UTMOSv2 was trained on English listening tests, so read it as a rough signal for Vietnamese. |
| Voice similarity | Mean cosine between WavLM-SV speaker embeddings ([microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv)) of each clip and the reference it cloned. Only for cloned voices. The scale is compressed: 0.97 against 0.90 is a large gap. |
| CPU RTF | Seconds of CPU time per second of audio, on sentences s03-s12 (s01 and s02 warm up each voice), with `--cpu` on an Apple M5 Pro (18 cores). Below 1 is faster than real time. Qwen3-TTS runs through MLX, which is built for the Apple GPU, so its CPU figure is far from its GPU speed. |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python (or `nix develop`). Each model has its own uv project under [models/](models), so their dependencies never clash.

```sh
python3 data/make.py                      # test set, reference voices, human recordings (streams FLEURS)
uv run --project models/omnivoice models/omnivoice/gen.py runs/g-omnivoice --repo g-group-ai-lab/g-omnivoice
uv run --project quality quality/quality.py runs/g-omnivoice          # naturalness and voice similarity (optional)
sh score/speed.sh                                                      # CPU speed of every model in models.json (optional)
uv run --project score score/score.py runs/human runs/g-omnivoice      # writes results/*.json and RESULTS.md
```

The command for every model on the board is in [models.json](models.json).

## Add a model

1. Write `models/<family>/gen.py` (copy one that exists): read `data/sentences.jsonl`, clone `data/refs/<voice>.wav` (its transcript is `data/refs/<voice>.txt`), write `<out>/take<k>/<id>.wav` for 3 takes.
2. Add an entry to [models.json](models.json) with the command, link and license.
3. Run `score/score.py` on its run folder and open a pull request with `results/<model>.json` and the new RESULTS.md.

## Notes on the current board

- G-OmniVoice is gated on Hugging Face (Apache-2.0, accepted automatically). The board's run used the public mirror [danhcao/v-omnivoice](https://huggingface.co/danhcao/v-omnivoice), whose file listing matches the original.
- Scoring runs Whisper large-v3 on the CPU when there is no CUDA GPU: about 10 s per clip on an Apple M-series chip, so about 30 minutes for one model's 180 clips. Transcripts are cached in `runs/<model>/take<k>/asr.json`.

## Limits

- Whisper is the judge, so the scores measure intelligibility to Whisper, not naturalness or voice similarity. A model that mumbles a word Whisper can still guess gets credit for it.
- The FLEURS sentences are formal, news-like Vietnamese, read by Northern speakers. Conversational speech and Southern accents are not covered.
- Sentences with digits are left out, so number and date reading is not tested.

## License

Code: MIT. Test sentences, reference voices and human recordings: FLEURS, CC-BY 4.0 (Conneau et al., 2022, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)).
