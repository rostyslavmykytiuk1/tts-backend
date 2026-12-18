# lighttts

A lightweight, language-agnostic text-to-speech backend that trains and runs on your own machines. You train it on your own recordings.

- **Acoustic model:** Matcha-TTS design, about 40 M parameters by default, sized for about 100 hours of one speaker. A Transformer text encoder, monotonic alignment search, a duration predictor and a flow-matching decoder produce 100-band mel spectrograms.
- **Vocoder:** Vocos, 13.5 M parameters, turns mel spectrograms into 24 kHz audio.
- **Input:** characters. The symbol list is built from the training transcripts, so any language trains with the same code. The whole pipeline was also checked on Chinese text (over a thousand distinct characters, no spaces between words).
- **Inference:** CPU, through ONNX Runtime.

**New here? Read [GUIDE.md](GUIDE.md):** a step-by-step guide from installing the package archive to a finished voice, with what recordings to prepare, how much, where to put them, every command, and troubleshooting.

## Runs locally

- Training, inference and evaluation make no network calls. Model files are read from the local `models/` folder.
- Python, every package and the model files ship as one package archive, installed by a single script with nothing to download (see "Installing from the package archive").
- Without the package archive, setup needs internet once (below).

## Status

| Phase | What | State |
| --- | --- | --- |
| 0 | Environment, configs, logging, tests | Done |
| 1 | Data preparation and character tokenizer | Done |
| 2 | Model code and CPU overfit test | Done |
| 3 | English test training run on a GPU | Done |
| 4 | ONNX export, package archive, training guide | Done |
| 5 | Default size for about 100 hours, 16 GB GPU check, Chinese pipeline check | Done |

## English test results

The design was proven on LJSpeech (24 h, one English speaker) on one RTX 3090, with the smaller 18 M size that suits that amount of data (`configs/ljspeech.yaml`). The acoustic model trained from zero for 50k steps (about 4 hours, with the vocoder fine-tune running beside it for 30k steps). The whole GPU test cost about $2.

| Audio, 100 held-out test sentences | Word error rate | Character error rate |
| --- | --- | --- |
| Real recordings | 4.2% | 3.4% |
| Real recordings through the fine-tuned vocoder | 4.2% | 3.3% |
| **Synthesized from text** | **4.5%** | **3.4%** |

The listener is Whisper large-v3-turbo; most of its remaining "errors" are numbers it writes as digits.

- Synthesized speech is as intelligible as the real recordings: 1.06 times their word error rate, against a target of at most 1.5. Its total duration is 0.99 times theirs.
- On 40 hard English sentences there were no failures.
- On 50 robustness sentences, 3 failed, all unusual short input ("Yes.", "Why?" and "Ha ha ha, that was funny."), which LJSpeech hardly contains.
- At 25k steps, intelligibility was already within target (1.24 times real).

The exported voice (`exported/ljspeech`, about 128 MB) runs on a Ryzen 5 3600 CPU at a real-time factor of 0.058 with 4 threads, about 17 times faster than real time. It ships in the package archive as a demo.

## Setup (needs internet once)

```bash
uv sync --extra cpu --extra eval     # CPU-only PyTorch, plus faster-whisper for checks and evaluation
uv sync --extra cu126 --extra eval   # or: NVIDIA GPU, CUDA 12.6 PyTorch
uv run pytest
scripts/download_models.sh     # Vocos weights and the Whisper model, into models/
```

## Installing from the package archive

The package archive holds the uv tool, a standalone Python 3.12, every package wheel (CUDA 12.6 PyTorch included), the model files and a copy of the project. A ready-made package archive is published as a private release of this repository, in parts under 2 GB (about 5.9 GB in all); `GITHUB_TOKEN=<token> scripts/download_packages.sh <folder>` downloads the parts and checks them.

Copy the parts, the `.sha256` file and `HOW-TO-INSTALL.txt` to the target machine and run:

```bash
cat lighttts-packages.tar.part-* > lighttts-packages.tar
sha256sum -c lighttts-packages.tar.sha256
tar -xf lighttts-packages.tar
lighttts-packages/install.sh ~/lighttts
cd ~/lighttts && scripts/selftest.sh
source .venv/bin/activate      # then run python -m lighttts.<module> instead of uv run python -m ...
```

The self-test cuts the network where the system allows it, otherwise blocks web access, to prove nothing needs downloading; it runs the tests, then prepares, trains, exports and synthesizes a tiny dataset.

### Building and publishing the package archive

On any Linux x86_64 machine with internet, from the project root of a clean, committed checkout:

```bash
scripts/build_packages.sh dist/lighttts-packages
```

It includes only the English demo voice from `exported/ljspeech`, never other voices in `exported/`. That folder is not in git: export the demo first (see "CPU inference with ONNX"), or set `NO_DEMO=1` to build without it. `ALLOW_DIRTY=1` allows uncommitted changes, for test builds only. Install it with `dist/lighttts-packages/install.sh ~/lighttts`, or publish it as a release with `GITHUB_TOKEN=<token> TAG=<release tag> scripts/publish_packages.sh dist/lighttts-packages`.

## Your training data

The model learns one voice, and how it reads text, from recordings paired with their transcripts. The data decides the quality more than any setting.

### Clips, not long recordings

Use many short clips, one sentence or phrase each, mostly 3–10 seconds long. The pipeline accepts 1–15 s and drops anything outside that range.

- Training memory grows with clip length, and each batch is padded to its longest clip.
- The model learns which sound belongs to which character more reliably on sentence-length clips.
- A transcript mistake spoils only one short clip.
- At inference, long text is split into sentences, so the model never needs to speak minutes at once.

Cut at natural pauses between sentences, never mid-word, and leave about 100–300 ms of silence at each end. The pipeline does not split long recordings: cut them into clips before preparing.

### How much

Rough figures for one speaker trained from zero:

| Hours | What to expect |
| --- | --- |
| Under 3 | Not enough |
| About 5 | Understandable, with mistakes and artifacts |
| About 10 | Good |
| About 20 | Very good with the smaller 18 M size (LJSpeech is 24 h) |
| 50 to 100 | The best this design reaches; the default 40 M size is set for this |
| Over 100 | Small gains; cleaner data helps more than more data |

At about 6 seconds per clip, 100 hours is roughly 60,000 clips. Fifty clean, consistent hours beat a hundred noisy ones.

### Recording

- One speaker, with the same microphone, room and distance throughout.
- A quiet room with little echo; no music, traffic or other voices.
- WAV at 44.1 or 48 kHz, 16- or 24-bit. Not MP3 or other compressed formats: the model learns their artifacts.
- No heavy noise reduction or dynamic-range compression, and no clipping: keep peaks below about −3 dBFS.
- One consistent speaking style, pace and volume. The model copies the style it hears and nothing else.

### Transcripts

The model reads characters, so it learns exactly what the text shows.

- Write everything as spoken: numbers, dates, times, abbreviations, units and symbols become words.
- Use punctuation the way it is read: commas for pauses, question marks for questions.
- The text must match the audio word for word. A clip with extra or missing words teaches the model to add or skip words.
- Cover many different words, plus statements, questions, exclamations, and short and long sentences. Avoid repeating the same sentence many times.
- Text given to the trained model must follow the same rules, since there is no separate text-normalization step.

## Preparing a dataset

Put the clips in a folder with `wavs/` and `metadata.csv`, one line per clip: `id|text`. The last column is used as the text, so extra columns in between are ignored.

```bash
uv run python -m lighttts.data.prepare --raw path/to/dataset --out data/mydata \
    --config configs/base.yaml configs/mydata.yaml
```

The config's `text` settings (lowercase, Unicode form) and clip-length limits (`data.min_duration`, `data.max_duration`) apply here.

This writes to `data/mydata`:

- `wavs/`: 24 kHz mono, silence trimmed to 100 ms at each end, loudness at −23 LUFS
- `train.jsonl`, `val.jsonl`, `test.jsonl`: 100 clips each for validation and test, the rest for training
- `symbols.json`: the character list, built from the training text
- `text.json`: the text settings used. Training refuses a config that disagrees, so prepare again after changing them.
- `mel_stats.json`: mel mean and standard deviation for normalization
- `report.md`: hours kept, clips dropped and why, flags worth a listen, symbol counts

Read `report.md` before training. Clips found bad on review can be left out with `--exclude ids.txt` (one clip ID per line, `#` starts a comment). Each run rewrites `data/mydata/wavs/` and the files above; other files there are kept, and the raw folder is not touched. To spot-check transcripts against the audio with a local Whisper model (`xx`: Whisper's code for your language):

```bash
uv run python -m lighttts.data.check_transcripts --manifest data/mydata/train.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 200
```

## Configuration

A run's config is built in layers: dataclass defaults, then `configs/base.yaml`, then an experiment file, then command-line overrides given with `--set`, such as `--set train.batch_size=16`. The merged config is saved next to the run's checkpoints. An experiment file names the data; see `configs/ljspeech.yaml`.

## Model size and GPU memory

The acoustic model's size is a config setting; no code changes are needed to change it.

| Size | `model.decoder.channels` | `model.encoder.n_channels` | `model.encoder.filter_channels` | `model.encoder.n_layers` | Suits |
| --- | --- | --- | --- | --- | --- |
| About 18 M (`configs/ljspeech.yaml`) | `[256, 256]` | 192 | 768 | 6 | Up to about 30 hours |
| About 40 M (default) | `[384, 384]` | 256 | 1024 | 8 | Over about 30 hours; set for about 100 |
| About 86 M | `[512, 512]` | 384 (with `n_heads: 4`) | 1536 | 10 | Several hundred hours |

`model.encoder.n_channels` must be a multiple of `model.encoder.n_heads`. A larger model trains more slowly and needs more steps, so compare it with a smaller one on the same data before switching. The vocoder (13.5 M) stays the same for every size. Several speakers in one model would need speaker embeddings, which are not included; that is a code change.

Measured on an RTX 3090 with the default size and batch (`train.batch_size: 32`):

- The acoustic model needs about 14 GB of GPU memory (it trained at full speed with memory limited to 13.5 GB) and runs about 3.9 steps per second: 500k steps take about 36 hours.
- The vocoder needs about 6 GB and runs about 4.5 steps per second: its 100k default steps take about 6 hours.
- Train them one after the other. Together they need about 20 GB and are not faster in total.
- The exported default voice is about 215 MB and runs about 10 times faster than real time on a Ryzen 5 3600 with 4 threads (the 18 M size: 128 MB, about 17 times).

So a 16 GB GPU from the RTX 30 series on trains with the defaults. On a 12 GB GPU, or a 16 GB GPU without bf16 (e.g. T4, V100), set `train.batch_size: 16` and double `train.max_steps` and `train.eval_every`; each step is then about twice as fast, so the total time stays about the same.

## Training the acoustic model

```bash
uv run python -m lighttts.train_acoustic --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata
```

It writes to `runs/<run_name>/`:

- `latest.pt`: the full training state. Running the same command again resumes from it.
- `ema_<step>.pt`: averaged weights every `train.eval_every` steps, used for synthesis.
- `samples/step_<step>/`: a few validation sentences synthesized at that step.
- `tb/`, `train.log`, `config.yaml`: logs (`uv run tensorboard --logdir runs`) and the merged config.

The acoustic model always trains from zero; only the vocoder starts from ready-made weights. On an NVIDIA GPU from the RTX 30 series on it trains in bf16; older GPUs (e.g. T4, V100) fall back to fp32 with a warning, and a CPU runs fp32, which is only practical for tests. Three losses are logged: duration, prior and flow. Listen to the samples: the flow loss is a weak guide to quality.

## Training the vocoder

The vocoder needs audio only, no transcripts.

```bash
uv run python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder
```

By default (`vocoder.init: pretrained`) it starts from the official Vocos 24 kHz weights ([charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz), MIT license), kept in `models/`, and fine-tunes them on your speaker for `vocoder.max_steps` (100k by default). Those weights were trained for 1 million steps on LibriTTS. They model sound, not language, so they suit any language.

To train from zero instead, add `vocoder.init=scratch vocoder.learning_rate=5e-4 vocoder.max_steps=1000000`. Expect several GPU-days.

It writes `vocoder_<step>.pt` and copy-synthesis samples. The logged validation number is the mel error after vocoding real clips: lower is better, and the official weights score about 0.14 on LJSpeech.

## Synthesis

```bash
uv run python -m lighttts.synthesize --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt \
    --text "Text written exactly as it should be spoken." --out out.wav
```

- `--steps`: decoder steps, 4 by default; more is slower and slightly better.
- `--temperature`: starting noise, 0.667 by default; lower is flatter and steadier.
- `--length-scale`: above 1 speaks slower.

Characters missing from the symbol list are skipped with a warning. Without `--vocoder`, the official Vocos weights are used.

## Fine-tuning the vocoder on predicted mels

Optional: after the acoustic model is trained, the vocoder can be fine-tuned on the mels the model predicts, to learn to clean up the model's small errors. In the English test this made results slightly worse (word error rate 4.8% instead of 4.5%), so evaluate both vocoders and keep the better one:

```bash
uv run python -m lighttts.export_gta --checkpoint runs/mydata/ema_0500000.pt \
    --manifest data/mydata/train.jsonl data/mydata/val.jsonl --out data/mydata/gta
uv run python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder_gta vocoder.gta_dir=data/mydata/gta \
          vocoder.pretrained_dir=runs/mydata_vocoder/vocoder_0100000.pt \
          vocoder.max_steps=10000 vocoder.learning_rate=1e-4 train.eval_every=5000
```

The predicted mels use durations found on the real audio, so they line up frame by frame with the recordings. `vocoder.pretrained_dir` accepts the official weights folder or a `vocoder_<step>.pt` file, so this fine-tune starts from the vocoder already tuned to your speaker.

## Evaluation

```bash
uv run python -m lighttts.evaluate --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --manifest data/mydata/test.jsonl \
    --sentences my_hard_sentences.txt --whisper models/faster-whisper-large-v3-turbo \
    --language xx --out runs/eval_mydata
```

With Whisper as the listener it compares real recordings, real recordings passed through the vocoder, and speech synthesized from text. It also measures how closely predicted mels follow the real ones when durations come from the real audio, and counts failures (skipped, repeated or garbled words) on sentence files. A good model's word error rate is at most 1.5 times that of the real recordings, with under 1% failures on ordinary sentences; very short or unusual inputs fail more often. `report.md`, `results.json` and every synthesized and vocoded clip land in `--out`; listen to them as well. `eval/` holds the English sentence lists used for the English test.

## CPU inference with ONNX

```bash
uv run python -m lighttts.export_onnx --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --out exported/mydata
uv run python -m lighttts.onnx_tts --model exported/mydata \
    --text "Text written exactly as it should be spoken." --out out.wav
```

The export checks each graph against PyTorch. Inference then needs only NumPy and ONNX Runtime:

```python
from lighttts.onnx_tts import Synthesizer
tts = Synthesizer("exported/mydata", threads=4)
audio = tts.synthesize("First sentence. Second sentence.")  # float32 at tts.sample_rate
for chunk in tts.stream(long_text):                           # one array per sentence
    ...
```

Long text is split into sentences, so the first can play while the rest is made.

## Layout

```
GUIDE.md            step-by-step guide for training and using a voice
configs/            base.yaml (defaults) and one YAML per experiment
src/lighttts/
  config.py         typed config: defaults, YAML layers, overrides, validation
  audio.py          loading, resampling, trimming, loudness, mel spectrogram
  text.py           character tokenizer and symbol list
  data/prepare.py   dataset preparation and report
  data/check_transcripts.py   Whisper spot-check of transcripts
  data/dataset.py   training data, batching by length
  models/           text encoder, alignment search, flow-matching decoder, Vocos, discriminators
  train_acoustic.py, train_vocoder.py, synthesize.py   training and synthesis commands
  export_gta.py     predicted mels aligned with real audio, for vocoder fine-tuning
  evaluate.py       intelligibility, alignment accuracy, robustness, speed
  export_onnx.py, onnx_tts.py   ONNX export and CPU inference without PyTorch
  checkpoint.py     self-contained checkpoints: weights, mel statistics, config, symbols
  utils.py          seeding, logging, TensorBoard metrics
tests/              unit tests
eval/               English test sentences
scripts/            GPU machine setup, package build, publish, download, install and self-test
data/               datasets (not in git)
models/             model files: Vocos weights, Whisper (not in git)
runs/               checkpoints and logs (not in git)
exported/           ONNX voices, such as the English demo (not in git)
```
