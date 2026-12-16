# lighttts guide: train and use your own voice, offline

This guide is for junior developers who will train and use the voice on an offline machine. You need basic Linux terminal skills: changing folders, running commands, editing a text file. No machine-learning background is needed; the terms used are explained in the [Glossary](#15-glossary).

It takes you from an empty machine to a trained voice that speaks any text you give it. Everything runs without internet. Follow the steps in order; each one says what to run, how long it takes, and what to check before moving on. If something goes wrong, check [Troubleshooting](#13-troubleshooting) first.

## Contents

1. [What you are building](#1-what-you-are-building)
2. [What you need](#2-what-you-need)
3. [Install from the offline bundle](#3-install-from-the-offline-bundle)
4. [Folder layout: where everything goes](#4-folder-layout-where-everything-goes)
5. [Your recordings: what kind and how much](#5-your-recordings-what-kind-and-how-much)
6. [Step 1: prepare the dataset](#6-step-1-prepare-the-dataset)
7. [Step 2: write the experiment config](#7-step-2-write-the-experiment-config)
8. [Step 3: train the vocoder and the acoustic model](#8-step-3-train-the-vocoder-and-the-acoustic-model)
9. [Step 4: fine-tune the vocoder on the model's predictions](#9-step-4-fine-tune-the-vocoder-on-the-models-predictions)
10. [Step 5: evaluate](#10-step-5-evaluate)
11. [Step 6: export and use the voice](#11-step-6-export-and-use-the-voice)
12. [Settings you may change](#12-settings-you-may-change)
13. [Troubleshooting](#13-troubleshooting)
14. [Command cheat sheet](#14-command-cheat-sheet)
15. [Glossary](#15-glossary)

## 1. What you are building

A text-to-speech system has two networks:

- The **acoustic model** (about 18 M parameters) reads text, one character at a time, and draws a *mel spectrogram*: a picture of the sound over time. It learns how long each character lasts and what it sounds like.
- The **vocoder** (Vocos, 13.5 M parameters) turns that picture into audio you can hear, at 24 kHz.

You train both on your recordings. The acoustic model always starts from zero. The vocoder starts from ready-made weights that model sound in general (not any language) and adapts to your speaker. The finished voice runs on an ordinary CPU, about 18 times faster than real time.

The model reads characters, not words or dictionary pronunciations. So it works for any language and needs no language rules, but it learns pronunciation only from your recordings. Good transcripts matter a lot.

## 2. What you need

| For | Hardware |
| --- | --- |
| Training | Linux x86_64, one NVIDIA GPU with 12 GB or more (24 GB recommended, e.g. RTX 3090 or 4090), NVIDIA driver 560 or newer, 32 GB RAM, 100 GB free disk |
| Using a trained voice | Any Linux x86_64 computer; no GPU needed |

Training on a CPU only is far too slow to be useful.

Expected training time for about 20 hours of recordings on one RTX 3090: roughly 1 to 1.5 days in total.

## 3. Install from the offline bundle

The bundle is one file, `lighttts-offline.tar` (about 5.4 GB). It contains Python, every package, the model files and this project.

**Getting it** (on any computer with internet, then carry it to the offline machine, for example on a USB drive):

- **Browser:** log in to GitHub, open the `tts-backend` repository, then **Releases**, then **Offline bundle (Linux x86_64)**. Download all files under **Assets** into one folder, then join and check the parts:
  ```bash
  cat lighttts-offline.tar.part-* > lighttts-offline.tar
  sha256sum -c lighttts-offline.tar.sha256     # must print: lighttts-offline.tar: OK
  ```
- **Command line:** with a copy of this repository and a GitHub token that can read it, one command downloads, joins and checks everything:
  ```bash
  GITHUB_TOKEN=<your token> scripts/download_bundle.sh ~/Downloads
  ```

**Installing it** on the offline machine:

```bash
tar -xf lighttts-offline.tar                 # creates the folder lighttts-offline
```

Then:

```bash
cd lighttts-offline
./install.sh ~/lighttts           # installs into ~/lighttts; takes a few minutes
cd ~/lighttts
scripts/offline_selftest.sh       # about 3 minutes; must end with "offline self-test passed"
source .venv/bin/activate         # do this in every new terminal before running commands
```

The self-test blocks all network access, runs the test suite, then prepares, trains, exports and synthesizes a tiny made-up dataset. If it passes, the installation is complete. You may delete the `lighttts-offline` folder afterwards.

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It must print `True` and the GPU name. If it prints `False`, see [Troubleshooting](#13-troubleshooting).

Try the ready-made English demo voice to hear what the system does:

```bash
python -m lighttts.onnx_tts --model exported/ljspeech \
    --text "Hello. This voice was trained on twenty four hours of English." --out demo.wav
```

All commands in this guide are run from `~/lighttts` with the environment activated.

## 4. Folder layout: where everything goes

```
~/lighttts/
  data/raw/mydata/        YOUR recordings go here (Step 1 input)
    wavs/                   one .wav file per clip
    metadata.csv            one line per clip: id|text
  data/mydata/            prepared dataset, written by Step 1 (do not edit by hand)
  configs/                settings: base.yaml (defaults) and one file per experiment
  runs/                   training output: checkpoints, logs, audio samples
  exported/               finished voices for CPU use (Step 6)
  models/                 ready-made files: Vocos weights, Whisper (do not change)
  eval/                   example English test sentences
```

Replace `mydata` with a short name for your dataset, without spaces. Use the same name everywhere.

## 5. Your recordings: what kind and how much

The recordings decide the quality more than any setting. Read this section before recording or collecting data.

### Clips, not long recordings

- One sentence or phrase per clip, **mostly 3 to 10 seconds** long. Clips shorter than 1 s or longer than 15 s are dropped automatically.
- Cut at natural pauses between sentences, never in the middle of a word.
- Leave about 0.1 to 0.3 s of silence at the start and end of each clip.
- Each clip is one WAV file. The file name without `.wav` is the clip's ID, for example `clip_00001.wav` has the ID `clip_00001`.

### How much

| Hours of one speaker | What to expect |
| --- | --- |
| Under 3 | Not enough |
| About 5 | Understandable, with mistakes and artifacts |
| About 10 | Good |
| About 20 | Close to the best this model reaches |
| Over 30 | Small gains; cleaner data helps more than more data |

At about 6 seconds per clip, 20 hours is roughly 12,000 clips. Fifteen clean, consistent hours beat thirty noisy ones.

### Recording quality

- **One speaker**, with the same microphone, room and distance throughout.
- **Quiet room** with little echo; no music, traffic or other voices.
- **WAV, 44.1 or 48 kHz, 16- or 24-bit.** Not MP3 or other compressed formats: the model learns their artifacts. Mono or stereo both work.
- **No clipping:** keep peaks below about −3 dBFS. No heavy noise reduction or compression.
- **One speaking style,** pace and volume. The model copies exactly the style it hears.

### Transcripts

The model reads characters, so it learns exactly what the text shows.

- **Write everything as it is spoken.** Numbers, dates, times, abbreviations, units and symbols become words: "12 kg" must be written as the spoken words for "twelve kilograms" in your language.
- **Word for word.** The text must match the audio exactly. A clip with extra, missing or different words teaches the model to add or skip words.
- **Punctuation as it is read:** commas for pauses, question marks for questions.
- **Variety:** many different words; statements, questions and exclamations; short and long sentences. Do not repeat the same sentence many times.

### metadata.csv

A plain UTF-8 text file with one line per clip and no header line:

```
clip_00001|The first sentence, written exactly as it was spoken.
clip_00002|Is this the second sentence?
clip_00003|Short ones are fine too.
```

- The part before `|` is the clip ID (the WAV file name without `.wav`).
- The part after the last `|` is the text. The `|` character must not appear inside the text.
- Every ID must have a matching file in `wavs/`.

Put the files here:

```
data/raw/mydata/wavs/clip_00001.wav
data/raw/mydata/wavs/clip_00002.wav
...
data/raw/mydata/metadata.csv
```

## 6. Step 1: prepare the dataset

```bash
python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata
```

Takes a minute or two. It converts every clip to 24 kHz mono, trims silence at both ends to 0.1 s, evens out loudness, drops clips outside 1–15 s, splits off 100 clips for validation and 100 for testing, and builds the list of characters the model will know.

### Read the report before going on

Open `data/mydata/report.md`. Check:

- **Kept hours:** should be close to what you recorded. Many dropped clips mean something is wrong with lengths or files.
- **Flags:** clips worth a listen. "Speaking rate 3+ standard deviations" often means the text does not match the audio. "Digits in text" means numbers were not written as words: fix those transcripts.
- **Symbols:** every character the model will know. Characters "seen fewer than 10 times" are learned badly; fix typos or rewrite them as spoken words. "In val/test but not in training text" should say *none*.

### Check transcripts against the audio (recommended)

Whisper, a speech recognizer included in the bundle, listens to a random sample and compares what it hears with your text:

```bash
python -m lighttts.data.check_transcripts --manifest data/mydata/train.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 300
```

Replace `xx` with Whisper's two-letter code for your language. This takes about 10 minutes on the GPU. Open `data/mydata/transcript_check_train.md`: clips above 10% error are listed with the text and what Whisper heard. Listen to each one. Clips tagged "probably number formatting" are usually fine.

Also check the flagged clips from the report: copy their lines from `train.jsonl` into a file such as `data/mydata/flagged.jsonl` and run the same command with `--manifest data/mydata/flagged.jsonl`.

### Fix or exclude bad clips

Fix transcripts in `data/raw/mydata/metadata.csv`, or list clips to leave out, one ID per line, in a file:

```
# configs/mydata_exclude.txt: audio has words the transcript lacks
clip_00417
clip_02931
```

Then run Step 1 again, which rewrites `data/mydata` from scratch:

```bash
python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata \
    --exclude configs/mydata_exclude.txt
```

Repeat until the report looks clean. Time spent here saves days of training on bad data.

## 7. Step 2: write the experiment config

Create `configs/mydata.yaml`:

```yaml
# My voice. Use with: --config configs/base.yaml configs/mydata.yaml
train:
  run_name: mydata
  max_steps: 300000

text:
  lowercase: true
  symbols_file: data/mydata/symbols.json

data:
  train_manifest: data/mydata/train.jsonl
  val_manifest: data/mydata/val.jsonl
```

`configs/base.yaml` holds every other setting with good defaults. Do not edit it; override settings in your own file or on the command line with `--set` (see [Settings you may change](#12-settings-you-may-change)).

## 8. Step 3: train the vocoder and the acoustic model

The two trainings are independent. On a 24 GB GPU, run them **at the same time** in two terminals. On a 12–16 GB GPU, run them one after the other.

Long runs should survive a closed terminal, so start them with `nohup`:

```bash
# Terminal 1: vocoder, adapting the ready-made weights to your speaker (about 6 h)
nohup python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder vocoder.max_steps=50000 train.eval_every=10000 \
    > runs/mydata_vocoder.out 2>&1 &

# Terminal 2: acoustic model, from zero (about 17-23 h for 300k steps)
nohup python -m lighttts.train_acoustic --config configs/base.yaml configs/mydata.yaml \
    --set train.ckpt_every=5000 > runs/mydata.out 2>&1 &
```

### Watch progress

```bash
tail -f runs/mydata.out                   # Ctrl+C stops watching, not training
tensorboard --logdir runs                 # then open http://localhost:6006 in a browser
nvidia-smi                                # GPU use and memory
```

On an RTX 3090 the acoustic model does about 5 steps per second alone, or about 3.7 while the vocoder trains too. The losses `duration`, `prior` and `flow` should go down quickly at first, then slowly.

### Listen

Every 25,000 steps the acoustic training writes three synthesized validation sentences to `runs/mydata/samples/step_<step>/` and saves the averaged weights as `runs/mydata/ema_<step>.pt`. Listen to the samples: speech should be understandable from about 25k steps and keep getting smoother. The vocoder writes `runs/mydata_vocoder/vocoder_<step>.pt` and re-synthesized real clips in its own `samples/` folder.

### Stop and resume

To stop a run: `pkill -f lighttts.train_acoustic` (or `train_vocoder`). To resume, run exactly the same command again: training continues from `runs/<run_name>/latest.pt`. A crash or power loss costs at most the last 5,000 steps.

### When is it done

The run stops at `max_steps`. You may stop earlier if the samples stop improving between snapshots; any `ema_<step>.pt` can be used in the next steps. 200k–300k steps is a good target for 20 hours of data.

## 9. Step 4: fine-tune the vocoder on the model's predictions

**Optional, and keep the result only if Step 5 shows it helps.** The idea: a short extra fine-tune on the acoustic model's own predictions can teach the vocoder to clean up the model's small errors. In the English test it made results slightly *worse* (word error rate 4.8% instead of 4.5%), so the English demo voice does not use it. If you try it, evaluate both vocoders in Step 5 and keep the better one. Use your final acoustic snapshot and your final vocoder:

```bash
python -m lighttts.export_gta --checkpoint runs/mydata/ema_0300000.pt \
    --manifest data/mydata/train.jsonl data/mydata/val.jsonl --out data/mydata/gta

python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder_gta vocoder.gta_dir=data/mydata/gta \
          vocoder.pretrained_dir=runs/mydata_vocoder/vocoder_0050000.pt \
          vocoder.max_steps=10000 vocoder.learning_rate=1e-4 train.eval_every=5000
```

About 10 minutes for the export and 1 hour for the fine-tune. Use the file names that exist in your `runs/` folders. Delete `data/mydata/gta` afterwards; it is only needed for this step. The next steps use the vocoder from Step 3; if Step 4's vocoder evaluates better, use `runs/mydata_vocoder_gta/vocoder_0010000.pt` instead.

## 10. Step 5: evaluate

Write 30–50 sentences the model has never heard, one per line, as spoken, in `my_sentences.txt`. Include long and short sentences, questions, and words you know are hard. Then:

```bash
python -m lighttts.evaluate --checkpoint runs/mydata/ema_0300000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0050000.pt \
    --manifest data/mydata/test.jsonl --sentences my_sentences.txt \
    --whisper models/faster-whisper-large-v3-turbo --language xx --out runs/eval_mydata
```

Open `runs/eval_mydata/report.md`:

- **Word error rate:** synthesized speech should be at most 1.5 times the rate for the real recordings of the same sentences. Whisper also makes mistakes on real speech, which is why the comparison is to real recordings, not to zero.
- **Failures:** sentences where Whisper heard something quite different. A few one-word sentences failing is normal; failures on long sentences point to data problems.
- **Listen** to `runs/eval_mydata/synth/` and to your sentences' folder. Listening is the final judge.

To compare snapshots, run it for several `ema_<step>.pt` files and keep the best.

## 11. Step 6: export and use the voice

```bash
python -m lighttts.export_onnx --checkpoint runs/mydata/ema_0300000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0050000.pt --out exported/mydata
```

The export checks itself against the original model and fails loudly if they differ. `exported/mydata` (about 130 MB) is the finished voice: copy that folder to any Linux computer with this project installed. No GPU and no PyTorch are needed to use it.

From the command line:

```bash
python -m lighttts.onnx_tts --model exported/mydata \
    --text "First sentence. Second sentence." --out speech.wav
```

From Python:

```python
from lighttts.onnx_tts import Synthesizer

tts = Synthesizer("exported/mydata", threads=4)
audio = tts.synthesize("Text written exactly as it should be spoken.")  # float32 array
# tts.sample_rate is 24000; save with soundfile.write("out.wav", audio, tts.sample_rate)

for chunk in tts.stream(long_text):   # one array per sentence, to start playback early
    ...
```

Text you give the voice follows the same rules as the transcripts: numbers and symbols written as words. Characters the model never saw are skipped, with a warning.

## 12. Settings you may change

Change settings with `--set key=value` after the `--config` files, or in your `configs/mydata.yaml`.

| Setting | Default | When to change |
| --- | --- | --- |
| `train.batch_size` | 32 | Lower to 16 if the GPU runs out of memory |
| `train.max_steps` | 300000 in the example config | More if samples still improve; fewer for a quick test |
| `train.eval_every` | 25000 | How often samples and `ema_<step>.pt` are written |
| `train.ckpt_every` | 10000 | How often `latest.pt` is saved; 5000 loses less on a crash |
| `data.num_workers` | 4 | Raise to 6–8 if the GPU is not near 100% busy |
| `vocoder.batch_size` | 16 | Lower to 8 on a small GPU |
| `vocoder.max_steps` | 100000 | 30k–50k is usually enough when starting from the ready-made weights |
| `text.unicode_form` | NFC | NFD splits characters built from several parts; try it if your script has many combined characters |

At synthesis time (`onnx_tts` options or `synthesize()` arguments):

| Option | Default | Effect |
| --- | --- | --- |
| `--steps` | 4 | Decoder steps; 6–10 is slightly smoother and slower |
| `--temperature` | 0.667 | Lower (0.3–0.5) is flatter and steadier; higher is more varied |
| `--length-scale` | 1.0 | Above 1 speaks slower, below 1 faster |
| `--seed` | random | Fix it to get the same audio every time |

## 13. Troubleshooting

| Problem | Likely cause and fix |
| --- | --- |
| `torch.cuda.is_available()` prints `False` | The NVIDIA driver is missing or older than 560. Check with `nvidia-smi`. |
| `CUDA out of memory` | Another job uses the GPU, or the GPU is small: `--set train.batch_size=16`, and run the two trainings one after the other. |
| Training is slow and the GPU is not near 100% | The CPU cannot feed it: `--set data.num_workers=8`. |
| Samples mumble, skip or repeat words | Transcripts do not match the audio. Run the Whisper check and fix or exclude clips. |
| One word is always mispronounced | It is rare in the training text. Add recordings containing it, or write it differently (as it sounds). |
| Numbers are skipped or wrong | Digits reached the model. Write numbers as words, in the data and in the input text. |
| "skipping characters the model never saw" | The input contains characters missing from the training text. Rewrite them as words. |
| Buzzy or metallic sound | Train the vocoder longer; try Step 4 and keep it only if it evaluates better. |
| Training stopped (crash, reboot) | Run the same command again; it resumes from `latest.pt`. |
| Disk full | Delete old `ema_<step>.pt` snapshots you do not need, and `data/mydata/gta` after Step 4. |

## 14. Command cheat sheet

```bash
source .venv/bin/activate                                        # every new terminal
python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata [--exclude FILE]
python -m lighttts.data.check_transcripts --manifest data/mydata/train.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 300
python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml --set train.run_name=mydata_vocoder
python -m lighttts.train_acoustic --config configs/base.yaml configs/mydata.yaml
python -m lighttts.export_gta --checkpoint runs/mydata/ema_N.pt --manifest data/mydata/train.jsonl data/mydata/val.jsonl --out data/mydata/gta
python -m lighttts.train_vocoder ... --set vocoder.gta_dir=data/mydata/gta vocoder.pretrained_dir=runs/mydata_vocoder/vocoder_N.pt
python -m lighttts.evaluate --checkpoint ... --vocoder ... --manifest data/mydata/test.jsonl --whisper models/faster-whisper-large-v3-turbo --language xx --out runs/eval_mydata
python -m lighttts.export_onnx --checkpoint ... --vocoder ... --out exported/mydata
python -m lighttts.onnx_tts --model exported/mydata --text "..." --out out.wav
python -m lighttts.synthesize --checkpoint runs/mydata/ema_N.pt --text "..." --out out.wav   # PyTorch, for quick checks
```

Every command prints its full help with `--help`.

## 15. Glossary

- **Clip:** one short recording with its transcript.
- **Mel spectrogram:** a picture of sound: how much energy each pitch band has, about 94 times per second. The acoustic model draws it; the vocoder turns it into audio.
- **Acoustic model:** the network that turns text into a mel spectrogram.
- **Vocoder:** the network that turns a mel spectrogram into audio.
- **Step:** one update of the network on one batch of clips.
- **Checkpoint:** a saved state of training. `latest.pt` is for resuming; `ema_<step>.pt` and `vocoder_<step>.pt` are for using.
- **EMA weights:** a smoothed average of the weights over recent steps; they sound better than the raw weights at any single step.
- **Validation and test sets:** clips held back from training to check the model on speech it never learned from.
- **Whisper:** a speech recognizer used as an automatic listener to check transcripts and measure intelligibility.
- **Word error rate:** the share of words Whisper gets wrong compared with the text.
- **Real-time factor:** synthesis time divided by audio length; 0.05 means one second of speech takes 0.05 s to make.
- **ONNX:** a file format for trained networks that runs without PyTorch.
