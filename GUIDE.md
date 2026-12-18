# lighttts guide: train and use your own voice

This guide is for developers who will train and use the voice. You need basic Linux terminal skills: changing folders, running commands, editing a text file. No machine-learning background is needed; the terms used are explained in the [Glossary](#15-glossary).

It takes you from a Linux machine with the NVIDIA driver installed to a trained voice that speaks any text you give it. Follow the steps in order; each one says what to run and what to check before moving on, and long ones say how long they take. If something goes wrong, check [Troubleshooting](#13-troubleshooting) first.

## Contents

1. [What you are building](#1-what-you-are-building)
2. [What you need](#2-what-you-need)
3. [Install from the package archive](#3-install-from-the-package-archive)
4. [Folder layout: where everything goes](#4-folder-layout-where-everything-goes)
5. [Your recordings: what kind and how much](#5-your-recordings-what-kind-and-how-much)
6. [Step 1: write the experiment config](#6-step-1-write-the-experiment-config)
7. [Step 2: prepare the dataset](#7-step-2-prepare-the-dataset)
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

- The **acoustic model** (about 40 M parameters, sized for about 100 hours of recordings) reads text, one character at a time, and draws a *mel spectrogram*: a picture of the sound over time. It learns how long each character lasts and what it sounds like.
- The **vocoder** (Vocos, 13.5 M parameters) turns that picture into audio you can hear, at 24 kHz.

You train both on your recordings. The acoustic model always starts from zero. The vocoder starts from ready-made weights that model sound in general (not any language) and adapts to your speaker. The finished voice runs on an ordinary CPU, about 10 times faster than real time (on a 6-core desktop CPU with 4 threads).

The model reads characters, not words or dictionary pronunciations. So it works for any language and needs no language rules, but it learns pronunciation only from your recordings. Good transcripts matter a lot.

## 2. What you need

| For | Hardware |
| --- | --- |
| Training | Linux x86_64, one NVIDIA GPU with 16 GB or more, RTX 30-series or newer (e.g. RTX 3090, 4090 or 4060 Ti 16 GB; 12 GB works with a smaller batch, see [GPU memory](#gpu-memory)), NVIDIA driver 560 or newer, 32 GB RAM, 150 GB free disk plus the size of your raw recordings |
| Using a trained voice | Any Linux x86_64 computer; no GPU needed |

Training on a CPU only is far too slow to be useful.

Expected training time for about 100 hours of recordings on one RTX 3090: about 2 days in total (the vocoder about 6 hours, then the acoustic model about 36 hours). Slower GPUs take longer.

## 3. Install from the package archive

The package archive is about 5.9 GB. It contains Python, every package, the model files and this project. It comes as three parts under 2 GB each, the largest file a GitHub release accepts; parts that size also fit USB drives formatted as FAT32 (a common default), which cannot hold a file over 4 GB. Use a drive with at least 6 GB free.

**Getting it,** on any computer with internet:

- **Browser:** log in to GitHub, open the `tts-backend` repository, then **Releases**, and open the newest **lighttts packages**. Download every file under **Assets** into one folder, except the two **Source code** files GitHub adds.
- **Command line:** inside a copy of this repository, with a GitHub token that can read it, one command downloads the parts and checks them:
  ```bash
  GITHUB_TOKEN=<your token> scripts/download_packages.sh ~/Downloads/lighttts-packages
  ```

Copy the whole folder (the `.part-0`, `.part-1`, `.part-2`, `.sha256` and `HOW-TO-INSTALL.txt` files) to the machine you will train on.

**Installing it** on that machine, inside that folder:

```bash
cat lighttts-packages.tar.part-* > lighttts-packages.tar
sha256sum -c lighttts-packages.tar.sha256   # must print: lighttts-packages.tar: OK
tar -xf lighttts-packages.tar               # creates the folder lighttts-packages
cd lighttts-packages
./install.sh ~/lighttts                     # installs into ~/lighttts; takes a few minutes
cd ~/lighttts
scripts/selftest.sh                         # about 3 minutes; must end with "self-test passed"
source .venv/bin/activate                   # do this in every new terminal before running commands
```

From now on, run every command from `~/lighttts` with the environment activated: in each new terminal, first run `cd ~/lighttts && source .venv/bin/activate`.

If `sha256sum` prints `FAILED`, a part was damaged in transfer: copy or download the parts again.

The self-test cuts off the network (or, where Linux does not allow that, blocks web access) to prove nothing needs downloading, runs the test suite, then prepares, trains, exports and synthesizes a tiny made-up dataset. If it passes, the installation is complete. You may then delete the extracted `lighttts-packages` folder and the joined `.tar` file. Keep the `.part-*`, `.sha256` and `HOW-TO-INSTALL.txt` files if you will install the voice on other computers (Step 6).

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

The first must print `True`, the second the GPU name. If the first prints `False`, see [Troubleshooting](#13-troubleshooting).

Try the ready-made English demo voice to hear what the system does:

```bash
python -m lighttts.onnx_tts --model exported/ljspeech \
    --text "Hello. This voice was trained on twenty four hours of English." --out demo.wav
```

## 4. Folder layout: where everything goes

```
~/lighttts/
  data/raw/mydata/        YOUR recordings go here (Step 2 input)
    wavs/                   one .wav file per clip
    metadata.csv            one line per clip: id|text
  data/mydata/            prepared dataset, written by Step 2 (do not edit by hand)
  configs/                settings: base.yaml (defaults) and one file per experiment
  runs/                   training output: checkpoints, logs, audio samples
  exported/               finished voices for CPU use (Step 6)
  models/                 ready-made files: Vocos weights, Whisper (do not change)
  eval/                   example English test sentences
```

Simplest: keep the name `mydata`; every command in this guide then works as written. If you choose another name (no spaces), replace `mydata` everywhere, including inside `configs/mydata.yaml`.

## 5. Your recordings: what kind and how much

The recordings decide the quality more than any setting. Read this section before recording or collecting data.

### Clips, not long recordings

- One sentence or phrase per clip, **mostly 3 to 10 seconds** long. Clips shorter than 1 s or longer than 15 s are dropped automatically.
- Cut at natural pauses between sentences, never in the middle of a word.
- Leave about 0.1 to 0.3 s of silence at the start and end of each clip.
- Each clip is one WAV file. The file name without `.wav` is the clip's ID, for example `clip_00001.wav` has the ID `clip_00001`.

lighttts does not split long recordings: cut them into clips with an audio editor before Step 2. Short clips train with less GPU memory, let the model learn more reliably which sound belongs to which character, and a transcript mistake spoils only one clip.

### How much

| Hours of one speaker | What to expect |
| --- | --- |
| Under 3 | Not enough |
| About 5 | Understandable, with mistakes and artifacts |
| About 10 | Good |
| About 20 | Very good; use the smaller model size (Step 1) |
| 50 to 100 | The best this model reaches; the default size is set for this |
| Over 100 | Small gains; cleaner data helps more than more data |

At about 6 seconds per clip, 100 hours is roughly 60,000 clips. Fifty clean, consistent hours beat a hundred noisy ones.

### Recording quality

- **One speaker**, with the same microphone, room and distance throughout.
- **Quiet room** with little echo; no music, traffic or other voices.
- **WAV, 44.1 or 48 kHz, 16- or 24-bit.** Not MP3 or other compressed formats: the model learns their artifacts. Mono or stereo both work.
- **No clipping:** keep peaks below about −3 dBFS. No heavy noise reduction or dynamic-range compression (effects that even out loudness).
- **One speaking style,** pace and volume. The model copies exactly the style it hears.

### Transcripts

The model reads characters, so it learns exactly what the text shows.

- **Write everything as it is spoken.** Numbers, dates, times, abbreviations, units and symbols become words: "12 kg" must be written as the spoken words for "twelve kilograms" in your language.
- **Word for word.** The text must match the audio exactly. A clip with extra, missing or different words teaches the model to add or skip words.
- **Punctuation as it is read:** commas for pauses, question marks for questions.
- **Variety:** many different words; statements, questions and exclamations; short and long sentences. Do not repeat the same sentence many times.
- **The same rules apply later** to the text you give the finished voice: there is no separate step that turns numbers or symbols into words.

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

## 6. Step 1: write the experiment config

Create `configs/mydata.yaml`:

```yaml
# My voice. Use with: --config configs/base.yaml configs/mydata.yaml
train:
  run_name: mydata
  max_steps: 500000

text:
  lowercase: true
  symbols_file: data/mydata/symbols.json   # written by Step 2

data:
  train_manifest: data/mydata/train.jsonl
  val_manifest: data/mydata/val.jsonl
```

The default model (about 40 M parameters) is sized for about 100 hours. With about 30 hours or less, a smaller model (about 18 M) learns as well and trains faster; add this to the file:

```yaml
model:
  encoder:
    n_channels: 192
    filter_channels: 768
    n_layers: 6
  decoder:
    channels: [256, 256]
```

`configs/base.yaml` holds every other setting with good defaults. Do not edit it; override settings in your own file or on the command line with `--set` (see [Settings you may change](#12-settings-you-may-change)).

The `text` settings (`lowercase`, `unicode_form`) and the clip-length limits (`data.min_duration` and `data.max_duration`, 1 and 15 s by default) take effect when the dataset is prepared in Step 2, so set them here first. If you change them later, run Step 2 again: training refuses a dataset prepared with different text settings.

## 7. Step 2: prepare the dataset

```bash
python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata \
    --config configs/base.yaml configs/mydata.yaml
```

Takes a minute or two. It converts every clip to 24 kHz mono, trims silence at both ends to 0.1 s, evens out loudness, and drops clips that are outside 1–15 s, silent, unreadable, or have more text than their length allows. It then splits off 100 clips for validation and 100 for testing, and builds the list of characters the model will know. `--out` must be a different folder from `--raw`.

### Read the report before going on

Open `data/mydata/report.md`. Check:

- **Kept hours:** should be close to what you recorded. Many dropped clips mean something is wrong with lengths or files.
- **Flags:** clips worth a listen, with their IDs (the first 20 of each kind).
  - "speaking rate 3+ standard deviations from the mean": the clip is much faster or slower than your average, which often means the text does not match the audio.
  - "clipping on more than 0.1% of samples": the recording was too loud and is distorted.
  - "source sample rate below 22.05 kHz": low-quality audio.
  - "digits in text": numbers were not written as words; fix those transcripts.
- **Symbols:** every character the model will know. Characters "seen fewer than 10 times" are learned badly; fix typos or rewrite them as spoken words. "In val/test but not in training text" should say *none*; if not, fix the typo or exclude those clips.

### Check transcripts against the audio (recommended)

Whisper, a speech recognizer included in the package archive, listens to a random sample and compares what it hears with your text:

```bash
python -m lighttts.data.check_transcripts --manifest data/mydata/train.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 300 \
    --device cuda --compute-type float16
```

Replace `xx` with Whisper's code for your language (two or three letters). To list the codes:

```bash
python -c "from faster_whisper.tokenizer import _LANGUAGE_CODES; print(*_LANGUAGE_CODES)"
```

If your language is not in the list, skip this check and the flagged-clip check below; listen to the flagged clips instead. In Step 5, still run the evaluate command (it needs a code, so use `--language en`), ignore its error rates and failures, and judge only by listening to the clips it writes.

The check takes about 10 minutes on the GPU (without `--device cuda --compute-type float16` it runs on the CPU, much more slowly). Open `data/mydata/transcript_check_train.md`: clips above 10% error are listed with the text and what Whisper heard. Listen to each one. Clips tagged "probably number formatting" are usually fine.

Also check the flagged clips from the report. Put their IDs, one per line, in `data/mydata/flagged_ids.txt`, collect their lines from the three manifest files, and run the same check on them; the result is `data/mydata/transcript_check_flagged.md`:

```bash
grep -hFf <(awk 'NF {print "{\"id\": \"" $1 "\","}' data/mydata/flagged_ids.txt) \
    data/mydata/train.jsonl data/mydata/val.jsonl data/mydata/test.jsonl > data/mydata/flagged.jsonl
wc -l data/mydata/flagged.jsonl     # should equal the number of IDs
python -m lighttts.data.check_transcripts --manifest data/mydata/flagged.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 300 \
    --device cuda --compute-type float16
```

### Fix or exclude bad clips

Fix transcripts in `data/raw/mydata/metadata.csv`, or list clips to leave out in a file such as `configs/mydata_exclude.txt`, one ID per line. Lines starting with `#` are ignored, so you can note why:

```
# audio has words the transcript lacks
clip_00417
clip_02931
```

Then run Step 2 again, which rewrites the clips, manifests and report in `data/mydata`:

```bash
python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata \
    --config configs/base.yaml configs/mydata.yaml --exclude configs/mydata_exclude.txt
```

Repeat until the report looks clean. Time spent here saves days of training on bad data.

## 8. Step 3: train the vocoder and the acoustic model

The two trainings are independent. Run them one after the other: first the vocoder, then the acoustic model. (Running both at once needs more GPU memory and is not faster in total.) Both commands run in the background (`nohup … &`), so closing the terminal does not stop them.

```bash
mkdir -p runs   # install.sh creates it; this is a harmless safety net

# 1. Vocoder: adapts the ready-made weights to your speaker (about 6 h on an RTX 3090)
nohup python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder train.eval_every=10000 train.ckpt_every=5000 \
    > runs/mydata_vocoder.out 2>&1 &
```

When it has finished (the last lines of `runs/mydata_vocoder.out` show step 100000), start:

```bash
# 2. Acoustic model: trains from zero (about 36 h for 500k steps on an RTX 3090)
nohup python -m lighttts.train_acoustic --config configs/base.yaml configs/mydata.yaml \
    --set train.ckpt_every=5000 > runs/mydata.out 2>&1 &
```

### GPU memory

With the default settings the acoustic model needs about 14 GB of GPU memory and the vocoder about 6 GB, so any GPU with 16 GB or more trains both. (On an RTX 3090 with its memory limited to 13.5 GB it still trained at full speed.)

GPUs older than the RTX 30 series (e.g. T4, V100) lack bf16, the reduced precision training uses; on them it trains in fp32, slower and with more memory, and prints a warning. Use the 12 GB settings below on such a 16 GB GPU.

On a **12 GB GPU**, halve the acoustic model's batch and double its steps. In `configs/mydata.yaml`, replace the `train:` section with:

```yaml
train:
  run_name: mydata
  batch_size: 16
  max_steps: 1000000
  eval_every: 50000
```

Each step then uses half as many clips and runs about twice as fast, so the total time stays about the same; snapshot names then count to 1000000. Check memory use with `nvidia-smi`. It may show more than training needs, because PyTorch keeps freed memory for reuse.

### Watch progress

```bash
tail -f runs/mydata_vocoder.out           # the vocoder; Ctrl+C stops watching, not training
tail -f runs/mydata.out                   # the acoustic model, once it runs
tensorboard --logdir runs                 # then open http://localhost:6006 in a browser
nvidia-smi                                # GPU use and memory
```

On an RTX 3090 the acoustic model does about 3.9 steps per second and the vocoder about 4.5. The losses (numbers that measure the model's error) `duration`, `prior` and `flow` should go down quickly at first, then slowly.

### Listen

Every `train.eval_every` steps (25k by default, 50k with the 12 GB settings) the acoustic training writes three synthesized validation sentences to `runs/mydata/samples/step_<step>/` and saves a snapshot, `runs/mydata/ema_<step>.pt`. Listen to the samples: speech should be understandable from about 25k steps and keep getting smoother. The vocoder writes `runs/mydata_vocoder/vocoder_<step>.pt` and re-synthesized real clips in its own `samples/` folder.

### Stop and resume

To stop a run: `pkill -f lighttts.train_acoustic` (or `train_vocoder`). To resume, run exactly the same command again: training continues from `runs/<run_name>/latest.pt`. A crash or power loss costs at most the last 5k steps.

### When is it done

The run stops at `max_steps`. You may stop earlier if the samples stop improving between snapshots; any `ema_<step>.pt` can be used in the next steps. 300k–500k steps is a good target for 100 hours of data. To train further after it stops, run the Step 3 command again with a larger limit, for example `--set train.ckpt_every=5000 train.max_steps=700000`; it continues from `latest.pt`.

The commands below use `ema_0500000.pt` and `vocoder_0100000.pt`; use the file names that exist in your `runs/` folders.

## 9. Step 4: fine-tune the vocoder on the model's predictions

**Optional, and keep the result only if Step 5 shows it helps.** The idea: a short extra fine-tune on the acoustic model's own predictions can teach the vocoder to clean up the model's small errors. In the English test it made results slightly *worse* (word error rate 4.8% instead of 4.5%), so the English demo voice does not use it. If you try it, evaluate both vocoders in Step 5 and keep the better one. Use your final acoustic snapshot and your final vocoder:

```bash
python -m lighttts.export_gta --checkpoint runs/mydata/ema_0500000.pt \
    --manifest data/mydata/train.jsonl data/mydata/val.jsonl --out data/mydata/gta

python -m lighttts.train_vocoder --config configs/base.yaml configs/mydata.yaml \
    --set train.run_name=mydata_vocoder_gta vocoder.gta_dir=data/mydata/gta \
          vocoder.pretrained_dir=runs/mydata_vocoder/vocoder_0100000.pt \
          vocoder.max_steps=10000 vocoder.learning_rate=1e-4 train.eval_every=5000
```

About 10 minutes for the export and 1 hour for the fine-tune. Delete `data/mydata/gta` afterwards; it is only needed for this step. The next steps use the vocoder from Step 3; if Step 4's vocoder evaluates better, use `runs/mydata_vocoder_gta/vocoder_0010000.pt` instead.

## 10. Step 5: evaluate

Write 30–50 sentences the model has never heard, one per line, as spoken, in `my_sentences.txt`. Include long and short sentences, questions, and words you know are hard. Then:

```bash
python -m lighttts.evaluate --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt \
    --manifest data/mydata/test.jsonl --sentences my_sentences.txt \
    --whisper models/faster-whisper-large-v3-turbo --language xx --out runs/eval_mydata
```

Open `runs/eval_mydata/report.md`:

- **Error rates:** the word error rate of the synthesized speech should be at most 1.5 times that of the real recordings of the same sentences. Whisper also makes mistakes on real speech, which is why the comparison is to real recordings, not to zero. For languages written without spaces between words, judge by the character error rate instead.
- **Failures:** sentences where Whisper heard something quite different. A few one-word sentences failing is normal; failures on long sentences point to data problems.
- **Listen** to `runs/eval_mydata/synth/` and `runs/eval_mydata/my_sentences/`. Listening is the final judge.

To compare snapshots, run it for several `ema_<step>.pt` files, each with its own `--out` folder, and keep the best. If you did Step 4, run it again with `--vocoder runs/mydata_vocoder_gta/vocoder_0010000.pt --out runs/eval_mydata_gta` and compare the two reports.

## 11. Step 6: export and use the voice

```bash
python -m lighttts.export_onnx --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --out exported/mydata
```

The export checks itself against the original model and fails loudly if they differ. `exported/mydata` (about 215 MB; about 128 MB with the smaller size) is the finished voice: copy that folder to any Linux computer with this project installed from the same package archive ([section 3](#3-install-from-the-package-archive); skip the GPU check). No GPU and no PyTorch are needed to use it.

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
# tts.sample_rate is 24000; save with: import soundfile; soundfile.write("out.wav", audio, tts.sample_rate)

for chunk in tts.stream(long_text):   # one array per sentence, to start playback early
    ...
```

Text you give the voice follows the same rules as the transcripts: numbers and symbols written as words. Characters the model never saw are skipped, with a warning.

## 12. Settings you may change

Change settings with `--set key=value` after the `--config` files, or in your `configs/mydata.yaml`, where `train.batch_size=16` is written as `batch_size: 16` under `train:`.

| Setting | Default | When to change |
| --- | --- | --- |
| `train.batch_size` | 32 | 16 on a 12 GB GPU, with `train.max_steps` and `train.eval_every` doubled (see [GPU memory](#gpu-memory)) |
| `train.max_steps` | 500000 | More if samples still improve; fewer for a quick test |
| `train.eval_every` | 25000 | How often samples and `ema_<step>.pt` are written |
| `train.ckpt_every` | 10000 | How often `latest.pt` is saved; 5000 loses less on a crash |
| `data.num_workers` | 4 | Raise to 6–8 if the GPU is not near 100% busy |
| `vocoder.batch_size` | 16 | Lower to 8 on a small GPU, or if the vocoder runs out of memory |
| `vocoder.max_steps` | 100000 | 50k–100k is usually enough when starting from the ready-made weights |
| `model.*` (sizes) | about 40 M parameters | With about 30 hours or less, use the smaller size shown in Step 1 |
| `text.unicode_form` | NFC | NFD splits characters built from several parts; try it if your script has many combined characters. Set it before Step 2 and prepare again after changing it |
| `text.lowercase` | true | Set to false only if your script's capitals sound different; prepare again after changing it |

At synthesis time (`onnx_tts` command options, or the matching `synthesize()` arguments in Python):

| Option | Python argument | Default | Effect |
| --- | --- | --- | --- |
| `--steps` | `n_steps` | 4 | Passes the acoustic model makes to draw the mel spectrogram; 6–10 is slightly smoother and slower |
| `--temperature` | `temperature` | 0.667 | Lower (0.3–0.5) is flatter and steadier; higher is more varied |
| `--length-scale` | `length_scale` | 1.0 | Above 1 speaks slower, below 1 faster |
| `--seed` | `seed` | random | Fix it to get the same audio every time |

## 13. Troubleshooting

| Problem | Likely cause and fix |
| --- | --- |
| `No module named lighttts` or `python: command not found` | This terminal has no active environment: `cd ~/lighttts && source .venv/bin/activate`. |
| `torch.cuda.is_available()` prints `False` | The NVIDIA driver is missing or older than 560. Check with `nvidia-smi`. |
| `CUDA out of memory` | Another program uses the GPU (check with `nvidia-smi`), the two trainings run at the same time, or the GPU has less than 16 GB: use the 12 GB settings in [GPU memory](#gpu-memory), and `--set vocoder.batch_size=8` for the vocoder. |
| "was prepared with text settings ... but the config asks for ..." | The dataset and the config disagree on `text.unicode_form` or `text.lowercase`. Prepare again with your config (Step 2). |
| Training is slow and the GPU is not near 100% | The CPU cannot feed it: `--set data.num_workers=8`. |
| Samples mumble, skip or repeat words | Transcripts do not match the audio. Run the Whisper check and fix or exclude clips. |
| One word is always mispronounced | It is rare in the training text. Add recordings containing it, or write it differently (as it sounds). |
| Numbers are skipped or wrong | Digits reached the model. Write numbers as words, in the data and in the input text. |
| "skipping characters the model never saw" | The input contains characters missing from the training text. Rewrite them as words. |
| Buzzy or metallic sound | Train the vocoder longer: run its Step 3 command again with `vocoder.max_steps=150000`; it continues from its last save and writes `runs/mydata_vocoder/vocoder_0150000.pt`. Use that file instead of `vocoder_0100000.pt` in Steps 5 and 6. Or try Step 4 and keep it only if it evaluates better. |
| Training stopped (crash, reboot) | Run the same command again; it resumes from `latest.pt`. |
| Disk full | Delete old `ema_<step>.pt` snapshots you do not need, and `data/mydata/gta` after Step 4. |

## 14. Command cheat sheet

```bash
cd ~/lighttts && source .venv/bin/activate   # every new terminal
C="--config configs/base.yaml configs/mydata.yaml"   # shorthand; set it again in each new terminal

python -m lighttts.data.prepare --raw data/raw/mydata --out data/mydata $C
#   add --exclude configs/mydata_exclude.txt to leave out bad clips
python -m lighttts.data.check_transcripts --manifest data/mydata/train.jsonl \
    --model models/faster-whisper-large-v3-turbo --language xx --sample 300 \
    --device cuda --compute-type float16
# long runs: use the nohup form from Step 3
python -m lighttts.train_vocoder $C --set train.run_name=mydata_vocoder \
    train.eval_every=10000 train.ckpt_every=5000                             # first
python -m lighttts.train_acoustic $C --set train.ckpt_every=5000              # then
python -m lighttts.export_gta --checkpoint runs/mydata/ema_0500000.pt \
    --manifest data/mydata/train.jsonl data/mydata/val.jsonl --out data/mydata/gta  # optional
python -m lighttts.train_vocoder $C --set train.run_name=mydata_vocoder_gta \
    vocoder.gta_dir=data/mydata/gta vocoder.pretrained_dir=runs/mydata_vocoder/vocoder_0100000.pt \
    vocoder.max_steps=10000 vocoder.learning_rate=1e-4 train.eval_every=5000      # optional
python -m lighttts.evaluate --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --manifest data/mydata/test.jsonl \
    --sentences my_sentences.txt --whisper models/faster-whisper-large-v3-turbo \
    --language xx --out runs/eval_mydata
python -m lighttts.export_onnx --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --out exported/mydata
python -m lighttts.onnx_tts --model exported/mydata --text "..." --out out.wav
# quick test straight from a snapshot, without exporting:
python -m lighttts.synthesize --checkpoint runs/mydata/ema_0500000.pt \
    --vocoder runs/mydata_vocoder/vocoder_0100000.pt --text "..." --out out.wav
```

Replace the step numbers in file names (`0500000`, `0100000`) with the ones that exist in your `runs/` folders. Every command prints its full help with `--help`.

## 15. Glossary

- **Clip:** one short recording with its transcript.
- **Manifest:** a `.jsonl` file listing clips, one per line, with each clip's ID, audio file and text (`train.jsonl`, `val.jsonl`, `test.jsonl`).
- **Parameters, weights:** the numbers inside a network that training adjusts. "40 M parameters" means 40 million of them.
- **Mel spectrogram:** a picture of sound: how much energy each pitch band has, about 94 times per second. The acoustic model draws it; the vocoder turns it into audio.
- **Acoustic model:** the network that turns text into a mel spectrogram.
- **Vocoder:** the network that turns a mel spectrogram into audio.
- **Batch:** the group of clips the network learns from in one step; `batch_size` is how many. Smaller batches need less GPU memory.
- **Step:** one update of the network on one batch of clips.
- **Loss:** a number that measures how far the network's output is from the target; training makes it go down.
- **Fine-tune:** continue training from existing weights instead of from zero, usually briefly and with a lower learning rate.
- **Learning rate:** how large a change each step makes to the weights; fine-tuning uses a smaller one.
- **TensorBoard:** a web page that plots the losses while training runs.
- **GTA (ground-truth aligned) mels:** mel spectrograms the acoustic model predicts with the timing of the real recordings, so they line up with the real audio. Used only in Step 4.
- **Checkpoint:** a saved state of training. `latest.pt` is for resuming; `ema_<step>.pt` and `vocoder_<step>.pt` are for using.
- **Snapshot:** a saved `ema_<step>.pt` file. EMA (exponential moving average) weights are a smoothed average of the weights over recent steps; they sound better than the raw weights at any single step.
- **Validation and test sets:** clips held back from training to check the model on speech it never learned from.
- **Whisper:** a speech recognizer used as an automatic listener to check transcripts and measure intelligibility.
- **Word error rate (WER), character error rate (CER):** the share of words, or of characters, Whisper gets wrong compared with the text.
- **Artifacts:** sounds that should not be there, such as buzz, crackle or a metallic tone.
- **Clipping:** distortion when a recording is louder than the format can hold. **dBFS** measures level against that limit: 0 dBFS is the limit, −3 dBFS is a little below it.
- **Real-time factor:** synthesis time divided by audio length; 0.05 means one second of speech takes 0.05 s to make. The evaluation report shows it.
- **ONNX:** a file format for trained networks that runs without PyTorch.
