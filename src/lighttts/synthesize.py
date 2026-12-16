"""Text -> WAV with a trained acoustic model and Vocos. Reads local files only.

  python -m lighttts.synthesize --checkpoint runs/ljspeech_char/ema_0150000.pt \\
      --text "Text written exactly as it should be spoken." --out out.wav
"""

from __future__ import annotations

import argparse

import soundfile as sf
import torch

from lighttts.checkpoint import load_acoustic
from lighttts.models.vocos import Vocos
from lighttts.text import Tokenizer, intersperse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocoder", help="official Vocos folder or a train_vocoder .pt file "
                                     "(default: the config's pretrained_dir)")
    p.add_argument("--steps", type=int, help="decoder Euler steps (default: the config's)")
    p.add_argument("--temperature", type=float, help="starting noise scale (default: config)")
    p.add_argument("--length-scale", type=float, default=1.0, help="above 1 speaks slower")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    model, cfg, symbols = load_acoustic(args.checkpoint)
    tokenizer = Tokenizer(symbols, cfg.text.unicode_form, cfg.text.lowercase)
    unknown = tokenizer.unknown(args.text)
    if unknown:
        print(f"skipping characters the model never saw: {' '.join(sorted(unknown))}")
    encoded = tokenizer.encode(args.text)
    if not encoded:
        raise SystemExit("the text has no characters this model knows")
    ids = torch.tensor([intersperse(encoded)])
    mel, _ = model.synthesise(ids, torch.tensor([ids.shape[1]]),
                              args.steps or cfg.model.flow.n_steps,
                              cfg.model.flow.temperature if args.temperature is None
                              else args.temperature, args.length_scale)
    vocoder = Vocos(cfg.audio, cfg.vocoder)
    vocoder.load(args.vocoder or cfg.vocoder.pretrained_dir)
    with torch.no_grad():
        wav = vocoder.eval()(mel)[0].numpy()
    sf.write(args.out, wav, cfg.audio.sample_rate)
    print(f"{args.out}: {len(wav) / cfg.audio.sample_rate:.2f} s")


if __name__ == "__main__":
    main()
