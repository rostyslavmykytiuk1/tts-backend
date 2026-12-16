"""Acoustic model: symbol IDs -> normalized mel spectrogram (Matcha-TTS design).

Training: the encoder gives mu per symbol; alignment search picks the most likely
monotonic symbol-to-frame path; three losses follow: duration (predicted vs found
log durations), prior (mu against the mel) and flow matching (decoder velocity).
Inference: predicted durations expand mu to frames, and the decoder moves Gaussian
noise to a mel in a few Euler steps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from lighttts.config import Config
from lighttts.models.alignment import generate_path, maximum_path, sequence_mask
from lighttts.models.decoder import Decoder
from lighttts.models.text_encoder import TextEncoder


class AcousticModel(nn.Module):
    def __init__(self, n_vocab: int, cfg: Config, mel_mean: float = 0.0, mel_std: float = 1.0):
        super().__init__()
        self.n_feats = cfg.audio.n_mels
        self.sigma_min = cfg.model.flow.sigma_min
        self.encoder = TextEncoder(n_vocab, self.n_feats, cfg.model.encoder, cfg.model.duration)
        self.decoder = Decoder(self.n_feats, cfg.model.decoder)
        # mel statistics travel with the weights, so a checkpoint is self-contained
        self.register_buffer("mel_mean", torch.tensor(float(mel_mean)))
        self.register_buffer("mel_std", torch.tensor(float(mel_std)))

    def padded_length(self, frames: int) -> int:
        """Smallest length >= frames that the U-Net can halve and double back."""
        f = self.decoder.downsample_factor
        return int(math.ceil(frames / f) * f)

    def forward(self, x, x_lengths, y, y_lengths) -> dict[str, torch.Tensor]:
        """x: (batch, text) IDs; y: normalized mels (batch, n_feats, frames), frames padded."""
        mu_x, logw, x_mask = self.encoder(x, x_lengths)
        y_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(y.dtype)
        path = self._align(mu_x, x_mask, y, y_mask)

        logw_found = torch.log(1e-8 + path.sum(-1)).unsqueeze(1) * x_mask
        duration_loss = ((logw - logw_found) ** 2).sum() / x_lengths.sum()

        mu_y = self._expand(path.to(mu_x.dtype), mu_x)
        prior_loss = (0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask).sum() \
            / (y_mask.sum() * self.n_feats)
        return {"duration": duration_loss, "prior": prior_loss,
                "flow": self.flow_loss(y, y_mask, mu_y)}

    def _align(self, mu_x, x_mask, y, y_mask) -> torch.Tensor:
        """Alignment search on log N(y_frame; mu_symbol, I) for every symbol-frame pair.
        Always in fp32: under bf16 autocast the large terms cancel badly and move boundaries."""
        with torch.no_grad(), torch.autocast(device_type=mu_x.device.type, enabled=False):
            mu32, y32 = mu_x.float(), y.float()
            log_prior = (-0.5 * (y32**2).sum(1).unsqueeze(1)
                         + torch.bmm(mu32.transpose(1, 2), y32)
                         - 0.5 * (mu32**2).sum(1).unsqueeze(-1)
                         - 0.5 * math.log(2 * math.pi) * self.n_feats)
            return maximum_path(log_prior, (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1))

    @staticmethod
    def _expand(path: torch.Tensor, mu_x: torch.Tensor) -> torch.Tensor:
        """Each frame takes the mu of the symbol the path assigns it to."""
        return torch.bmm(path.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)

    def _decode(self, mu_y, y_mask, n_steps: int, temperature: float) -> torch.Tensor:
        """Euler steps from t=0 (noise) to t=1 (mel); returns log mel in natural units."""
        x_t = torch.randn_like(mu_y) * temperature
        for i in range(n_steps):
            t = torch.full((x_t.shape[0],), i / n_steps, device=x_t.device)
            x_t = x_t + self.decoder(x_t, y_mask, mu_y, t) / n_steps
        return x_t * self.mel_std + self.mel_mean

    def flow_loss(self, x1, mask, mu) -> torch.Tensor:
        """Conditional flow matching with straight (optimal-transport) paths."""
        b = x1.shape[0]
        t = torch.rand(b, 1, 1, device=x1.device, dtype=x1.dtype)
        z = torch.randn_like(x1)
        x_t = (1 - (1 - self.sigma_min) * t) * z + t * x1
        target = (x1 - (1 - self.sigma_min) * z) * mask
        pred = self.decoder(x_t, mask, mu, t.view(b))
        return F.mse_loss(pred, target, reduction="sum") / (mask.sum() * self.n_feats)

    @torch.inference_mode()
    def synthesise(self, x, x_lengths, n_steps: int = 4, temperature: float = 0.667,
                   length_scale: float = 1.0):
        """IDs -> (log mel in natural units (batch, n_feats, frames), frame counts)."""
        mu_x, logw, x_mask = self.encoder(x, x_lengths)
        durations = torch.ceil(torch.exp(logw) * x_mask * length_scale).squeeze(1)
        y_lengths = durations.sum(1).clamp(min=1).long()
        y_max = int(y_lengths.max())
        y_mask = sequence_mask(y_lengths, self.padded_length(y_max)).unsqueeze(1).to(mu_x.dtype)
        path = generate_path(durations.long(), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2))
                             .squeeze(1))
        mel = self._decode(self._expand(path, mu_x), y_mask, n_steps, temperature)
        return mel[:, :, :y_max], y_lengths

    @torch.inference_mode()
    def synthesise_aligned(self, x, x_lengths, y, y_lengths, n_steps: int = 4,
                           temperature: float = 0.667) -> torch.Tensor:
        """Predicted mels that line up frame by frame with real ones (y: normalized, padded to
        padded_length). Durations come from alignment search on the real mel, so a vocoder can
        be fine-tuned on these predictions against the real audio."""
        mu_x, _, x_mask = self.encoder(x, x_lengths)
        y_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(y.dtype)
        path = self._align(mu_x, x_mask, y, y_mask).to(mu_x.dtype)
        return self._decode(self._expand(path, mu_x), y_mask, n_steps, temperature) * y_mask
