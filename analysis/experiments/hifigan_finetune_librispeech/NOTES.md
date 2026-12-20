# Technical note (before training)

Inspected `mkl-vc/hifigan/`, `config_v1_wavlm.json`, both 2.5M-step checkpoints, and `mkl-vc/matcher.py` `KNeighborsVC.get_features` / `vocode`.

## Checkpoints

`analysis/ckpts/g_02500000.pt` and `prematch_g_02500000.pt` each contain a single key, `generator` (236 tensors). There is no discriminator, optimizer, or scheduler state. `lin_pre.weight` is `(512, 1024)`.

`Generator.load_state_dict(..., strict=True)` on `g_02500000.pt` returns no missing and no unexpected keys. The fine-tune loads that ordinary checkpoint only. Discriminators (MPD periods 2/3/5/7/11 and MSD) are created from the current `hifigan.models` classes and stay randomly initialized. That fact is written into every training checkpoint.

## Generator input and output

Config `mkl-vc/hifigan/config_v1_wavlm.json`:

- input `(batch, frames, 1024)`, not a mel spectrogram;
- `lin_pre`: 1024 → 512, then the usual HiFi-GAN conv stack;
- upsample rates `[10, 8, 2, 2]`, product **320** samples per frame at 16 kHz;
- `segment_size` 7040 = 22 × 320;
- output `(batch, 1, frames * 320)` passed through `tanh`;
- no extra feature normalization or projection before `Generator.forward`.

A full test-clean utterance (`1089-134686-0000`, 166960 samples) produced features `(1, 521, 1024)` and audio `(1, 1, 166720)`. 521 × 320 = 166720. The strict load and this length check were run in this environment.

## Features

Inference (`matcher.get_features`, VAD off) is the source of truth:

- `torchaudio.load(..., normalize=True)`, mono mean if needed, resample to 16 kHz only when the file is not already 16 kHz;
- no per-utterance peak normalization (`normalize(audio) * 0.95` exists only on the non-fine-tuning mel path);
- `WavLM-Large` checkpoint `f2d5200…wavlm_large.pt`;
- `extract_features(..., output_layer=6)`, which this code maps to encoder layer index 5;
- 1024-d, frozen, no VAD.

`cfg.normalize` is `True` in the checkpoint, but `WavLM.extract_features` in this repo does not layer-norm the waveform. Preprocessing follows the method that inference actually calls.

## Alignment

The convolutional encoder is unpadded:

`[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2`

Its output length matches WavLM layer 6 (521 frames on the utterance above; the closed-form conv length is the same). The generator then emits `n_frames * 320` samples. The waveform tail `n_samples - n_frames * 320` has no feature frame. On the checked files it was 80, 240, or exactly 320 samples: a whole hop can remain when the unpadded stack still cannot emit another frame. The target is always the prefix of length `n_frames * 320`.

Training crops therefore use a zero left offset, the same rule as `MelDataset` in fine-tuning mode:

- features `[t, t + 22)`
- waveform `[t * 320, (t + 22) * 320)`

Only starts with `t + 22 <= n_frames` are valid. The dropped tail is not a learned shift.
