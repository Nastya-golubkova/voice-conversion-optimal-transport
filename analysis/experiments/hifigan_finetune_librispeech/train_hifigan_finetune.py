#!/usr/bin/env python3
"""DDP fine-tune of the ordinary WavLM HiFi-GAN on cached LibriSpeech pairs."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from common import (
    CACHE,
    CFG,
    EXP_DIR,
    GEN_CKPT,
    HOP,
    ROOT,
    hifigan_config,
    load_generator,
    new_discriminators,
)
from hifigan.meldataset import LogMelSpectrogram
from hifigan.models import discriminator_loss, feature_loss, generator_loss

RUN = EXP_DIR / "run"


class CachedSegments(Dataset):
    def __init__(self, records: list[dict], frames: int, train: bool):
        self.records = [r for r in records if r["n_frames"] >= frames]
        self.frames = frames
        self.train = train
        self._shards: dict[str, dict] = {}

    def __len__(self):
        return len(self.records)

    def _load(self, shard: str):
        if shard not in self._shards:
            if len(self._shards) > 6:
                self._shards.pop(next(iter(self._shards)))
            self._shards[shard] = torch.load(CACHE / shard, map_location="cpu", weights_only=False)
        return self._shards[shard]

    def __getitem__(self, index):
        rec = self.records[index]
        blob = self._load(rec["shard"])[rec["utt"]]
        feat = blob["feat"]
        wav = blob["wav"]
        max_start = feat.shape[0] - self.frames
        start = random.randint(0, max_start) if self.train else 0
        feat = feat[start:start + self.frames]
        wav = wav[:, start * HOP:(start + self.frames) * HOP]
        return feat.float(), wav.squeeze(0).float()


def setup():
    dist.init_process_group(backend="nccl")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    return dist.get_rank(), dist.get_world_size(), torch.device(f"cuda:{local}")


def load_report(gen) -> dict:
    state = torch.load(GEN_CKPT, map_location="cpu", weights_only=False)
    keys = list(state) if isinstance(state, dict) else []
    report = {
        "path": str(GEN_CKPT),
        "top_level_keys": keys,
        "generator_tensors": len(state["generator"]),
        "strict_generator_load": True,
        "discriminator_source": "random_init",
        "reason": "g_02500000.pt contains only generator weights",
        "lin_pre": list(gen.lin_pre.weight.shape),
    }
    print("checkpoint_load " + json.dumps(report), flush=True)
    (RUN / "checkpoint_load.json").write_text(json.dumps(report, indent=2))
    return report


def save_ckpt(path, gen, mpd, msd, optim_g, optim_d, sched_g, sched_d, step, epoch, h):
    torch.save({
        "generator": gen.state_dict(),
        "mpd": mpd.state_dict(),
        "msd": msd.state_dict(),
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict(),
        "sched_g": sched_g.state_dict(),
        "sched_d": sched_d.state_dict(),
        "step": step,
        "epoch": epoch,
        "config": CFG,
        "hifigan": dict(h),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, path)
    torch.save({"generator": gen.state_dict()}, Path(str(path).replace("train_", "g_")))


def validate(gen, loader, melspec, device, step, fixed_dir: Path | None):
    gen.eval()
    mel_sum, n = 0.0, 0
    saved = 0
    with torch.inference_mode():
        for feat, wav in loader:
            feat = feat.to(device, non_blocking=True)
            wav = wav.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = gen(feat).squeeze(1).float()
            target_mel = melspec(wav)
            pred_mel = melspec(pred)
            frames = min(target_mel.shape[-1], pred_mel.shape[-1])
            mel_sum += F.l1_loss(target_mel[..., :frames], pred_mel[..., :frames]).item()
            n += 1
            if fixed_dir is not None and saved < 8:
                utt_dir = fixed_dir / f"step_{step:07d}"
                utt_dir.mkdir(parents=True, exist_ok=True)
                torchaudio_save(utt_dir / f"{saved:02d}_pred.wav", pred[0].float().cpu())
                if step == 0:
                    torchaudio_save(fixed_dir / f"{saved:02d}_original.wav", wav[0].float().cpu())
                    torch.save(feat[0].float().cpu(), fixed_dir / f"{saved:02d}_wavlm.pt")
                    torchaudio_save(fixed_dir / f"{saved:02d}_baseline.wav", pred[0].float().cpu())
                saved += 1
    gen.train()
    return mel_sum / max(n, 1)


def torchaudio_save(path: Path, wav: torch.Tensor):
    import torchaudio
    torchaudio.save(str(path), wav[None].clamp(-1, 1), 16000)


def main():
    global RUN
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=CFG["full_steps"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size_per_gpu"])
    parser.add_argument("--lr", type=float, default=CFG["generator_lr"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default=str(RUN))
    args = parser.parse_args()

    rank, world, device = setup()
    RUN = Path(args.run_dir)
    if rank == 0:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "config.json").write_text(json.dumps(CFG, indent=2))
    dist.barrier()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(CFG["seed"] + rank)

    records = [json.loads(line) for line in (CACHE / "manifest.jsonl").read_text().splitlines() if line.strip()]
    train_recs = [r for r in records if r["subset"].startswith("train-")]
    valid_recs = [r for r in records if r["subset"] == "dev-clean"]
    if not train_recs or not valid_recs:
        raise SystemExit(f"need both subsets in the manifest, got train {len(train_recs)} dev {len(valid_recs)}")

    h = hifigan_config()
    frames = h.segment_size // h.hop_size
    train_ds = CachedSegments(train_recs, frames, train=True)
    valid_ds = CachedSegments(valid_recs[:32], frames, train=False)
    sampler = DistributedSampler(train_ds, shuffle=True)
    if len(train_ds) < args.batch_size * world:
        raise SystemExit(
            f"only {len(train_ds)} trainable utterances for batch {args.batch_size} x {world} GPUs"
        )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=0)

    gen = load_generator(GEN_CKPT, device, remove_weight_norm=False)
    mpd, msd = new_discriminators(device)
    if rank == 0:
        load_report(gen)
    gen = DistributedDataParallel(gen, device_ids=[device.index])
    mpd = DistributedDataParallel(mpd, device_ids=[device.index])
    msd = DistributedDataParallel(msd, device_ids=[device.index])

    optim_g = torch.optim.AdamW(gen.parameters(), args.lr, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), args.lr, betas=[h.adam_b1, h.adam_b2])
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay)
    melspec = LogMelSpectrogram(h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax).to(device)

    step, epoch = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        gen.module.load_state_dict(ckpt["generator"])
        mpd.module.load_state_dict(ckpt["mpd"])
        msd.module.load_state_dict(ckpt["msd"])
        optim_g.load_state_dict(ckpt["optim_g"])
        optim_d.load_state_dict(ckpt["optim_d"])
        sched_g.load_state_dict(ckpt["sched_g"])
        sched_d.load_state_dict(ckpt["sched_d"])
        step, epoch = ckpt["step"] + 1, ckpt["epoch"]
        if rank == 0:
            print(f"resumed {args.resume} at step {step}", flush=True)

    log_path = RUN / "train_log.jsonl"
    best_mel = float("inf")
    if rank == 0:
        base_mel = validate(gen.module, valid_loader, melspec, device, 0, RUN / "validation")
        print(f"baseline_val_mel {base_mel:.4f}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": 0, "val_mel": base_mel, "event": "baseline"}) + "\n")

    gen.train(); mpd.train(); msd.train()
    while step < args.steps:
        sampler.set_epoch(epoch)
        for feat, wav in loader:
            if step >= args.steps:
                break
            t0 = time.time()
            feat = feat.to(device, non_blocking=True)
            wav = wav.to(device, non_blocking=True)
            y = wav.unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_hat = gen(feat)
                y_mel = melspec(y.squeeze(1).float())
                y_hat_mel = melspec(y_hat.squeeze(1).float())
                frames_m = min(y_mel.shape[-1], y_hat_mel.shape[-1])
                y_mel = y_mel[..., :frames_m]
                y_hat_mel = y_hat_mel[..., :frames_m]

            optim_d.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_df_r, y_df_g, _, _ = mpd(y, y_hat.detach())
                y_ds_r, y_ds_g, _, _ = msd(y, y_hat.detach())
                loss_df, _, _ = discriminator_loss(y_df_r, y_df_g)
                loss_ds, _, _ = discriminator_loss(y_ds_r, y_ds_g)
                loss_d = loss_df + loss_ds
            if not torch.isfinite(loss_d):
                raise SystemExit(f"non-finite discriminator loss at step {step}")
            loss_d.backward()
            optim_d.step()

            optim_g.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * 45
                y_df_r, y_df_g, fmap_f_r, fmap_f_g = mpd(y, y_hat)
                y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = msd(y, y_hat)
                loss_fm = feature_loss(fmap_f_r, fmap_f_g) + feature_loss(fmap_s_r, fmap_s_g)
                loss_gen_f, _ = generator_loss(y_df_g)
                loss_gen_s, _ = generator_loss(y_ds_g)
                loss_g = loss_gen_s + loss_gen_f + loss_fm + loss_mel
            if not torch.isfinite(loss_g):
                raise SystemExit(f"non-finite generator loss at step {step}")
            loss_g.backward()
            optim_g.step()

            if rank == 0 and step % CFG["log_interval"] == 0:
                rec = {
                    "step": step,
                    "loss_g": float(loss_g.detach()),
                    "loss_d": float(loss_d.detach()),
                    "loss_mel": float(loss_mel.detach()),
                    "loss_fm": float(loss_fm.detach()),
                    "loss_adv": float((loss_gen_f + loss_gen_s).detach()),
                    "sec": time.time() - t0,
                }
                print(json.dumps(rec), flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            do_val = step > 0 and step % CFG["validation_interval"] == 0
            do_ckpt = step > 0 and step % CFG["checkpoint_interval"] == 0
            if do_val or do_ckpt or step + 1 == args.steps:
                dist.barrier()
                if rank == 0:
                    raw_g, raw_mpd, raw_msd = gen.module, mpd.module, msd.module
                    if do_val or step + 1 == args.steps:
                        val = validate(raw_g, valid_loader, melspec, device, step + 1, RUN / "validation")
                        print(f"val_mel step {step + 1} {val:.4f}", flush=True)
                        with log_path.open("a") as f:
                            f.write(json.dumps({"step": step + 1, "val_mel": val}) + "\n")
                        if val < best_mel:
                            best_mel = val
                            save_ckpt(RUN / "best_train.pt", raw_g, raw_mpd, raw_msd, optim_g, optim_d, sched_g, sched_d, step, epoch, h)
                    if do_ckpt or step + 1 == args.steps:
                        save_ckpt(RUN / f"train_{step + 1:07d}.pt", raw_g, raw_mpd, raw_msd, optim_g, optim_d, sched_g, sched_d, step, epoch, h)
                dist.barrier()
            step += 1
        sched_g.step()
        sched_d.step()
        epoch += 1

    if rank == 0:
        print(f"finished step {step}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
