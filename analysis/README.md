# Analysis

- `methods/` — grouping and Sinkhorn maps.
- `experiments/` — scripts. Shared helpers sit next to the script that owns the run.
- `results/` — metrics. Do not mix the poetry 100-pair numbers with the LibriSpeech 1000-pair numbers: the ASR model and the speaker set differ.
- `reports/` — stage notes. `REPORT.md` is the short overview.
- `notebooks/` — listening.
- `ckpts/` — frozen checkpoints.

Start from `REPORT.md`, then open the result directory named in that report.
