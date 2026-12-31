# WM_Action_LingBotVA

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | 8 recorded LIBERO demonstrations, open loop |
| Verdict | **pass** - stable, below the mean-action error |
| Metric | normalised action error (lower is better) = **0.1365** (reference: chance / trivial baseline = 0.6884) |
| Compute | 0.305 GPU-h on one RTX 4090, seed 777 |


## Notes

LingBot-VA (Causal World Modeling for Robot Control, 2026), autoregressive video-action model, LIBERO-Long checkpoint, LeRobot port, text encoder on the CPU; weights lerobot/lingbot_va_libero_long; 2197 frames of 8 whole LIBERO episodes, open loop with recorded images and actions as history; error per dimension [0.14, 0.13, 0.11, 0.19, 0.18, 0.15, 0.05]. Second test: the first one (0.6117, reference 0.6566) reset the model at every frame, gave it one image and left the pictures mirrored, which does not fit this autoregressive model; peak VRAM 13.2 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/vla_replay.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/vla_replay.py --model lingbot_va2
python - <<'EOF'
import json; print(json.load(open("runs/vla4_lingbot_va2/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
