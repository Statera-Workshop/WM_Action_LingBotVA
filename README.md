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
| Data | 8 recorded LIBERO demonstrations (200 frames), open loop |
| Verdict | **pass** - stable, below the mean-action error |
| Metric | normalised action error (lower is better) = **0.6117** (reference: chance / trivial baseline = 0.6566) |
| Compute | 1.686 GPU-h on one RTX 4090, seed 777 |


## Notes

LingBot-VA (Causal World Modeling for Robot Control, 2026), autoregressive video-action model, LIBERO-Long checkpoint, LeRobot port, text encoder on the CPU; weights lerobot/lingbot_va_libero_long; 56 frames of 8 LIBERO episodes, open loop; error per dimension [0.62, 0.76, 0.55, 0.75, 0.6, 0.49, 0.51]; camera names match; peak VRAM 12.4 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/vla_replay.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/vla_replay.py --model lingbot_va
python - <<'EOF'
import json; print(json.load(open("runs/vla4_lingbot_va/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
