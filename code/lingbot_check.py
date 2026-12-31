"""lingbot_check.py - LingBot-VA on recorded LIBERO episodes: does the weak first-pass error come from the test? (extra check, no verdict)

    python p4/lingbot_check.py
The first test reset the model at every frame and gave it a single image. The model is autoregressive: it is meant to start at the first frame and to get the
observed images and executed actions back after every chunk. Four settings: (single frame | whole episode) x (images as stored | mirrored left-right).
Whole episode: recorded images, and the recorded actions as the executed ones; every predicted action of a chunk counts (up to 16 steps ahead).
Metric as in vla_replay.py: mean absolute error / standard deviation of the data set, reference = mean action on the same frames.
"""
import json

import numpy as np
import torch

import vla_replay as V
from p4common import finish, gpu_note, guarded, make_run

MID = V.MODELS["lingbot_va"][0]


def setup(eps=(0, 1, 2)):
    """vla_replay.lerobot, but keeping the network and the data set"""
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class
    cfg = PreTrainedConfig.from_pretrained(MID)
    cfg.device, cfg.dtype, cfg.text_encoder_device = "cuda", torch.bfloat16, "cpu"
    net = get_policy_class(cfg.type).from_pretrained(MID, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=MID, preprocessor_overrides={"device_processor": {"device": "cuda"}})
    enc, memo = net._encode_prompt, {}
    net._encode_prompt = lambda s: memo[s] if s in memo else memo.setdefault(s, enc(s))                          # the text encoder runs on the CPU
    return cfg, net, pre, post, LeRobotDataset("lerobot/libero", episodes=list(eps), video_backend="pyav")


def replay(net, pre, post, item, idx, lo, hi, history):
    """predicted and recorded actions over the frames idx of one episode"""
    P, R = [], []
    A = np.stack([np.asarray(item(t)["action"], np.float32) for t in idx])
    N = 2 * (A - lo) / np.maximum(hi - lo, 1e-6) - 1
    torch.manual_seed(777)
    net.reset()
    for k, t in enumerate(idx):
        x = item(t)
        if not history:
            net.reset()
        fresh = len(net._action_queue) == 0
        first = not net._started
        b = pre({**{c: x[c][None] for c in net.config.obs_cam_keys}, "task": [x["task"]]})
        a = net.select_action(b)
        if fresh and history:                                                                                # recorded actions become the executed ones
            e, n = net._executed_actions, net.config.action_per_frame
            m = np.clip(np.arange(e.shape[2] * n) + k - (n if first else 0), 0, len(N) - 1)
            v = torch.as_tensor(N[m], dtype=e.dtype, device=e.device).reshape(e.shape[2], n, -1)
            for f in range(1 if first else 0, e.shape[2]):
                e[0, net.config.used_action_channel_ids, f, :, 0] = v[f].T
        P.append(post(a).float().cpu().numpy().reshape(-1))
        R.append(A[k])
    return np.stack(P), np.stack(R)


def main():
    run = make_run("chk4_lingbot", "P4_CHECK", "check", 45)

    def go():
        cfg, net, pre, post, ds = setup()
        item = lambda t: ds[int(t)]                                                                          # noqa: E731
        lo, hi = (post(torch.full((1, len(cfg.used_action_channel_ids)), s)).float().cpu().numpy().reshape(-1) for s in (-1.0, 1.0))
        st = ds.meta.stats["action"]
        mean, std = np.asarray(st["mean"], float).reshape(-1), np.maximum(np.asarray(st["std"], float).reshape(-1), 1e-3)
        ep = np.array([int(v) for v in ds.hf_dataset["episode_index"]])
        E = [np.where(ep == e)[0] for e in np.unique(ep)]
        out = {"image_hflip_in_checkpoint": bool(cfg.image_hflip), "action_low": lo.round(3).tolist(), "action_high": hi.round(3).tolist(),
               "tasks": [item(i[0])["task"] for i in E], "episode_lengths": [len(i) for i in E], "fps": ds.meta.fps}
        for history in (True, False):
            for flip in (cfg.image_hflip, not cfg.image_hflip):
                net.config.image_hflip = flip
                P, R = [], []
                for i in E[:2] if history else E[:1]:
                    p, r = replay(net, pre, post, item, i if history else i[np.linspace(0, len(i) - 1, 12).astype(int)], lo, hi, history)
                    P.append(p)
                    R.append(r)
                    if run.out_of_time():
                        break
                P, R = np.concatenate(P), np.concatenate(R)
                c = [round(float(np.corrcoef(P[:, d], R[:, d])[0, 1]), 2) if min(P[:, d].std(), R[:, d].std()) > 1e-6 else None for d in range(P.shape[1])]
                key = f"{'episode' if history else 'single'}_{'flipped' if flip else 'stored'}"
                out[key] = {"error": round(float((np.abs(P - R) / std).mean()), 4), "reference": round(float((np.abs(mean - R) / std).mean()), 4),
                            "correlation": c, "per_dimension": (np.abs(P - R) / std).mean(0).round(2).tolist(), "frames": len(P)}
                print("LINGBOT", key, json.dumps(out[key]), flush=True)
                (run.dir / "check.json").write_text(json.dumps(out, indent=1))
                if run.out_of_time():
                    break
        b = min((k for k in out if isinstance(out[k], dict)), key=lambda k: out[k]["error"])
        return finish(run, "pass", "check finished", "lowest error", out[b]["error"], out[b]["reference"], json.dumps(out) + gpu_note())
    guarded(run, "LingBot-VA test check", go)


if __name__ == "__main__":
    main()
