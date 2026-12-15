"""Fast GPU ablation + coordinate tuner for the 5-rule `PairInfoBot`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from cabo.bots import HeuristicBot, PairInfoBot
from cabo.eval import evaluate_match_policy
from cabo.model import CaboActorBeliefNet


SEARCH_SPACE = {
    "cabo_sure_sum": [3.0, 4.0, 5.0],
    "cabo_mid_sum": [4.5, 5.5, 6.5],
    "cabo_lead_margin": [4.5, 6.5, 8.0],
    "pair_form_bonus": [1.5, 3.5, 5.5],
    "pair_max_val": [7.0, 9.0, 11.0],
    "unk_info_bonus": [1.0, 2.0, 3.5],
    "endgame_deck": [8.0, 11.0, 15.0],
    "anti_cabo_bonus": [2.0, 4.0, 6.0],
    "snipe_trigger_max_cum": [78.0, 84.0, 90.0],
    "snipe_trail_gap": [4.0, 8.0, 14.0],
}


def eval_candidate(
    params: dict,
    hbot: HeuristicBot,
    rl_ai: CaboActorBeliefNet,
    num_matches: int = 500,
    seed: int = 5555,
    device: str = "cuda",
) -> dict:
    bot = PairInfoBot(**params)
    mh = evaluate_match_policy(bot, hbot, num_matches=num_matches, device=device, seed=seed)
    mr = evaluate_match_policy(bot, rl_ai, num_matches=num_matches, device=device, seed=seed + 100)
    obj = (
        0.5 * mh["match_win_rate"]
        + 0.5 * mr["match_win_rate"]
        + 0.03 * (mh["round_score_edge"] + mr["round_score_edge"])
    )
    return {
        "obj": obj,
        "h_mwr": mh["match_win_rate"],
        "h_pen": mh["avg_round_score"],
        "h_opp_pen": mh["opp_avg_round_score"],
        "h_rst": mh["reset_100_rate"],
        "h_cabo": (mh["cabo_call_rate"], mh["cabo_success_rate"]),
        "r_mwr": mr["match_win_rate"],
        "r_pen": mr["avg_round_score"],
        "r_opp_pen": mr["opp_avg_round_score"],
        "r_rst": mr["reset_100_rate"],
        "r_cabo": (mr["cabo_call_rate"], mr["cabo_success_rate"]),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load("runs/cabo5_100pt_v1/best_heuristic.pt", map_location=device, weights_only=False)
    rl_ai = CaboActorBeliefNet.from_checkpoint(ckpt, device)
    hbot = HeuristicBot()

    t0 = time.time()
    print("=== 1. ABLATION OF NEW RULES 4 (Anti-Cabo) & 5 (Snipe 100->50) [1000 matches] ===", flush=True)
    for label, flags in [
        ("3-Rule Base          ", {"enable_anti_cabo": False, "enable_snipe_100": False}),
        ("+ Rule 4 (Anti-Cabo) ", {"enable_anti_cabo": True,  "enable_snipe_100": False}),
        ("+ Rule 4 + Rule 5    ", {"enable_anti_cabo": True,  "enable_snipe_100": True}),
    ]:
        r = eval_candidate(flags, hbot, rl_ai, num_matches=1000, seed=4242, device=device)
        print(
            f"{label} | vs4H WR={r['h_mwr']*100:5.2f}% Pen={r['h_pen']:.2f}/{r['h_opp_pen']:.2f} 100->50={r['h_rst']*100:4.1f}% | "
            f"vs4RL WR={r['r_mwr']*100:5.2f}% Pen={r['r_pen']:.2f}/{r['r_opp_pen']:.2f} 100->50={r['r_rst']*100:4.1f}%",
            flush=True,
        )

    print("\n=== 2. COORDINATE TUNING OF 5-RULE PairInfoBot [500 paired matches] ===", flush=True)
    best_params = {
        "cabo_sure_sum": 4.0,
        "cabo_mid_sum": 5.5,
        "cabo_lead_margin": 6.5,
        "pair_form_bonus": 3.5,
        "pair_max_val": 9.0,
        "unk_info_bonus": 2.0,
        "endgame_deck": 11.0,
        "anti_cabo_bonus": 3.5,
        "snipe_trigger_max_cum": 82.0,
        "snipe_trail_gap": 6.0,
        "enable_anti_cabo": True,
        "enable_snipe_100": True,
    }
    best_res = eval_candidate(best_params, hbot, rl_ai, num_matches=500, seed=5555, device=device)
    print(
        f"[START] obj={best_res['obj']:.4f} | "
        f"vs4H WR={best_res['h_mwr']*100:5.2f}% Pen={best_res['h_pen']:.2f}/{best_res['h_opp_pen']:.2f} 100->50={best_res['h_rst']*100:4.1f}% | "
        f"vs4RL WR={best_res['r_mwr']*100:5.2f}% Pen={best_res['r_pen']:.2f}/{best_res['r_opp_pen']:.2f} 100->50={best_res['r_rst']*100:4.1f}%",
        flush=True,
    )

    for key, cand_vals in SEARCH_SPACE.items():
        cur = best_params[key]
        for v in cand_vals:
            if v == cur:
                continue
            trial = dict(best_params)
            trial[key] = v
            res = eval_candidate(trial, hbot, rl_ai, num_matches=500, seed=5555, device=device)
            if res["obj"] > best_res["obj"] + 0.002:
                best_params = trial
                best_res = res
                print(
                    f"  [IMPROVED {key}={v}] obj={res['obj']:.4f} | "
                    f"vs4H WR={res['h_mwr']*100:5.2f}% Pen={res['h_pen']:.2f}/{res['h_opp_pen']:.2f} 100->50={res['h_rst']*100:4.1f}% | "
                    f"vs4RL WR={res['r_mwr']*100:5.2f}% Pen={res['r_pen']:.2f}/{res['r_opp_pen']:.2f} 100->50={res['r_rst']*100:4.1f}% "
                    f"({time.time()-t0:.0f}s)",
                    flush=True,
                )

    out_path = Path("runs/pairbot_best_params.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"params": best_params, "tuning_res": best_res}, f, indent=2)

    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved to {out_path}")
    print(json.dumps(best_params, indent=2), flush=True)


if __name__ == "__main__":
    main()
