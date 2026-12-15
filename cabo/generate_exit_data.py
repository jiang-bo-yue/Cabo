"""GPU Expert Iteration (ExIt / AlphaZero) Dataset Generator using ISMCTS v2 Teacher.

Runs `champion_v6 + ISMCTS v2` (exact terminal endgame + Bayesian particle filter + 2-step joint
tree expansion) across:
  - 55% Standard 100-Pt 5-Player Matches (against diverse v6/v5/v4 opponents)
  - 45% Desperate `100->50` Endgame Scenarios (e.g., me=50..78 vs leader=32..54 vs danger=90..99)

For every non-trivial searched decision, saves:
  - obs [N, 1644] (fp16)
  - mask [N, 43] (bool)
  - target_probs [N, 43] (fp16) — Boltzmann-calibrated ISMCTS v2 soft policy target
  - q_best [N] (fp32) — exact search root Q value
  - belief_targets [N, 30] (int8) — ground-truth card ranks (0..13, or -1 if empty)
  - weights [N] (fp32) — upweighted (2.5x) on states where ISMCTS v2 overrides raw v6 or picks BLOAT/CABO!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cabo.model import CaboActorBeliefNet, CaboMatchBoundaryCritic, CaboOracleCritic
from cabo.ref_env import CaboRefEnv
from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_CABO,
    ACT_DRAW_DISCARD,
    ACT_MULTI_MATCH,
    ACT_STACK_SLOT_BASE,
    ACT_STACK_SLOT_END,
    DECK_SIZE,
    NUM_ACTIONS,
    NUM_PLAYERS,
    OBS_DIM,
    NUM_SLOTS_TOTAL,
    PHASE_RESOLVE_DRAWN,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
)
from cabo.search import BeliefLookaheadAgent


def get_ref_belief_targets(env: CaboRefEnv, p: int) -> np.ndarray:
    """Return ground-truth [30] card ranks in relative player order (matches CaboVecEnv.get_belief_targets)."""
    out = np.full(NUM_SLOTS_TOTAL, -1, dtype=np.int8)
    for rel in range(NUM_PLAYERS):
        ap = (p + rel) % NUM_PLAYERS
        for s in range(6):
            v = int(env.hands[ap, s])
            if v >= 0:
                out[rel * 6 + s] = v
    return out


def sample_desperate_scoreboard(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate a wide-spread critical 100->50 endgame scoreboard with Seat 0 trailing and reset available."""
    cum = rng.integers(50, 82, size=NUM_PLAYERS).astype(np.int64)
    perm = rng.permutation(np.arange(1, NUM_PLAYERS))
    danger_p = int(perm[0])
    leader_p = int(perm[1])
    cum[danger_p] = int(rng.integers(90, 100))
    cum[leader_p] = int(rng.integers(32, 54))
    # Seat 0 specifically spans 52..84 (heavy emphasis on 55..74 where bloat-to-100 shines!)
    if rng.random() < 0.70:
        cum[0] = int(rng.integers(54, 76))
    else:
        cum[0] = int(rng.integers(76, 90))
    rst = (rng.random(NUM_PLAYERS) < 0.10)
    rst[0] = False
    return cum, rst


def build_exit_target_probs(
    cands: list[int],
    q_means: list[float],
    prior_probs: list[float],
    tau: float = 0.08,
    prior_w: float = 0.02,
) -> np.ndarray:
    """Convert ISMCTS v2 candidate Q-values into a sharp, calibrated 43-action probability target."""
    q_arr = np.array(q_means, dtype=np.float64)
    p_arr = np.clip(np.array(prior_probs, dtype=np.float64), 1e-8, 1.0)
    scores = q_arr + prior_w * np.maximum(np.log(p_arr), -3.2)
    z = (scores - scores.max()) / max(tau, 1e-4)
    e = np.exp(np.clip(z, -40.0, 0.0))
    probs_c = e / max(float(e.sum()), 1e-12)
    out = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for a, pr in zip(cands, probs_c):
        out[int(a)] = float(pr)
    return out


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description="Generate ExIt ISMCTS v2 Search Teacher Dataset")
    p.add_argument("--v6-ckpt", type=str, default="runs/cabo5_100pt_v6/champion_v6.pt")
    p.add_argument("--v5-ckpt", type=str, default="runs/cabo5_100pt_v5/champion_v5.pt")
    p.add_argument("--v4-ckpt", type=str, default="runs/cabo5_100pt_v4/champion_v4.pt")
    p.add_argument("--out-path", type=str, default="runs/cabo5_100pt_v7/exit_dataset.pt")
    p.add_argument("--target-samples", type=int, default=8000)
    p.add_argument("--max-minutes", type=float, default=16.0)
    p.add_argument("--num-worlds", type=int, default=48)
    p.add_argument("--desp-frac", type=float, default=0.45)
    p.add_argument("--tau-exit", type=float, default=0.08)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=707)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    ck6 = torch.load(args.v6_ckpt, map_location=device, weights_only=False)
    a6 = CaboActorBeliefNet.from_checkpoint(ck6, device)
    c6 = CaboOracleCritic.from_checkpoint(ck6, device)
    mc6 = CaboMatchBoundaryCritic(hidden_dim=ck6.get("match_critic_hidden", 128)).to(device)
    mc6.load_state_dict(ck6["match_critic"])
    mc6.eval()

    a5 = CaboActorBeliefNet.from_checkpoint(torch.load(args.v5_ckpt, map_location=device, weights_only=False), device)
    a4 = CaboActorBeliefNet.from_checkpoint(torch.load(args.v4_ckpt, map_location=device, weights_only=False), device)
    opp_models = [a6, a5, a4]

    teacher = BeliefLookaheadAgent(
        a6, c6, mc6,
        device=device,
        num_worlds=args.num_worlds,
        top_k_actions=6,
        rollout_orbits=1,
        max_plies=22,
        prior_weight=0.02,
        opponent_temp=0.25,
        skip_conf_thresh=0.975,
        use_terminal_endgame=True,
        use_particle_filter=False,
        use_two_step_expansion=True,
        seed=args.seed + 11,
    )

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    N_max = args.target_samples
    buf_obs = np.empty((N_max, OBS_DIM), dtype=np.float16)
    buf_mask = np.empty((N_max, NUM_ACTIONS), dtype=bool)
    buf_tprobs = np.empty((N_max, NUM_ACTIONS), dtype=np.float16)
    buf_qbest = np.empty((N_max,), dtype=np.float32)
    buf_bel = np.empty((N_max, NUM_SLOTS_TOTAL), dtype=np.int8)
    buf_w = np.empty((N_max,), dtype=np.float32)
    buf_desp = np.empty((N_max,), dtype=bool)

    cnt = 0
    overrides = 0
    bloat2_picks = 0
    bloat3_picks = 0
    cabo_picks = 0
    disc_picks = 0
    ep = 0
    t0 = time.time()
    max_sec = args.max_minutes * 60.0

    print(
        f"[ExIt ISMCTS v2 Generator] target={N_max} samples, max_min={args.max_minutes:.1f}, "
        f"worlds={args.num_worlds}, desp_frac={args.desp_frac:.2f}",
        flush=True,
    )

    while cnt < N_max and (time.time() - t0) < max_sec:
        ep += 1
        is_desp_ep = bool(rng.random() < args.desp_frac)
        env = CaboRefEnv(seed=int(rng.integers(0, 10_000_000)), allow_blind_multi=False)
        env.reset_match(start_player=int(rng.integers(0, NUM_PLAYERS)))
        if is_desp_ep:
            cum, rst = sample_desperate_scoreboard(rng)
            env.cum_scores[:] = cum
            env.reset_used[:] = rst
            env.round_num = int(rng.integers(5, 9))
            env.match_score_sum[:] = cum
        elif rng.random() < 0.35:
            # Realistic late-game start
            base = int(rng.integers(45, 78))
            sim_cum = np.clip(base + rng.integers(-14, 18, size=NUM_PLAYERS), 15, 96).astype(np.int64)
            env.cum_scores[:] = sim_cum
            env.reset_used[:] = rng.random(NUM_PLAYERS) < 0.15
            env.round_num = int(rng.integers(3, 8))
            env.match_score_sum[:] = sim_cum

        # Diverse opponent mix for seats 1..4
        seat_opps = [opp_models[int(rng.choice([0, 0, 1, 1, 2]))] for _ in range(NUM_PLAYERS)]
        max_rounds_ep = 2 if is_desp_ep else 8
        rd_played = 0

        while not env.match_done and rd_played < max_rounds_ep and cnt < N_max and (time.time() - t0) < max_sec:
            while not env.done and cnt < N_max and (time.time() - t0) < max_sec:
                p_cur = env.current_player
                mask_np = env.legal_action_mask()
                if p_cur == 0:
                    # Evaluate with ISMCTS v2 teacher!
                    obs_np = env.get_obs(0)
                    act, info = teacher.select_action(env)
                    if info.get("method") == "belief_ismcts":
                        cands = info["candidates"]
                        q_means = info["q_means"]
                        p_probs = info["prior_probs"]
                        tprobs = build_exit_target_probs(cands, q_means, p_probs, tau=args.tau_exit, prior_w=0.02)

                        raw_best = cands[int(np.argmax(p_probs))]
                        is_ov = (act != raw_best)
                        is_bloat = act in (ACT_BLOAT_2, ACT_BLOAT_3)
                        is_cabo = (act == ACT_CABO)

                        # Upweight states where ISMCTS v2 discovered a better action than v6 raw!
                        w_s = 1.0
                        if is_ov:
                            w_s = 2.4
                            overrides += 1
                        if is_bloat:
                            w_s = max(w_s, 3.5)
                            if act == ACT_BLOAT_2:
                                bloat2_picks += 1
                            else:
                                bloat3_picks += 1
                        if is_cabo:
                            cabo_picks += 1
                            if is_desp_ep:
                                w_s = max(w_s, 2.5)
                        if act == ACT_DRAW_DISCARD:
                            disc_picks += 1

                        mask_clean = mask_np.copy()
                        mask_clean[ACT_MULTI_MATCH] = False
                        buf_obs[cnt] = obs_np.astype(np.float16)
                        buf_mask[cnt] = mask_clean
                        buf_tprobs[cnt] = tprobs.astype(np.float16)
                        buf_qbest[cnt] = float(max(q_means))
                        buf_bel[cnt] = get_ref_belief_targets(env, 0)
                        buf_w[cnt] = w_s
                        buf_desp[cnt] = is_desp_ep
                        cnt += 1

                        if cnt % 500 == 0 or cnt == N_max:
                            el = time.time() - t0
                            rate = cnt / max(el, 1e-6)
                            print(
                                f"  [ExIt] {cnt:5d}/{N_max} ({rate:5.1f} samp/s, {el/60:4.1f}m) | "
                                f"overrides={overrides} ({overrides/cnt*100:4.1f}%) | "
                                f"bloat2={bloat2_picks} bloat3={bloat3_picks} cabo={cabo_picks} disc={disc_picks}",
                                flush=True,
                            )
                    env.step(act)
                else:
                    # Fast neural opponent move
                    obs_t = torch.from_numpy(env.get_obs(p_cur)).unsqueeze(0).to(device)
                    m_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)
                    a_t, _ = seat_opps[p_cur].act(obs_t, m_t, deterministic=False, temperature=0.25)
                    env.step(int(a_t.item()))

            rd_played += 1
            if not env.match_done:
                env.start_round()

    payload = {
        "obs": torch.from_numpy(buf_obs[:cnt]),
        "mask": torch.from_numpy(buf_mask[:cnt]),
        "target_probs": torch.from_numpy(buf_tprobs[:cnt]),
        "q_best": torch.from_numpy(buf_qbest[:cnt]),
        "belief": torch.from_numpy(buf_bel[:cnt]),
        "weights": torch.from_numpy(buf_w[:cnt]),
        "is_desp": torch.from_numpy(buf_desp[:cnt]),
        "meta": {
            "count": cnt,
            "episodes": ep,
            "overrides": overrides,
            "bloat2_picks": bloat2_picks,
            "bloat3_picks": bloat3_picks,
            "cabo_picks": cabo_picks,
            "disc_picks": disc_picks,
            "elapsed_s": round(time.time() - t0, 1),
        },
    }
    torch.save(payload, out_path)
    print(
        f"[ExIt Dataset Saved] {cnt} samples -> {out_path} in {(time.time()-t0)/60:.1f}m "
        f"(overrides={overrides}, b2={bloat2_picks}, b3={bloat3_picks})",
        flush=True,
    )


if __name__ == "__main__":
    main()
