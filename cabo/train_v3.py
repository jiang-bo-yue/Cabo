"""GPU-vectorized Grandmaster v3 Trainer for 5-Player 100-Point Cabo.

Upgrades over v2:
- 1260-dim v3 observation:
  * 24-step public event history (~4.5-5 full 5-player orbits) encoded by a History Transformer
  * Explicit per-opponent 100->50 snipe threat & match-ending alerts for ALL 4 opponents
  * Cross-round in-match opponent modeling (Cabo rate, Cabo fail rate, avg score, discard rate)
- 1.85M Actor (d_slot=96, d_model=384, 3 Slot-Attention layers, 1 History Transformer layer, 3 ResBlocks)
  + 2.48M Oracle Critic (hidden=512, 3 ResBlocks)
- Stage 0 Soft KL Distillation Warmstart from `v2_champion` + `PairInfoBot` + `PureCardBot`
- Phase A (U001-U080): 40% 5-seat Self-Play + 25% v2/Hybrid + 25% Mixed-Combo + 10% PFSP Bench
- Phase B (U081-U260): 60% 5-seat R-NaD Nash Self-Play + 15% Anchored Pool (v2+Exploiter+v3)
  + 15% Mixed-Combo + 10% PFSP Bench
- Fast eval every 40 updates across 10 tables (including head-to-head vs 4x v2_champion!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cabo.bots import BaseBot, make_benchmark_suite
from cabo.eval import evaluate_match_policy, evaluate_mixed_match_table
from cabo.model import CaboActorBeliefNet, CaboMatchBoundaryCritic, CaboOracleCritic
from cabo.rules import (
    ACT_STACK_SLOT_BASE,
    MATCH_STATE_DIM,
    NUM_ACTIONS,
    NUM_PLAYERS,
    NUM_SLOTS_TOTAL,
    OBS_DIM,
    ORACLE_DIM,
)
from cabo.train import BenchmarkLeague, OpponentPool, compute_match_rewards, compute_round_rewards
from cabo.train_v25 import alloc_buffers, compute_gae_exact, ppo_update_step
from cabo.vec_env import CaboVecEnv


def run_v3_distillation_warmstart(
    actor: CaboActorBeliefNet,
    critic: CaboOracleCritic,
    match_critic: CaboMatchBoundaryCritic,
    v2_teacher: CaboActorBeliefNet,
    suite: dict[str, BaseBot],
    env: CaboVecEnv,
    iters: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """Soft KL distillation from v2_champion + hard BC from PairInfo/PureCard + Belief/Critic warmstart."""
    if iters <= 0:
        return
    t0 = time.time()
    opt_a = torch.optim.AdamW(actor.parameters(), lr=8e-4, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=1e-3, weight_decay=1e-4)

    B = env.num_envs
    T = 64
    buf_obs = torch.zeros((T, B, OBS_DIM), dtype=torch.float16, device=device)
    buf_ora = torch.zeros((T, B, ORACLE_DIM), dtype=torch.float16, device=device)
    buf_mask = torch.zeros((T, B, NUM_ACTIONS), dtype=torch.bool, device=device)
    buf_act = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_tprobs = torch.zeros((T, B, NUM_ACTIONS), dtype=torch.float16, device=device)
    buf_use_soft = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_bel = torch.full((T, B, NUM_SLOTS_TOTAL), -100, dtype=torch.int8, device=device)
    buf_player = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_rdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_mdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_rrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_mrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_bfeats = torch.zeros((T, B, NUM_PLAYERS, MATCH_STATE_DIM), dtype=torch.float16, device=device)

    use_amp = device.type == "cuda"
    print(f"[v3 Warmstart] Running {iters} soft-distill+BC+Belief+Critic iters (v2_champ + PairInfo + PureCard)...", flush=True)

    # Schedule: 60% v2_champion (soft KL), 20% PairInfoBot, 20% PureCardBot
    modes = ["v2", "v2", "pair_info", "v2", "pure_card"]

    for it in range(1, iters + 1):
        mode = modes[(it - 1) % len(modes)]
        with torch.no_grad():
            for t in range(T):
                mask = env.legal_action_mask()
                obs = env.get_obs()
                buf_obs[t] = obs.half()
                buf_ora[t] = env.get_oracle().half()
                buf_mask[t] = mask
                buf_bel[t] = env.get_belief_targets().to(torch.int8)
                buf_player[t] = env.current_player

                if mode == "v2":
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        t_logits, _, _ = v2_teacher(obs, return_belief=False)
                    t_ml = v2_teacher.masked_logits(t_logits.float(), mask)
                    t_probs = F.softmax(t_ml, dim=-1)
                    act = torch.multinomial(t_probs, 1).squeeze(-1)
                    buf_tprobs[t] = t_probs.half()
                    buf_use_soft[t] = True
                else:
                    act = suite[mode].act(env, mask)
                    buf_use_soft[t] = False
                buf_act[t] = act

                rd = env.step(act)
                buf_rdone[t] = rd
                buf_mdone[t].zero_()
                buf_rrew[t].zero_()
                buf_mrew[t].zero_()
                if rd.any():
                    ri = torch.nonzero(rd, as_tuple=False).squeeze(-1)
                    buf_rrew[t, ri] = compute_round_rewards(env, ri)
                    md = rd & env.match_done
                    buf_mdone[t] = md
                    if md.any():
                        mi = torch.nonzero(md, as_tuple=False).squeeze(-1)
                        buf_mrew[t, mi] = compute_match_rewards(env, mi)
                        env.reset_match(env_mask=md, random_start_player=True, late_game_prob=0.35)
                    ct = rd & (~env.match_done)
                    if ct.any():
                        ci = torch.nonzero(ct, as_tuple=False).squeeze(-1)
                        buf_bfeats[t, ci] = env.get_match_state_feats(ci).half()
                        env.start_round(env_mask=ct)

            ret = torch.zeros((T, B), dtype=torch.float32, device=device)
            has_term = torch.zeros((B, NUM_PLAYERS), dtype=torch.bool, device=device)
            running_r = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
            valid_ret = torch.zeros((T, B), dtype=torch.bool, device=device)
            ar = env.arange_B
            mc_x_list, mc_y_list = [], []
            for t in range(T - 1, -1, -1):
                md_t = buf_rdone[t] & buf_mdone[t]
                if md_t.any():
                    running_r[md_t] = buf_rrew[t, md_t] + buf_mrew[t, md_t]
                    has_term[md_t] = True
                cr_t = buf_rdone[t] & (~buf_mdone[t])
                if cr_t.any():
                    ch = cr_t & has_term.all(dim=-1)
                    if ch.any():
                        ci = torch.nonzero(ch, as_tuple=False).squeeze(-1)
                        mc_x_list.append(buf_bfeats[t, ci].float().reshape(-1, MATCH_STATE_DIM))
                        mc_y_list.append(running_r[ci].reshape(-1))
                    running_r[cr_t] = buf_rrew[t, cr_t] + 0.92 * running_r[cr_t]
                    has_term[cr_t] = True
                p_t = buf_player[t]
                ret[t] = running_r[ar, p_t]
                valid_ret[t] = has_term[ar, p_t]
                running_r[ar, p_t] *= 0.995

        if mc_x_list:
            match_critic.train()
            mcx = torch.cat(mc_x_list, dim=0)
            mcy = torch.cat(mc_y_list, dim=0)
            for _ in range(3):
                loss_mc = F.smooth_l1_loss(match_critic(mcx), mcy)
                opt_mc.zero_grad(set_to_none=True)
                loss_mc.backward()
                nn.utils.clip_grad_norm_(match_critic.parameters(), 1.0)
                opt_mc.step()

        f_obs = buf_obs.reshape(-1, OBS_DIM)
        f_ora = buf_ora.reshape(-1, ORACLE_DIM)
        f_mask = buf_mask.reshape(-1, NUM_ACTIONS)
        f_act = buf_act.reshape(-1)
        f_tp = buf_tprobs.reshape(-1, NUM_ACTIONS)
        f_soft = buf_use_soft.reshape(-1)
        f_bel = buf_bel.reshape(-1, NUM_SLOTS_TOTAL)
        f_ret = ret.reshape(-1)
        f_vr = valid_ret.reshape(-1)

        N = f_act.shape[0]
        perm = torch.randperm(N, device=device)
        actor.train()
        critic.train()
        mb_sz = 2048
        p_losses, b_losses, v_losses, ents = [], [], [], []
        for s in range(0, N, mb_sz):
            idx = perm[s : s + mb_sz]
            if idx.numel() < 128:
                continue
            mo = f_obs[idx].float()
            mr = f_ora[idx].float()
            mm = f_mask[idx]
            ma = f_act[idx]
            mtp = f_tp[idx].float()
            msoft = f_soft[idx]
            mbel = f_bel[idx].long()
            mret = f_ret[idx]
            mvr = f_vr[idx]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, lv, bel = actor(mo, return_belief=True)
                ov = critic(mo, mr)

            ml = actor.masked_logits(logits.float(), mm)
            lp = F.log_softmax(ml, dim=-1)
            pr = lp.exp()
            ent = -(pr * lp.clamp(min=-30.0)).sum(dim=-1).mean()

            # Soft cross-entropy for v2 teacher, hard cross-entropy for rule bots
            soft_ce = -(mtp * lp.clamp(min=-30.0)).sum(dim=-1)
            hard_ce = F.cross_entropy(ml, ma, reduction="none")
            pol_loss = torch.where(msoft, soft_ce, hard_ce).mean()
            bel_loss = F.cross_entropy(bel.float().reshape(-1, 14), mbel.reshape(-1), ignore_index=-100)
            lv_loss = F.smooth_l1_loss(lv.float()[mvr], mret[mvr]) if mvr.any() else torch.tensor(0.0, device=device)
            a_loss = pol_loss - 0.04 * ent + 0.12 * bel_loss + 0.10 * lv_loss

            opt_a.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_a.step()

            if mvr.any():
                v_loss = F.smooth_l1_loss(ov.float()[mvr], mret[mvr])
                opt_c.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
                v_losses.append(float(v_loss.item()))

            p_losses.append(float(pol_loss.item()))
            b_losses.append(float(bel_loss.item()))
            ents.append(float(ent.item()))

        if it % 3 == 0 or it == iters:
            print(
                f"  [Distill {it:02d}/{iters} ({mode:9s})] pol={np.mean(p_losses):.3f} "
                f"ent={np.mean(ents):.3f} bel_nll={np.mean(b_losses):.3f} vf={np.mean(v_losses):.3f}",
                flush=True,
            )

    ev_v2 = evaluate_match_policy(actor, v2_teacher, num_matches=400, device=device, deterministic=True, seed=111)
    ev_pi = evaluate_match_policy(actor, suite["pair_info"], num_matches=400, device=device, deterministic=True, seed=222, eval_belief=True)
    print(
        f"[v3 Warmstart Done in {time.time()-t0:.1f}s] vs4v2={ev_v2['match_win_rate']*100:.2f}% "
        f"| vs4PairInfo={ev_pi['match_win_rate']*100:.2f}% (100->50={ev_pi['reset_100_rate']*100:.1f}%, "
        f"Bel={ev_pi.get('belief_top1_acc', 0.0)*100:.1f}%)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train Grandmaster v3 5-Player 100-Pt Cabo RL AI")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v3")
    p.add_argument("--v2-ckpt", type=str, default="runs/cabo5_100pt_v2/champion.pt")
    p.add_argument("--exp-ckpt", type=str, default="runs/cabo5_100pt_v25/exploiter.pt")
    p.add_argument("--distill-iters", type=int, default=15)
    p.add_argument("--total-updates", type=int, default=280)
    p.add_argument("--phase-a-updates", type=int, default=80)
    p.add_argument("--phase-b1-updates", type=int, default=160)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--ent-start", type=float, default=0.016)
    p.add_argument("--ent-end", type=float, default=0.0025)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--eval-interval", type=int, default=30)
    p.add_argument("--eval-matches", type=int, default=600)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=303)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    run_dir = Path("runs") / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen v2_champion (and v2.5 exploiter if present)
    v2_ckpt = torch.load(args.v2_ckpt, map_location=device, weights_only=False)
    v2_teacher = CaboActorBeliefNet.from_checkpoint(v2_ckpt, device)
    for par in v2_teacher.parameters():
        par.requires_grad_(False)

    exp_model: CaboActorBeliefNet | None = None
    if Path(args.exp_ckpt).exists():
        exp_model = CaboActorBeliefNet.from_checkpoint(
            torch.load(args.exp_ckpt, map_location=device, weights_only=False), device
        )
        for par in exp_model.parameters():
            par.requires_grad_(False)

    # Build v3 1.85M Actor + 2.48M Oracle Critic + 128 Match Boundary Critic
    model_cfg = dict(
        d_slot=96,
        d_model=384,
        n_slot_layers=3,
        n_heads=4,
        d_hist=96,
        n_hist_layers=1,
        n_trunk_blocks=3,
        head_hidden=192,
        enable_atomic_stack=True,
        obs_version="v3_1260",
    )
    actor = CaboActorBeliefNet(**model_cfg).to(device)
    critic = CaboOracleCritic(hidden_dim=512, obs_version="v3_1260").to(device)
    match_critic = CaboMatchBoundaryCritic(hidden_dim=128).to(device)

    a_params = sum(x.numel() for x in actor.parameters()) / 1e6
    c_params = sum(x.numel() for x in critic.parameters()) / 1e6
    print(
        f"[CaboRL v3 Grandmaster (1260-dim, 24-hist, OppSnipe+InMatchModel)] "
        f"device={device} actor={a_params:.2f}M critic={c_params:.2f}M "
        f"B={args.num_envs} T={args.rollout_steps} updates={args.total_updates}",
        flush=True,
    )

    suite = make_benchmark_suite()
    league = BenchmarkLeague(suite)
    env = CaboVecEnv(num_envs=args.num_envs, device=device, seed=args.seed, allow_blind_multi=False)
    env.reset_match(random_start_player=True, late_game_prob=0.35)

    start_update = 1
    best_score = -1.0
    total_env_steps = 0
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(r_ckpt["actor"])
        critic.load_state_dict(r_ckpt["critic"])
        if "match_critic" in r_ckpt:
            match_critic.load_state_dict(r_ckpt["match_critic"])
        start_update = int(r_ckpt.get("update", 0)) + 1
        total_env_steps = int(r_ckpt.get("total_env_steps", 0))
        if "eval_v3" in r_ckpt and "v3_score" in r_ckpt["eval_v3"]:
            best_score = float(r_ckpt["eval_v3"]["v3_score"])
        print(
            f"[v3 Resume] Loaded {args.resume} -> start_update={start_update}, "
            f"steps={total_env_steps/1e6:.2f}M, best_score={best_score*100:.2f}%",
            flush=True,
        )
        env.reset_match(random_start_player=True, late_game_prob=0.45)
    else:
        # Stage 0: Soft distillation warmstart from v2_champion + PairInfo + PureCard
        run_v3_distillation_warmstart(
            actor, critic, match_critic, v2_teacher, suite, env, args.distill_iters, device, amp_dtype
        )
        env.reset_match(random_start_player=True, late_game_prob=0.35)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    opt_a = torch.optim.AdamW(actor.parameters(), lr=2.0e-4, eps=1e-5, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=4.0e-4, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=1.0e-3, eps=1e-5, weight_decay=1e-4)

    pool = OpponentPool(max_size=12, model_cfg=model_cfg, device=device)
    ref_actor: CaboActorBeliefNet | None = None
    if start_update > args.phase_a_updates:
        pool.add_snapshot(actor, start_update - 1)
        ref_actor = copy.deepcopy(actor).eval()
        for p_ref in ref_actor.parameters():
            p_ref.requires_grad_(False)

    eval_bench_names = ["pair_info", "pure_card", "snipe_hunter", "rush_cabo", "safe_cabo", "heuristic"]
    eval_mixed_tables: dict[str, list[BaseBot | CaboActorBeliefNet]] = {
        "mix_top4": [suite["pair_info"], suite["snipe_hunter"], suite["disruptor"], suite["pair_shark"]],
        "mix_tempo": [suite["pure_card"], suite["rush_cabo"], suite["safe_cabo"], suite["snipe_hunter"]],
        "mix_hybrid": [suite["pair_info"], suite["pure_card"], suite["rush_cabo"], v2_teacher],
    }

    B, T = args.num_envs, args.rollout_steps
    buffers = alloc_buffers(T, B, device)
    rng = np.random.default_rng(args.seed + 77)
    metrics_path = run_dir / "metrics_v3.jsonl"
    t_start = time.time()

    for u in range(start_update, args.total_updates + 1):
        tu = time.time()
        frac = (u - start_update) / max(1, args.total_updates - start_update)
        lr_s = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_a.param_groups[0]["lr"] = 2.0e-4 * lr_s
        opt_c.param_groups[0]["lr"] = 4.0e-4 * lr_s
        ent_c = args.ent_start + (args.ent_end - args.ent_start) * frac
        in_phase_b = u > args.phase_a_updates
        in_phase_b2 = u > args.phase_b1_updates
        late_prob = 0.45 if (in_phase_b and not in_phase_b2) else 0.35

        if in_phase_b and (ref_actor is None or (u - args.phase_a_updates) % 20 == 1):
            ref_actor = copy.deepcopy(actor).eval()
            for p_ref in ref_actor.parameters():
                p_ref.requires_grad_(False)

        # Sample opponents for this rollout
        mix_idx = league.sample_four(rng)
        b1_idx = mix_idx[0]
        bot1 = league.bots[b1_idx]
        mix_agents: list[BaseBot | CaboActorBeliefNet] = [league.bots[i] for i in mix_idx]
        # Frequently mix v2_teacher or pool snapshot into Seat 4 of mixed tables
        pfsp_idx = -1
        pfsp_model: CaboActorBeliefNet | None = None
        if in_phase_b and len(pool) > 0:
            pfsp_idx, pfsp_model = pool.sample_opponent(rng)

        if in_phase_b2 and pfsp_model is not None and rng.random() < 0.45:
            mix_agents[3] = pfsp_model
        elif rng.random() < 0.50:
            mix_agents[3] = v2_teacher

        # Choose RL anchor opponent for the RL-anchor table (v2_teacher, exploiter, or historical v3 pool)
        rl_opp_tag = "v2"
        rl_opp_model = v2_teacher
        if in_phase_b2:
            r_pick = rng.random()
            if pfsp_model is not None and r_pick < 0.50:
                rl_opp_model = pfsp_model
                rl_opp_tag = "pool"
            elif exp_model is not None and r_pick < 0.72:
                rl_opp_model = exp_model
                rl_opp_tag = "exp"
        elif in_phase_b:
            r_pick = rng.random()
            if pfsp_model is not None and r_pick < 0.25:
                rl_opp_model = pfsp_model
                rl_opp_tag = "pool"
            elif exp_model is not None and r_pick < 0.45:
                rl_opp_model = exp_model
                rl_opp_tag = "exp"

        # Table allocation (B=2048):
        # Phase A  (U001-U080): 35% SP, 25% v2,          25% Mixed, 15% PFSP Bench
        # Phase B1 (U081-U160): 30% SP, 25% v2/Exp/Pool, 30% Mixed, 15% PFSP Bench (100->50 unlock + high-pressure league!)
        # Phase B2 (U161-U280): 45% SP, 20% Pool/v2/Exp, 25% Mixed, 10% PFSP Bench (R-NaD Nash refinement!)
        table_modes = torch.zeros(B, dtype=torch.long, device=device)
        if not in_phase_b:
            n0, n1, n2 = int(B * 0.35), int(B * 0.25), int(B * 0.25)
        elif not in_phase_b2:
            n0, n1, n2 = int(B * 0.30), int(B * 0.25), int(B * 0.30)
        else:
            n0, n1, n2 = int(B * 0.45), int(B * 0.20), int(B * 0.25)
        table_modes[n0 : n0 + n1] = 1
        table_modes[n0 + n1 : n0 + n1 + n2] = 2
        table_modes[n0 + n1 + n2 :] = 3

        is_sp = table_modes == 0
        is_rl = table_modes == 1
        is_mx = table_modes == 2
        is_b1 = table_modes == 3

        actor.eval()
        critic.eval()
        match_critic.eval()
        rl_done, rl_wins = 0, 0.0
        mx_done, mx_wins = 0, 0.0
        b1_done, b1_wins = 0, 0.0
        stacks_cnt = 0
        r100_cnt = 0

        with torch.no_grad():
            for t in range(T):
                cp = env.current_player
                mask = env.legal_action_mask()
                is_l = is_sp | (cp == 0)
                obs = env.get_obs()
                ora = env.get_oracle()

                buffers["obs"][t] = obs.half()
                buffers["oracle"][t] = ora.half()
                buffers["mask"][t] = mask
                buffers["belief"][t] = env.get_belief_targets().to(torch.int8)
                buffers["player"][t] = cp
                buffers["is_learner"][t] = is_l

                actions = torch.zeros(B, dtype=torch.long, device=device)
                logp = torch.zeros(B, dtype=torch.float32, device=device)
                val = torch.zeros(B, dtype=torch.float32, device=device)

                if is_l.any():
                    li = torch.nonzero(is_l, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg, _, _ = actor(obs[li], return_belief=False)
                        vl = critic(obs[li], ora[li])
                    ml = actor.masked_logits(lg.float(), mask[li])
                    al = torch.multinomial(F.softmax(ml, dim=-1), 1).squeeze(-1)
                    actions[li] = al
                    logp[li] = F.log_softmax(ml, dim=-1).gather(1, al.unsqueeze(1)).squeeze(1)
                    val[li] = vl.float()
                    stacks_cnt += int((al >= ACT_STACK_SLOT_BASE).sum().item())

                opp_rl = (~is_l) & is_rl
                if opp_rl.any():
                    ri = torch.nonzero(opp_rl, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg_r, _, _ = rl_opp_model(obs[ri], return_belief=False)
                    ml_r = rl_opp_model.masked_logits(lg_r.float(), mask[ri])
                    # Mix deterministic & mild stochastic opponents
                    a_det = ml_r.argmax(dim=-1)
                    a_sto = torch.multinomial(F.softmax(ml_r / 0.35, dim=-1), 1).squeeze(-1)
                    actions[ri] = torch.where((ri % 2) == 0, a_det, a_sto)

                opp_mx = (~is_l) & is_mx
                if opp_mx.any():
                    for seat_k in range(1, NUM_PLAYERS):
                        sel_s = opp_mx & (cp == seat_k)
                        if not sel_s.any():
                            continue
                        ma = mix_agents[seat_k - 1]
                        if isinstance(ma, CaboActorBeliefNet):
                            si = torch.nonzero(sel_s, as_tuple=False).squeeze(-1)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                                lg_m, _, _ = ma(obs[si], return_belief=False)
                            ml_m = ma.masked_logits(lg_m.float(), mask[si])
                            actions[si] = torch.multinomial(F.softmax(ml_m / 0.35, dim=-1), 1).squeeze(-1)
                        else:
                            actions = torch.where(sel_s, ma.act(env, mask), actions)

                opp_b1 = (~is_l) & is_b1
                if opp_b1.any():
                    actions = torch.where(opp_b1, bot1.act(env, mask), actions)

                buffers["act"][t] = actions
                buffers["logp"][t] = logp
                buffers["val"][t] = val

                rd = env.step(actions)
                buffers["rdone"][t] = rd
                buffers["mdone"][t].zero_()
                buffers["rrew"][t].zero_()
                buffers["mrew"][t].zero_()
                if rd.any():
                    r_idx = torch.nonzero(rd, as_tuple=False).squeeze(-1)
                    buffers["rrew"][t, r_idx] = compute_round_rewards(env, r_idx)
                    r100_cnt += int(env.last_hit_100[r_idx, 0].sum().item())
                    md = rd & env.match_done
                    buffers["mdone"][t] = md
                    if md.any():
                        mi = torch.nonzero(md, as_tuple=False).squeeze(-1)
                        buffers["mrew"][t, mi] = compute_match_rewards(env, mi)
                        m_rl = md & is_rl
                        if m_rl.any():
                            rl_done += int(m_rl.sum().item())
                            rl_wins += float(env.match_win_shares[m_rl, 0].sum().item())
                        m_mx = md & is_mx
                        if m_mx.any():
                            mx_done += int(m_mx.sum().item())
                            mx_wins += float(env.match_win_shares[m_mx, 0].sum().item())
                        m_b1 = md & is_b1
                        if m_b1.any():
                            b1_done += int(m_b1.sum().item())
                            b1_wins += float(env.match_win_shares[m_b1, 0].sum().item())
                        env.reset_match(env_mask=md, random_start_player=True, late_game_prob=late_prob)
                    ct = rd & (~env.match_done)
                    if ct.any():
                        ci = torch.nonzero(ct, as_tuple=False).squeeze(-1)
                        buffers["bfeats"][t, ci] = env.get_match_state_feats(ci).half()
                        env.start_round(env_mask=ct)

            mc_x, mc_y = compute_gae_exact(buffers, match_critic, 0.995, 0.92, 0.95, device)

        if rl_opp_tag == "pool" and pfsp_idx >= 0 and rl_done >= 10:
            pool.update_wr(pfsp_idx, rl_wins / rl_done)
        if b1_done >= 10:
            league.update_wr(b1_idx, b1_wins / b1_done, ema=0.25)

        total_env_steps += B * T
        rnad_coef = 0.010 if in_phase_b2 else (0.006 if in_phase_b else 0.0)
        stats = ppo_update_step(
            actor, critic, match_critic, ref_actor if in_phase_b else None,
            opt_a, opt_c, opt_mc, buffers, mc_x, mc_y,
            ent_coef=ent_c, rnad_kl_coef=rnad_coef,
            ppo_epochs=3, minibatch_size=args.minibatch_size, clip_eps=0.2,
            belief_coef=0.07, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )

        if u == args.phase_a_updates or (in_phase_b and (u - args.phase_a_updates) % 20 == 0):
            pool.add_snapshot(actor, u)
            torch.save({"update": u, "model_cfg": model_cfg, "actor": actor.state_dict()}, run_dir / f"pool_u{u:04d}.pt")

        sps = (B * T) / max(time.time() - tu, 1e-6)
        phase_name = "B2_NASH" if in_phase_b2 else ("B1_MAST" if in_phase_b else "A_LEAGUE")
        row = {
            "update": u,
            "phase": phase_name,
            "total_env_steps": total_env_steps,
            "samples": stats["N"],
            "sps": round(sps, 1),
            "stacks": stacks_cnt,
            "r100": r100_cnt,
            "vf_loss": round(stats["vf_loss"], 4),
            "mc_loss": round(stats["mc_loss"], 4),
            "entropy": round(stats["entropy"], 4),
            "approx_kl": round(stats["approx_kl"], 4),
            "rnad_kl": round(stats["rnad_kl"], 4),
            "elapsed_s": round(time.time() - t_start, 1),
        }

        if (u - start_update + 1) % args.eval_interval == 0 or u == args.total_updates:
            ev_v2 = evaluate_match_policy(actor, v2_teacher, num_matches=args.eval_matches, device=device, deterministic=True, seed=9100)
            w_v2 = ev_v2["match_win_rate"]
            row["wr_v2"] = round(w_v2, 4)
            row["pen_v2"] = round(ev_v2["avg_round_score"], 2)
            row["opp_pen_v2"] = round(ev_v2["opp_avg_round_score"], 2)

            b_wrs = []
            b_summary = []
            bel_acc = 0.0
            rst_pi = 0.0
            for idx_b, bn in enumerate(eval_bench_names):
                mb = evaluate_match_policy(
                    actor, suite[bn], num_matches=args.eval_matches, device=device, deterministic=True,
                    seed=9200 + idx_b * 19, eval_belief=(bn == "pair_info")
                )
                w = mb["match_win_rate"]
                b_wrs.append(w)
                row[f"wr_{bn}"] = round(w, 4)
                # Update league tracker for PFSP
                if bn in league.names:
                    league.update_wr(league.names.index(bn), w, ema=0.6)
                if bn == "pair_info":
                    bel_acc = mb.get("belief_top1_acc", 0.0)
                    rst_pi = mb["reset_100_rate"]
                b_summary.append(f"{bn[:4]}={w*100:4.1f}%")

            m_wrs = []
            m_summary = []
            for j_m, (mn, mopps) in enumerate(eval_mixed_tables.items()):
                mm = evaluate_mixed_match_table(actor, mopps, num_matches=args.eval_matches, device=device, deterministic=True, seed=9400 + j_m * 23)
                w = mm["match_win_rate"]
                m_wrs.append(w)
                row[f"wr_{mn}"] = round(w, 4)
                m_summary.append(f"{mn[4:]}={w*100:4.1f}%")

            all_eval_wrs = [w_v2] + b_wrs + m_wrs
            min_wr = float(min(all_eval_wrs))
            avg_b = float(np.mean(b_wrs))
            avg_m = float(np.mean(m_wrs))
            v3_score = 0.30 * w_v2 + 0.30 * min_wr + 0.20 * avg_b + 0.20 * avg_m

            row["min_wr"] = round(min_wr, 4)
            row["avg_bench"] = round(avg_b, 4)
            row["avg_mix"] = round(avg_m, 4)
            row["belief_acc"] = round(bel_acc, 4)
            row["rst_pair_info"] = round(rst_pi, 4)
            row["v3_score"] = round(v3_score, 4)

            payload = {
                "update": u,
                "total_env_steps": total_env_steps,
                "model_cfg": model_cfg,
                "critic_hidden": 512,
                "match_critic_hidden": 128,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "eval_v3": row,
            }
            torch.save(payload, run_dir / "latest.pt")
            if v3_score > best_score:
                best_score = v3_score
                torch.save(payload, run_dir / "best_v3.pt")

            print(
                f"[v3 U{u:03d}/{args.total_updates} {row['phase']}] steps={total_env_steps/1e6:5.2f}M ({sps/1e3:4.1f}k/s) | "
                f"vs4v2={w_v2*100:5.2f}% (Pen {ev_v2['avg_round_score']:.2f}/{ev_v2['opp_avg_round_score']:.2f}) | "
                f"MIN={min_wr*100:5.2f}% AVG={avg_b*100:5.2f}% MIX={avg_m*100:5.2f}% | "
                f"{' '.join(b_summary)} || {' '.join(m_summary)} | "
                f"100->50={rst_pi*100:4.1f}% Bel={bel_acc*100:4.1f}% best={best_score*100:5.2f}%",
                flush=True,
            )
        elif u % 10 == 0 or u == 1:
            rl_s = f"{rl_wins/rl_done*100:4.1f}%" if rl_done > 0 else " n/a "
            mx_s = f"{mx_wins/mx_done*100:4.1f}%" if mx_done > 0 else " n/a "
            print(
                f"  u{u:03d}/{args.total_updates} ({row['phase']}) steps={total_env_steps/1e6:5.2f}M "
                f"sps={sps/1e3:4.1f}k/s N={stats['N']//1000}k stk={stacks_cnt} {rl_opp_tag}WR={rl_s} mixWR={mx_s} | "
                f"vf={stats['vf_loss']:.3f} ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"[v3 Training Complete in {(time.time()-t_start)/60:.1f}m] Best v3 score={best_score*100:.2f}% -> {run_dir / 'best_v3.pt'}", flush=True)


if __name__ == "__main__":
    main()
