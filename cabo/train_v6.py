"""GPU-vectorized Grandmaster v6 Trainer ("Bloat-to-100 & Endgame Specialist") for 5-Player 100-Pt Cabo.

Upgrades over v5 (`champion_v5.pt`, 23.73% vs 4x v4, 99.5% Card-Passport Swap precision):
1. Official Cabo 2nd-Edition 3+ card mismatch penalty (+2 cards: keep drawn + 1 extra blind deck card).
2. 43-action space with 2 atomic 1-step intentional-mismatch bloat actions:
   - `ACT_BLOAT_2` (41): intentionally reveal 2 non-matching cards -> keep drawn card (+1 card, 4->5).
   - `ACT_BLOAT_3` (42): intentionally reveal 3 cards (preferring dark card for free peek!) -> keep drawn + 1 blind deck card (+2 cards, 4->6).
3. Zero-Init Action-Head Surgery (`upgrade_v5_to_v6_zero_init`) from `champion_v5.pt`:
   - Preserves 100% of v5's Card-Passport & card-play skill while smoothly activating `bloat_head`.
4. Dedicated Desperate `100->50` Endgame Curriculum (`desperate_snipe_prob=0.20`, `late_game_prob=0.25`):
   - Injects wide-spread critical endgame scoreboards (e.g., me=50..78 vs leader=32..54 vs danger=90..99)
     alongside upgraded bloat-capable `SnipeHunterBot` so v6 masters BOTH chasing exact 100->50 via
     bloat (+1/+2) & failed-Cabo (+10), AND defending/disrupting opponents who try to bloat-snipe!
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
import torch.nn.functional as F

from cabo.bots import BaseBot, make_benchmark_suite
from cabo.eval import evaluate_match_policy, evaluate_mixed_match_table
from cabo.model import (
    CaboActorBeliefNet,
    CaboMatchBoundaryCritic,
    upgrade_v5_to_v6_zero_init,
)
from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_CABO,
    ACT_DRAW_DISCARD,
    ACT_STACK_SLOT_BASE,
    ACT_STACK_SLOT_END,
    NUM_PLAYERS,
    PHASE_TURN_START,
)
from cabo.train import BenchmarkLeague, OpponentPool, compute_match_rewards, compute_round_rewards
from cabo.train_v25 import alloc_buffers, compute_gae_exact, ppo_update_step
from cabo.vec_env import CaboVecEnv


@torch.no_grad()
def eval_desperate_60v99(
    actor: CaboActorBeliefNet,
    opp_model: CaboActorBeliefNet,
    device: torch.device,
    num_matches: int = 1000,
    seed: int = 88000,
) -> dict[str, float]:
    """Evaluate exact desperate endgame suite: [60, 42, 72, 85, 99] & [65, 48, 70, 88, 98] vs 4x v5."""
    actor.eval()
    opp_model.eval()
    vec = CaboVecEnv(num_envs=num_matches, device=device, seed=seed, allow_blind_multi=False)
    half = num_matches // 2
    cum = torch.empty((num_matches, NUM_PLAYERS), dtype=torch.long, device=device)
    cum[:half] = torch.tensor([60, 42, 72, 85, 99], dtype=torch.long, device=device)
    cum[half:] = torch.tensor([65, 48, 70, 88, 98], dtype=torch.long, device=device)
    vec.reset_match(cum_scores=cum, random_start_player=True)

    b2_cnt = 0
    b3_cnt = 0
    for _ in range(300):
        if vec.match_done.all():
            break
        if vec.done.any():
            need_rd = vec.done & (~vec.match_done)
            if need_rd.any():
                vec.start_round(env_mask=need_rd)
        active = ~vec.match_done
        if not active.any():
            break
        mask = vec.legal_action_mask()
        p = vec.current_player
        obs = vec.get_obs()
        acts = torch.zeros(num_matches, dtype=torch.long, device=device)
        s0 = active & (p == 0)
        so = active & (p != 0)
        if s0.any():
            i0 = torch.nonzero(s0, as_tuple=False).squeeze(-1)
            a0, _ = actor.act(obs[i0], mask[i0], deterministic=True)
            acts[i0] = a0
            b2_cnt += int((a0 == ACT_BLOAT_2).sum().item())
            b3_cnt += int((a0 == ACT_BLOAT_3).sum().item())
        if so.any():
            io = torch.nonzero(so, as_tuple=False).squeeze(-1)
            ao, _ = opp_model.act(obs[io], mask[io], deterministic=True)
            acts[io] = ao
        vec.step(acts)

    return {
        "desp_wr": float(vec.match_win_shares[:, 0].mean().item()),
        "desp_r100": float(vec.reset_used[:, 0].float().mean().item()),
        "desp_b2": float(b2_cnt) / float(num_matches),
        "desp_b3": float(b3_cnt) / float(num_matches),
    }


def main():
    p = argparse.ArgumentParser(description="Train Cabo RL v6 (Bloat-to-100 & Endgame Specialist)")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v6")
    p.add_argument("--v5-ckpt", type=str, default="runs/cabo5_100pt_v5/champion_v5.pt")
    p.add_argument("--v4-ckpt", type=str, default="runs/cabo5_100pt_v4/champion_v4.pt")
    p.add_argument("--total-updates", type=int, default=90)
    p.add_argument("--warmup-updates", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--lr-actor", type=float, default=8.0e-5)
    p.add_argument("--lr-bloat", type=float, default=3.5e-4)
    p.add_argument("--lr-critic", type=float, default=2.2e-4)
    p.add_argument("--ent-start", type=float, default=0.005)
    p.add_argument("--ent-end", type=float, default=0.0018)
    p.add_argument("--rnad-kl", type=float, default=0.015)
    p.add_argument("--bloat-init-bias", type=float, default=-1.8)
    p.add_argument("--desperate-snipe-prob", type=float, default=0.20)
    p.add_argument("--late-game-prob", type=float, default=0.25)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--eval-interval", type=int, default=30)
    p.add_argument("--eval-matches", type=int, default=500)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=606)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    run_dir = Path("runs") / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen v5_champion & v4_champion anchors
    v5_ckpt = torch.load(args.v5_ckpt, map_location=device, weights_only=False)
    v5_anchor = CaboActorBeliefNet.from_checkpoint(v5_ckpt, device)
    for par in v5_anchor.parameters():
        par.requires_grad_(False)

    v4_anchor = CaboActorBeliefNet.from_checkpoint(
        torch.load(args.v4_ckpt, map_location=device, weights_only=False), device
    )
    for par in v4_anchor.parameters():
        par.requires_grad_(False)

    # Zero-Init Action-Head Surgery: expand v5 (41-act) -> v6 (43-act with ACT_BLOAT_2/3)
    actor, critic, model_cfg = upgrade_v5_to_v6_zero_init(
        v5_ckpt, device, bloat_init_bias=args.bloat_init_bias
    )
    mc_hid = int(v5_ckpt.get("match_critic_hidden", 128))
    match_critic = CaboMatchBoundaryCritic(hidden_dim=mc_hid).to(device)
    if "match_critic" in v5_ckpt:
        match_critic.load_state_dict(v5_ckpt["match_critic"])

    critic_hidden = int(v5_ckpt.get("critic_hidden", 448))
    a_params = sum(x.numel() for x in actor.parameters()) / 1e6
    c_params = sum(x.numel() for x in critic.parameters()) / 1e6
    print(
        f"[CaboRL v6 Bloat-to-100 & Endgame Specialist (43-act: +BLOAT_2/+BLOAT_3, desp={args.desperate_snipe_prob:.2f})] "
        f"device={device} actor={a_params:.2f}M critic={c_params:.2f}M "
        f"B={args.num_envs} T={args.rollout_steps} mb={args.minibatch_size} updates={args.total_updates}",
        flush=True,
    )

    suite = make_benchmark_suite()
    league = BenchmarkLeague(suite)
    for name_b, init_wr in [("snipe_hunter", 0.10), ("combo_shark", 0.14), ("disruptor", 0.16)]:
        if name_b in league.names:
            league.wrs[league.names.index(name_b)] = init_wr

    env = CaboVecEnv(num_envs=args.num_envs, device=device, seed=args.seed, allow_blind_multi=False)
    env.reset_match(
        random_start_player=True,
        late_game_prob=args.late_game_prob,
        desperate_snipe_prob=args.desperate_snipe_prob,
    )

    bloat_params = list(actor.bloat_head.parameters())
    bloat_ids = {id(x) for x in bloat_params}
    base_actor_params = [x for x in actor.parameters() if id(x) not in bloat_ids]
    opt_a = torch.optim.AdamW(
        [
            {"params": base_actor_params, "lr": args.lr_actor},
            {"params": bloat_params, "lr": args.lr_bloat},
        ],
        eps=1e-5,
        weight_decay=1e-4,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=5e-4, eps=1e-5, weight_decay=1e-4)

    pool = OpponentPool(max_size=8, model_cfg=model_cfg, device=device)
    pool.add_snapshot(actor, 0)
    ref_actor = copy.deepcopy(actor).eval()
    for p_ref in ref_actor.parameters():
        p_ref.requires_grad_(False)

    eval_mixed_tables: dict[str, list[BaseBot | CaboActorBeliefNet]] = {
        "mix_v5_apex": [v5_anchor, v4_anchor, suite["combo_shark"], suite["snipe_hunter"]],
        "mix_top4": [suite["combo_shark"], suite["pair_info"], suite["snipe_hunter"], suite["disruptor"]],
    }

    # U000 Baseline check
    ev0_v5 = evaluate_match_policy(actor, v5_anchor, num_matches=400, device=device, deterministic=True, seed=9100)
    ev0_desp = eval_desperate_60v99(actor, v5_anchor, device=device, num_matches=1000, seed=88000)
    print(
        f"[v6 U000 Baseline] vs4v5={ev0_v5['match_win_rate']*100:.2f}% (Pen {ev0_v5['avg_round_score']:.2f}/{ev0_v5['opp_avg_round_score']:.2f}) "
        f"| Desp60v99: WR={ev0_desp['desp_wr']*100:.2f}% r100={ev0_desp['desp_r100']*100:.2f}% b2={ev0_desp['desp_b2']:.2f} b3={ev0_desp['desp_b3']:.2f}",
        flush=True,
    )

    B, T = args.num_envs, args.rollout_steps
    buffers = alloc_buffers(T, B, device)
    rng = np.random.default_rng(args.seed + 77)
    metrics_path = run_dir / "metrics_v6.jsonl"
    best_score = -1.0
    t_start = time.time()
    total_env_steps = 0

    for u in range(1, args.total_updates + 1):
        tu = time.time()
        if u <= args.warmup_updates:
            w_f = u / float(max(1, args.warmup_updates))
            lr_a_base = args.lr_actor * (0.20 + 0.80 * w_f)
            lr_a_bloat = args.lr_bloat * (0.50 + 0.50 * w_f)
            lr_c_cur = args.lr_critic * (0.50 + 0.50 * w_f)
        else:
            frac = (u - args.warmup_updates) / max(1, args.total_updates - args.warmup_updates)
            cos_s = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
            lr_a_base = args.lr_actor * cos_s
            lr_a_bloat = args.lr_bloat * cos_s
            lr_c_cur = args.lr_critic * cos_s
        opt_a.param_groups[0]["lr"] = lr_a_base
        opt_a.param_groups[1]["lr"] = lr_a_bloat
        opt_c.param_groups[0]["lr"] = lr_c_cur

        frac_all = (u - 1) / max(1, args.total_updates - 1)
        ent_c = args.ent_start + (args.ent_end - args.ent_start) * frac_all

        if u > 1 and (u - 1) % 20 == 0:
            ref_actor = copy.deepcopy(actor).eval()
            for p_ref in ref_actor.parameters():
                p_ref.requires_grad_(False)

        mix_idx = league.sample_four(rng)
        b1_idx = mix_idx[0]
        bot1 = league.bots[b1_idx]
        mix_agents: list[BaseBot | CaboActorBeliefNet] = [league.bots[i] for i in mix_idx]
        pfsp_idx, pfsp_model = pool.sample_opponent(rng)
        if rng.random() < 0.55:
            mix_agents[3] = v5_anchor
        elif pfsp_model is not None and rng.random() < 0.55:
            mix_agents[3] = pfsp_model
        else:
            mix_agents[3] = v4_anchor

        # RL anchor table: 60% v5_champion, 25% v6 pool, 15% v4_champion
        r_pick = rng.random()
        if r_pick < 0.60:
            rl_opp_model = v5_anchor
            rl_opp_tag = "v5"
        elif pfsp_model is not None and r_pick < 0.85:
            rl_opp_model = pfsp_model
            rl_opp_tag = "pool"
        else:
            rl_opp_model = v4_anchor
            rl_opp_tag = "v4"

        # Table allocation (B=2048):
        # 35% 5-seat v6 R-NaD Self-Play, 25% 4x v5/Pool/v4, 25% Mixed-Combo, 15% PFSP Bench
        table_modes = torch.zeros(B, dtype=torch.long, device=device)
        n0, n1, n2 = int(B * 0.35), int(B * 0.25), int(B * 0.25)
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
        bloat2_cnt = 0
        bloat3_cnt = 0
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
                    stacks_cnt += int(((al >= ACT_STACK_SLOT_BASE) & (al < ACT_STACK_SLOT_END)).sum().item())
                    bloat2_cnt += int((al == ACT_BLOAT_2).sum().item())
                    bloat3_cnt += int((al == ACT_BLOAT_3).sum().item())

                opp_rl = (~is_l) & is_rl
                if opp_rl.any():
                    ri = torch.nonzero(opp_rl, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg_r, _, _ = rl_opp_model(obs[ri], return_belief=False)
                    ml_r = rl_opp_model.masked_logits(lg_r.float(), mask[ri])
                    a_det = ml_r.argmax(dim=-1)
                    a_sto = torch.multinomial(F.softmax(ml_r / 0.30, dim=-1), 1).squeeze(-1)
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
                            actions[si] = torch.multinomial(F.softmax(ml_m / 0.30, dim=-1), 1).squeeze(-1)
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
                        env.reset_match(
                            env_mask=md,
                            random_start_player=True,
                            late_game_prob=args.late_game_prob,
                            desperate_snipe_prob=args.desperate_snipe_prob,
                        )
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
        stats = ppo_update_step(
            actor, critic, match_critic, ref_actor,
            opt_a, opt_c, opt_mc, buffers, mc_x, mc_y,
            ent_coef=ent_c, rnad_kl_coef=args.rnad_kl,
            ppo_epochs=3, minibatch_size=args.minibatch_size, clip_eps=0.18,
            belief_coef=0.08, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )

        if u % 15 == 0:
            pool.add_snapshot(actor, u)

        dt = time.time() - tu
        sps = (B * T) / max(dt, 1e-6)
        b_bias = actor.bloat_head[2].bias.detach().cpu().tolist()
        rec = {
            "update": u,
            "total_env_steps": total_env_steps,
            "samples": stats["N"],
            "sps": round(sps, 1),
            "stacks": stacks_cnt,
            "bloat2": bloat2_cnt,
            "bloat3": bloat3_cnt,
            "r100": r100_cnt,
            "vf_loss": round(stats["vf_loss"], 4),
            "entropy": round(stats["entropy"], 4),
            "approx_kl": round(stats["approx_kl"], 4),
            "rnad_kl": round(stats["rnad_kl"], 4),
            "bloat_bias": [round(x, 3) for x in b_bias],
            "elapsed_s": round(time.time() - t_start, 1),
        }

        if u % args.eval_interval == 0 or u == args.total_updates:
            ev_v5 = evaluate_match_policy(actor, v5_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=91000 + u)
            ev_v4 = evaluate_match_policy(actor, v4_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=92000 + u)
            ev_desp = eval_desperate_60v99(actor, v5_anchor, device=device, num_matches=1000, seed=88000 + u)
            bench_wrs: dict[str, float] = {}
            for bi, bn in enumerate(["combo_shark", "snipe_hunter", "disruptor", "pair_info"]):
                ev_b = evaluate_match_policy(actor, suite[bn], num_matches=args.eval_matches, device=device, deterministic=True, seed=93000 + bi * 100 + u)
                bench_wrs[bn] = ev_b["match_win_rate"]
            mix_wrs: dict[str, float] = {}
            for mi, (mn, mlist) in enumerate(eval_mixed_tables.items()):
                ev_m = evaluate_mixed_match_table(actor, mlist, num_matches=args.eval_matches, device=device, deterministic=True, seed=94000 + mi * 100 + u)
                mix_wrs[mn] = ev_m["match_win_rate"]

            wr_v5 = ev_v5["match_win_rate"]
            wr_v4 = ev_v4["match_win_rate"]
            avg_bench = float(np.mean(list(bench_wrs.values())))
            avg_mix = float(np.mean(list(mix_wrs.values())))
            desp_wr = ev_desp["desp_wr"]
            # Selection score: strong vs v5 + mixed + benches + massive bonus for desperate 60v99 mastery!
            v6_score = 0.35 * wr_v5 + 0.25 * avg_mix + 0.15 * avg_bench + 0.25 * desp_wr

            rec.update({
                "wr_v5": round(wr_v5, 4),
                "pen_v5": round(ev_v5["avg_round_score"], 2),
                "opp_pen_v5": round(ev_v5["opp_avg_round_score"], 2),
                "wr_v4": round(wr_v4, 4),
                **{f"wr_{k}": round(v, 4) for k, v in bench_wrs.items()},
                **{f"wr_{k}": round(v, 4) for k, v in mix_wrs.items()},
                "desp_wr": round(desp_wr, 4),
                "desp_r100": round(ev_desp["desp_r100"], 4),
                "desp_b2": round(ev_desp["desp_b2"], 3),
                "desp_b3": round(ev_desp["desp_b3"], 3),
                "v6_score": round(v6_score, 4),
            })

            ckpt_payload = {
                "update": u,
                "total_env_steps": total_env_steps,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "model_cfg": model_cfg,
                "critic_hidden": critic_hidden,
                "critic_pair_features": True,
                "match_critic_hidden": mc_hid,
                "v6_score": v6_score,
                "metrics": rec,
            }
            torch.save(ckpt_payload, run_dir / "latest.pt")
            if v6_score > best_score:
                best_score = v6_score
                torch.save(ckpt_payload, run_dir / "best_v6.pt")

            print(
                f"[v6 U{u:03d}/{args.total_updates}] steps={total_env_steps/1e6:5.2f}M ({sps/1e3:4.1f}k/s) | "
                f"vs4v5={wr_v5*100:5.2f}% (Pen {ev_v5['avg_round_score']:.2f}/{ev_v5['opp_avg_round_score']:.2f}) "
                f"vs4v4={wr_v4*100:5.2f}% | "
                f"comb={bench_wrs['combo_shark']*100:4.1f}% snip={bench_wrs['snipe_hunter']*100:4.1f}% "
                f"disr={bench_wrs['disruptor']*100:4.1f}% pair={bench_wrs['pair_info']*100:4.1f}% || "
                f"mix_v5={mix_wrs['mix_v5_apex']*100:4.1f}% | "
                f"Desp60v99: WR={desp_wr*100:5.2f}% r100={ev_desp['desp_r100']*100:4.1f}% b2={ev_desp['desp_b2']:.2f} b3={ev_desp['desp_b3']:.2f} | "
                f"best={best_score*100:.2f}%",
                flush=True,
            )
        elif u == 1 or u % 10 == 0:
            rl_str = f"{rl_opp_tag}WR={rl_wins/rl_done*100:4.1f}%" if rl_done > 0 else f"{rl_opp_tag}WR=--"
            mx_str = f"mixWR={mx_wins/mx_done*100:4.1f}%" if mx_done > 0 else "mixWR=--"
            print(
                f"  u{u:03d}/{args.total_updates} steps={total_env_steps/1e6:5.2f}M sps={sps/1e3:4.1f}k/s "
                f"N={stats['N']//1000}k stk={stacks_cnt} b2={bloat2_cnt} b3={bloat3_cnt} r100={r100_cnt} "
                f"{rl_str} {mx_str} | vf={stats['vf_loss']:.3f} ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} "
                f"bBias={[round(x,2) for x in b_bias]}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    print(
        f"[v6 Fine-Tune Complete in {(time.time()-t_start)/60:.1f}m] Best v6 score={best_score*100:.2f}% -> {run_dir / 'best_v6.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
