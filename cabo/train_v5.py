"""GPU-vectorized Grandmaster v5 Trainer ("Card-Passport Zero-Init Surgery") for 5-Player 100-Pt Cabo.

Upgrades over v4 (with ZERO regression via Zero-Init Weight Surgery from `champion_v4.pt`):
1. 1644-dim v5 Observation with 100% legal public Card Passport (moves with cards on Swap!):
   - `public_known_by[5]`: exact relative-player mask of who publicly saw each card (Peek/Spy/Swap chains!)
   - `card_origin[6]`: INIT_PEEKED / INIT_BLIND / DECK_REPLACE / DISCARD_PICK / SWAPPED_BY_SELF / FORCED_OPP_SWAP
   - `card_swap_count[1]`: how many times this physical card has been Swapped around the table
   - `history actor_slot[1]`: completes full Swap `s_own <-> s_opp` causality in the 24-step History Transformer
2. Zero-Init Weight Surgery from `runs/cabo5_100pt_v4/champion_v4.pt`:
   - Step 0 predictions are bit-for-bit identical to full-strength `champion_v4.pt`!
   - Smooth 6-update LR warmup + R-NaD KL anchor prevents any catastrophic forgetting while activating
     Card Passport channels for sharper Belief card-reading, Swap targeting, and 2nd-order Spy inference.
3. Focused 120-update (~30 min) fine-tuning against `4x v4_champion`, `v5` R-NaD Self-Play, `ComboShark`,
   `Disruptor` (heavy Spy/Swap), and mixed apex tables!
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
    upgrade_v4_to_v5_zero_init,
)
from cabo.rules import (
    ACT_DRAW_DISCARD,
    ACT_STACK_SLOT_BASE,
    NUM_PLAYERS,
    PHASE_TURN_START,
)
from cabo.train import BenchmarkLeague, OpponentPool, compute_match_rewards, compute_round_rewards
from cabo.train_v25 import alloc_buffers, compute_gae_exact, ppo_update_step
from cabo.vec_env import CaboVecEnv


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune Grandmaster v5 (Card Passport) via Zero-Init Surgery from v4")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v5")
    p.add_argument("--v4-ckpt", type=str, default="runs/cabo5_100pt_v4/champion_v4.pt")
    p.add_argument("--v2-ckpt", type=str, default="runs/cabo5_100pt_v2/champion.pt")
    p.add_argument("--total-updates", type=int, default=120)
    p.add_argument("--warmup-updates", type=int, default=6)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--lr-actor", type=float, default=1.0e-4)
    p.add_argument("--lr-critic", type=float, default=2.5e-4)
    p.add_argument("--ent-start", type=float, default=0.005)
    p.add_argument("--ent-end", type=float, default=0.0018)
    p.add_argument("--rnad-kl", type=float, default=0.012)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--eval-interval", type=int, default=30)
    p.add_argument("--eval-matches", type=int, default=600)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=505)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    run_dir = Path("runs") / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen v4_champion & v2_champion anchors
    v4_ckpt = torch.load(args.v4_ckpt, map_location=device, weights_only=False)
    v4_anchor = CaboActorBeliefNet.from_checkpoint(v4_ckpt, device)
    for par in v4_anchor.parameters():
        par.requires_grad_(False)

    v2_anchor = CaboActorBeliefNet.from_checkpoint(
        torch.load(args.v2_ckpt, map_location=device, weights_only=False), device
    )
    for par in v2_anchor.parameters():
        par.requires_grad_(False)

    # Zero-Init Weight Surgery: expand v4 -> v5 with 0.000000 regression at Step 0!
    actor, critic, model_cfg = upgrade_v4_to_v5_zero_init(v4_ckpt, device)
    mc_hid = int(v4_ckpt.get("match_critic_hidden", 128))
    match_critic = CaboMatchBoundaryCritic(hidden_dim=mc_hid).to(device)
    if "match_critic" in v4_ckpt:
        match_critic.load_state_dict(v4_ckpt["match_critic"])

    critic_hidden = int(v4_ckpt.get("critic_hidden", 448))
    a_params = sum(x.numel() for x in actor.parameters()) / 1e6
    c_params = sum(x.numel() for x in critic.parameters()) / 1e6
    print(
        f"[CaboRL v5 Card-Passport Zero-Init Surgery (1644-dim: 5-WhoKnows + 6-Origin + SwapCnt + ActorSlot)] "
        f"device={device} actor={a_params:.2f}M critic={c_params:.2f}M "
        f"B={args.num_envs} T={args.rollout_steps} mb={args.minibatch_size} updates={args.total_updates}",
        flush=True,
    )

    suite = make_benchmark_suite()
    league = BenchmarkLeague(suite)
    if "combo_shark" in league.names:
        league.wrs[league.names.index("combo_shark")] = 0.12
    if "disruptor" in league.names:
        league.wrs[league.names.index("disruptor")] = 0.14

    env = CaboVecEnv(num_envs=args.num_envs, device=device, seed=args.seed, allow_blind_multi=False)
    env.reset_match(random_start_player=True, late_game_prob=0.35)

    # Give slightly higher LR (2.5x) to the zero-initialized input projections so Card Passport activates briskly!
    new_in_params = [actor.slot_in.weight, actor.slot_in.bias, actor.hist_in.weight, actor.hist_in.bias]
    new_in_ids = {id(x) for x in new_in_params}
    base_actor_params = [x for x in actor.parameters() if id(x) not in new_in_ids]
    opt_a = torch.optim.AdamW(
        [
            {"params": base_actor_params, "lr": args.lr_actor},
            {"params": new_in_params, "lr": args.lr_actor * 2.5},
        ],
        eps=1e-5,
        weight_decay=1e-4,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=5e-4, eps=1e-5, weight_decay=1e-4)

    pool = OpponentPool(max_size=10, model_cfg=model_cfg, device=device)
    pool.add_snapshot(actor, 0)
    ref_actor = copy.deepcopy(actor).eval()
    for p_ref in ref_actor.parameters():
        p_ref.requires_grad_(False)

    eval_bench_names = ["combo_shark", "disruptor", "pair_info", "snipe_hunter", "rush_cabo", "safe_cabo"]
    eval_mixed_tables: dict[str, list[BaseBot | CaboActorBeliefNet]] = {
        "mix_v4_apex": [v4_anchor, v2_anchor, suite["combo_shark"], suite["disruptor"]],
        "mix_top4": [suite["combo_shark"], suite["pair_info"], suite["snipe_hunter"], suite["disruptor"]],
        "mix_tempo": [suite["combo_shark"], suite["pure_card"], suite["rush_cabo"], suite["safe_cabo"]],
    }

    # Baseline check at U000 (verifies zero-loss surgery!)
    ev0_v4 = evaluate_match_policy(actor, v4_anchor, num_matches=400, device=device, deterministic=True, seed=9100)
    ev0_dis = evaluate_match_policy(actor, suite["disruptor"], num_matches=400, device=device, deterministic=True, seed=9200, eval_belief=True)
    print(
        f"[v5 U000 Baseline] vs4v4={ev0_v4['match_win_rate']*100:.2f}% (Pen {ev0_v4['avg_round_score']:.2f}/{ev0_v4['opp_avg_round_score']:.2f}) "
        f"| vs4Disruptor={ev0_dis['match_win_rate']*100:.2f}% (Bel={ev0_dis.get('belief_top1_acc', 0.0)*100:.2f}%)",
        flush=True,
    )

    B, T = args.num_envs, args.rollout_steps
    buffers = alloc_buffers(T, B, device)
    rng = np.random.default_rng(args.seed + 77)
    metrics_path = run_dir / "metrics_v5.jsonl"
    best_score = -1.0
    t_start = time.time()
    total_env_steps = 0

    for u in range(1, args.total_updates + 1):
        tu = time.time()
        if u <= args.warmup_updates:
            w_f = u / float(max(1, args.warmup_updates))
            lr_a_base = args.lr_actor * (0.15 + 0.85 * w_f)
            lr_a_new = args.lr_actor * 2.5 * (0.40 + 0.60 * w_f)
            lr_c_cur = args.lr_critic * (0.50 + 0.50 * w_f)
        else:
            frac = (u - args.warmup_updates) / max(1, args.total_updates - args.warmup_updates)
            cos_s = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
            lr_a_base = args.lr_actor * cos_s
            lr_a_new = args.lr_actor * 2.5 * cos_s
            lr_c_cur = args.lr_critic * cos_s
        opt_a.param_groups[0]["lr"] = lr_a_base
        opt_a.param_groups[1]["lr"] = lr_a_new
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
            mix_agents[3] = v4_anchor
        elif pfsp_model is not None and rng.random() < 0.50:
            mix_agents[3] = pfsp_model
        else:
            mix_agents[3] = v2_anchor

        # RL anchor table: 60% v4_champion, 30% v5 historical pool, 10% v2_champion
        r_pick = rng.random()
        if r_pick < 0.60:
            rl_opp_model = v4_anchor
            rl_opp_tag = "v4"
        elif pfsp_model is not None and r_pick < 0.90:
            rl_opp_model = pfsp_model
            rl_opp_tag = "pool"
        else:
            rl_opp_model = v2_anchor
            rl_opp_tag = "v2"

        # Table allocation (B=2048):
        # 35% 5-seat v5 R-NaD Self-Play, 25% 4x v4/Pool/v2, 25% Mixed-Combo, 15% PFSP Bench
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
        snatch_cnt = 0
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
                    picked_d = (al == ACT_DRAW_DISCARD) & (env.phase[li] == PHASE_TURN_START) & (env.discard_len[li] > 0)
                    if picked_d.any():
                        pi_idx = li[picked_d]
                        dtop_p = env.discard_stack[pi_idx, env.discard_len[pi_idx] - 1]
                        snatch_cnt += int((dtop_p >= 5).sum().item())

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
                        env.reset_match(env_mask=md, random_start_player=True, late_game_prob=0.35)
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
        # Slightly elevated belief_coef=0.10 to accelerate Card Passport -> Bayesian card reading!
        stats = ppo_update_step(
            actor, critic, match_critic, ref_actor,
            opt_a, opt_c, opt_mc, buffers, mc_x, mc_y,
            ent_coef=ent_c, rnad_kl_coef=args.rnad_kl,
            ppo_epochs=3, minibatch_size=args.minibatch_size, clip_eps=0.18,
            belief_coef=0.10, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )

        if u % 15 == 0:
            pool.add_snapshot(actor, u)

        # Measure how much the new Card Passport weights have activated (L2 norm!)
        passport_norm = float(actor.slot_in.weight[:, 22:34].norm().item())
        hist_as_norm = float(actor.hist_in.weight[:, 16].norm().item())

        sps = (B * T) / max(time.time() - tu, 1e-6)
        row = {
            "update": u,
            "total_env_steps": total_env_steps,
            "samples": stats["N"],
            "sps": round(sps, 1),
            "stacks": stacks_cnt,
            "snatches": snatch_cnt,
            "r100": r100_cnt,
            "vf_loss": round(stats["vf_loss"], 4),
            "mc_loss": round(stats["mc_loss"], 4),
            "entropy": round(stats["entropy"], 4),
            "approx_kl": round(stats["approx_kl"], 4),
            "rnad_kl": round(stats["rnad_kl"], 4),
            "passport_w_norm": round(passport_norm, 3),
            "hist_as_w_norm": round(hist_as_norm, 3),
            "elapsed_s": round(time.time() - t_start, 1),
        }

        if u % args.eval_interval == 0 or u == args.total_updates:
            ev_v4 = evaluate_match_policy(actor, v4_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=9100)
            ev_v2 = evaluate_match_policy(actor, v2_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=9150)
            w_v4 = ev_v4["match_win_rate"]
            w_v2 = ev_v2["match_win_rate"]
            row["wr_v4"] = round(w_v4, 4)
            row["pen_v4"] = round(ev_v4["avg_round_score"], 2)
            row["opp_pen_v4"] = round(ev_v4["opp_avg_round_score"], 2)
            row["wr_v2"] = round(w_v2, 4)

            b_wrs, b_summary = [], []
            bel_dis, bel_pi = 0.0, 0.0
            w_combo = 0.0
            for j_b, bn in enumerate(eval_bench_names):
                mb = evaluate_match_policy(
                    actor, suite[bn], num_matches=args.eval_matches, device=device,
                    deterministic=True, seed=9200 + j_b * 17, eval_belief=(bn in ("disruptor", "pair_info")),
                )
                w = mb["match_win_rate"]
                b_wrs.append(w)
                row[f"wr_{bn}"] = round(w, 4)
                if bn == "combo_shark":
                    w_combo = w
                if bn == "disruptor":
                    bel_dis = mb.get("belief_top1_acc", 0.0)
                if bn == "pair_info":
                    bel_pi = mb.get("belief_top1_acc", 0.0)
                b_summary.append(f"{bn[:4]}={w*100:4.1f}%")

            m_wrs, m_summary = [], []
            for j_m, (mn, mopps) in enumerate(eval_mixed_tables.items()):
                mm = evaluate_mixed_match_table(actor, mopps, num_matches=args.eval_matches, device=device, deterministic=True, seed=9400 + j_m * 23)
                w = mm["match_win_rate"]
                m_wrs.append(w)
                row[f"wr_{mn}"] = round(w, 4)
                m_summary.append(f"{mn[4:]}={w*100:4.1f}%")

            all_wrs = [w_v4, w_v2] + b_wrs + m_wrs
            min_wr = float(min(all_wrs))
            avg_b = float(np.mean(b_wrs))
            avg_m = float(np.mean(m_wrs))
            v5_score = 0.35 * w_v4 + 0.20 * w_combo + 0.20 * min_wr + 0.15 * avg_b + 0.10 * avg_m

            row["min_wr"] = round(min_wr, 4)
            row["avg_bench"] = round(avg_b, 4)
            row["avg_mix"] = round(avg_m, 4)
            row["bel_disruptor"] = round(bel_dis, 4)
            row["bel_pair_info"] = round(bel_pi, 4)
            row["v5_score"] = round(v5_score, 4)

            payload = {
                "update": u,
                "total_env_steps": total_env_steps,
                "model_cfg": model_cfg,
                "critic_hidden": critic_hidden,
                "critic_pair_features": True,
                "match_critic_hidden": mc_hid,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "eval_v5": row,
            }
            torch.save(payload, run_dir / "latest.pt")
            if v5_score > best_score:
                best_score = v5_score
                torch.save(payload, run_dir / "best_v5.pt")

            print(
                f"[v5 U{u:03d}/{args.total_updates}] steps={total_env_steps/1e6:5.2f}M ({sps/1e3:4.1f}k/s) | "
                f"vs4v4={w_v4*100:5.2f}% (Pen {ev_v4['avg_round_score']:.2f}/{ev_v4['opp_avg_round_score']:.2f}) "
                f"vs4v2={w_v2*100:5.2f}% | {' '.join(b_summary)} || {' '.join(m_summary)} | "
                f"Bel(Dis/PI)={bel_dis*100:4.1f}%/{bel_pi*100:4.1f}% pW={passport_norm:.2f} best={best_score*100:5.2f}%",
                flush=True,
            )
        elif u % 10 == 0 or u == 1:
            rl_s = f"{rl_wins/rl_done*100:4.1f}%" if rl_done > 0 else " n/a "
            mx_s = f"{mx_wins/mx_done*100:4.1f}%" if mx_done > 0 else " n/a "
            print(
                f"  u{u:03d}/{args.total_updates} steps={total_env_steps/1e6:5.2f}M sps={sps/1e3:4.1f}k/s "
                f"N={stats['N']//1000}k stk={stacks_cnt} sn={snatch_cnt} {rl_opp_tag}WR={rl_s} mixWR={mx_s} | "
                f"vf={stats['vf_loss']:.3f} ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} pW={passport_norm:.2f}/{hist_as_norm:.2f}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    print(
        f"[v5 Fine-Tune Complete in {(time.time()-t_start)/60:.1f}m] Best v5 score={best_score*100:.2f}% -> {run_dir / 'best_v5.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
