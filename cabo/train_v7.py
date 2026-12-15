"""GPU-vectorized Grandmaster v7 Trainer ("AlphaZero / ExIt Search-Distilled + R-NaD PPO") for 5-Player 100-Pt Cabo.

Two-Stage Expert Iteration (ExIt) Pipeline from `champion_v6.pt`:
  - Stage 1 (ExIt Search Distillation):
      Distills `ISMCTS v2` search teacher targets (`exit_dataset.pt`) directly into `v7` Actor
      (Policy KL + Local Value MSE + Belief Cross-Entropy), with 2.4x-3.5x upweighting on search
      overrides, `ACT_BLOAT_2/3` endgame snipes, Cabo timing, and 2-step discard-pick decisions!
  - Stage 2 (R-NaD PPO Polish + ExIt Replay Anchor):
      60 updates of full GPU PPO against `4x champion_v6`, `v7` R-NaD self-play, `ComboShark`,
      `Disruptor`, `PairInfo`, and `SnipeHunter` (with 22% desperate 100->50 endgame injection),
      PLUS a gentle continuous **ExIt Replay KL Anchor** on every update so the bare network
      NEVER forgets `ISMCTS v2`'s multi-step `BLOAT_2/3` & endgame breakthroughs while pushing
      even higher beyond the teacher!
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
    CaboOracleCritic,
)
from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_STACK_SLOT_BASE,
    ACT_STACK_SLOT_END,
    NUM_PLAYERS,
)
from cabo.train import BenchmarkLeague, OpponentPool, compute_match_rewards, compute_round_rewards
from cabo.train_v25 import alloc_buffers, compute_gae_exact, ppo_update_step
from cabo.train_v6 import eval_desperate_60v99
from cabo.vec_env import CaboVecEnv


def exit_distill_step(
    actor: CaboActorBeliefNet,
    opt_a: torch.optim.Optimizer,
    ds: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    kl_scale: float = 1.0,
    belief_coef: float = 0.15,
    lv_coef: float = 0.08,
    n_batches: int = 1,
) -> dict[str, float]:
    """Run `n_batches` weighted ExIt distillation updates from the ISMCTS v2 teacher dataset."""
    actor.train()
    N = ds["obs"].shape[0]
    use_amp = device.type == "cuda"
    tot_kl = 0.0
    tot_bel = 0.0
    tot_lv = 0.0

    for _ in range(n_batches):
        idx = torch.randint(0, N, (min(batch_size, N),), device=device)
        obs = ds["obs"][idx].float()
        mask = ds["mask"][idx]
        tprobs = ds["target_probs"][idx].float()
        qbest = ds["q_best"][idx].float()
        bel_t = ds["belief"][idx].long()
        w = ds["weights"][idx].float()
        w = w / w.mean().clamp(min=1e-6)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, local_v, bel_logits = actor(obs, return_belief=True)
            ml = actor.masked_logits(logits.float(), mask)
            log_p = F.log_softmax(ml, dim=-1)
            # Soft cross-entropy H(tprobs, p) weighted by importance `w`
            ce = -(tprobs * log_p).sum(dim=-1)
            ent_t = -(tprobs * torch.log(tprobs.clamp(min=1e-8))).sum(dim=-1)
            kl_loss = ((ce - ent_t) * w).mean()

            # Calibrate local value head against search Q_best (clamped for stability)
            lv_loss = F.smooth_l1_loss(local_v.float(), qbest.clamp(-8.0, 8.0))

            # Auxiliary belief head supervised on ground-truth hidden cards!
            bel_valid = bel_t >= 0
            if bel_valid.any():
                bel_loss = F.cross_entropy(bel_logits.float()[bel_valid], bel_t[bel_valid])
            else:
                bel_loss = torch.zeros((), device=device)

            loss = kl_scale * kl_loss + lv_coef * lv_loss + belief_coef * bel_loss

        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt_a.step()

        tot_kl += float(kl_loss.item())
        tot_bel += float(bel_loss.item())
        tot_lv += float(lv_loss.item())

    return {
        "exit_kl": tot_kl / max(1, n_batches),
        "exit_bel": tot_bel / max(1, n_batches),
        "exit_lv": tot_lv / max(1, n_batches),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Cabo RL v7 (ExIt Search-Distilled + R-NaD PPO)")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v7")
    p.add_argument("--v6-ckpt", type=str, default="runs/cabo5_100pt_v6/champion_v6.pt")
    p.add_argument("--v5-ckpt", type=str, default="runs/cabo5_100pt_v5/champion_v5.pt")
    p.add_argument("--init-ckpt", type=str, default="")
    p.add_argument("--exit-data", type=str, default="runs/cabo5_100pt_v7/exit_dataset.pt")
    p.add_argument("--distill-epochs", type=int, default=14)
    p.add_argument("--distill-lr", type=float, default=1.5e-4)
    p.add_argument("--total-updates", type=int, default=60)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--lr-actor", type=float, default=7.0e-5)
    p.add_argument("--lr-critic", type=float, default=2.0e-4)
    p.add_argument("--ent-start", type=float, default=0.004)
    p.add_argument("--ent-end", type=float, default=0.0018)
    p.add_argument("--rnad-kl", type=float, default=0.014)
    p.add_argument("--replay-kl-scale", type=float, default=0.25)
    p.add_argument("--desperate-snipe-prob", type=float, default=0.22)
    p.add_argument("--late-game-prob", type=float, default=0.25)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-matches", type=int, default=500)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=707)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    run_dir = Path("runs") / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load v6_champion & v5_champion anchors
    v6_ckpt = torch.load(args.v6_ckpt, map_location=device, weights_only=False)
    v6_anchor = CaboActorBeliefNet.from_checkpoint(v6_ckpt, device)
    for par in v6_anchor.parameters():
        par.requires_grad_(False)

    v5_anchor = CaboActorBeliefNet.from_checkpoint(
        torch.load(args.v5_ckpt, map_location=device, weights_only=False), device
    )
    for par in v5_anchor.parameters():
        par.requires_grad_(False)

    # Initialize v7 Actor, OracleCritic, MatchBoundaryCritic from --init-ckpt (resume) or --v6-ckpt
    init_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False) if args.init_ckpt else v6_ckpt
    model_cfg = dict(init_ckpt["model_cfg"])
    actor = CaboActorBeliefNet.from_checkpoint(init_ckpt, device)
    actor.train()
    critic = CaboOracleCritic.from_checkpoint(init_ckpt, device)
    critic.train()
    mc_hid = int(init_ckpt.get("match_critic_hidden", 128))
    match_critic = CaboMatchBoundaryCritic(hidden_dim=mc_hid).to(device)
    if "match_critic" in init_ckpt:
        match_critic.load_state_dict(init_ckpt["match_critic"])
    critic_hidden = int(init_ckpt.get("critic_hidden", 448))

    # Load ExIt ISMCTS v2 Teacher Dataset onto GPU!
    raw_ds = torch.load(args.exit_data, map_location=device, weights_only=False)
    ds = {
        k: raw_ds[k].to(device)
        for k in ("obs", "mask", "target_probs", "q_best", "belief", "weights", "is_desp")
    }
    N_ds = ds["obs"].shape[0]
    print(
        f"[CaboRL v7 ExIt Search-Distilled + R-NaD PPO] device={device} exit_samples={N_ds} "
        f"(meta={raw_ds.get('meta', {})})",
        flush=True,
    )

    suite = make_benchmark_suite()
    eval_mixed_tables: dict[str, list[BaseBot | CaboActorBeliefNet]] = {
        "mix_v6_apex": [v6_anchor, v5_anchor, suite["combo_shark"], suite["snipe_hunter"]],
        "mix_top4": [suite["combo_shark"], suite["pair_info"], suite["snipe_hunter"], suite["disruptor"]],
    }

    # --- STAGE 1: ExIt ISMCTS v2 Search Distillation ---
    t_start = time.time()
    if args.distill_epochs > 0:
        opt_distill = torch.optim.AdamW(actor.parameters(), lr=args.distill_lr, eps=1e-5, weight_decay=1e-4)
        d_bs = 512
        steps_per_ep = max(1, N_ds // d_bs)
        for ep in range(1, args.distill_epochs + 1):
            frac = (ep - 1) / max(1, args.distill_epochs - 1)
            opt_distill.param_groups[0]["lr"] = args.distill_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            st_d = exit_distill_step(
                actor, opt_distill, ds, batch_size=d_bs, device=device, amp_dtype=amp_dtype,
                kl_scale=1.0, belief_coef=0.18, lv_coef=0.08, n_batches=steps_per_ep,
            )
            if ep == 1 or ep % 4 == 0 or ep == args.distill_epochs:
                print(
                    f"  [Stage 1 ExIt Ep {ep:02d}/{args.distill_epochs}] kl={st_d['exit_kl']:.4f} "
                    f"bel={st_d['exit_bel']:.3f} lv={st_d['exit_lv']:.3f}",
                    flush=True,
                )

        ev_s1_v6 = evaluate_match_policy(actor, v6_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=91000)
        ev_s1_desp = eval_desperate_60v99(actor, v6_anchor, device=device, num_matches=1000, seed=88000)
        print(
            f"[v7 Stage-1 Distilled] vs4v6={ev_s1_v6['match_win_rate']*100:.2f}% "
            f"(Pen {ev_s1_v6['avg_round_score']:.2f}/{ev_s1_v6['opp_avg_round_score']:.2f}) | "
            f"Desp60v99 vs4v6: WR={ev_s1_desp['desp_wr']*100:.2f}% r100={ev_s1_desp['desp_r100']*100:.1f}% "
            f"b2={ev_s1_desp['desp_b2']:.3f} b3={ev_s1_desp['desp_b3']:.3f}",
            flush=True,
        )
        torch.save(
            {
                "update": 0,
                "stage": "exit_distilled",
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "model_cfg": model_cfg,
                "critic_hidden": critic_hidden,
                "critic_pair_features": True,
                "match_critic_hidden": mc_hid,
            },
            run_dir / "stage1_distilled.pt",
        )
    else:
        print(f"[v7 Resumed from {args.init_ckpt}] Skipping Stage 1 -> running {args.total_updates} PPO polish updates!", flush=True)

    # --- STAGE 2: R-NaD PPO Polish + Continuous ExIt Replay Anchor ---
    league = BenchmarkLeague(suite)
    for name_b, init_wr in [("combo_shark", 0.14), ("snipe_hunter", 0.14), ("disruptor", 0.16)]:
        if name_b in league.names:
            league.wrs[league.names.index(name_b)] = init_wr

    env = CaboVecEnv(num_envs=args.num_envs, device=device, seed=args.seed, allow_blind_multi=False)
    env.reset_match(
        random_start_player=True,
        late_game_prob=args.late_game_prob,
        desperate_snipe_prob=args.desperate_snipe_prob,
    )

    opt_a = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, eps=1e-5, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=5e-4, eps=1e-5, weight_decay=1e-4)

    pool = OpponentPool(max_size=8, model_cfg=model_cfg, device=device)
    pool.add_snapshot(actor, 0)
    ref_actor = copy.deepcopy(actor).eval()
    for p_ref in ref_actor.parameters():
        p_ref.requires_grad_(False)

    B, T = args.num_envs, args.rollout_steps
    buffers = alloc_buffers(T, B, device)
    rng = np.random.default_rng(args.seed + 77)
    metrics_path = run_dir / "metrics_v7.jsonl"
    best_score = -1.0
    total_env_steps = 0

    for u in range(1, args.total_updates + 1):
        tu = time.time()
        frac = (u - 1) / max(1, args.total_updates - 1)
        cos_s = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_a.param_groups[0]["lr"] = args.lr_actor * cos_s
        opt_c.param_groups[0]["lr"] = args.lr_critic * cos_s
        ent_c = args.ent_start + (args.ent_end - args.ent_start) * frac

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
            mix_agents[3] = v6_anchor
        elif pfsp_model is not None and rng.random() < 0.55:
            mix_agents[3] = pfsp_model
        else:
            mix_agents[3] = v5_anchor

        r_pick = rng.random()
        if r_pick < 0.60:
            rl_opp_model = v6_anchor
            rl_opp_tag = "v6"
        elif pfsp_model is not None and r_pick < 0.85:
            rl_opp_model = pfsp_model
            rl_opp_tag = "pool"
        else:
            rl_opp_model = v5_anchor
            rl_opp_tag = "v5"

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
            belief_coef=0.10, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )

        # Continuous ExIt Replay Anchor (keeps ISMCTS v2 bloat & endgame mastery alive without collapsing!)
        rep_st = exit_distill_step(
            actor, opt_a, ds, batch_size=512, device=device, amp_dtype=amp_dtype,
            kl_scale=args.replay_kl_scale, belief_coef=0.10, lv_coef=0.04, n_batches=2,
        )

        if u % 15 == 0:
            pool.add_snapshot(actor, u)

        dt = time.time() - tu
        sps = (B * T) / max(dt, 1e-6)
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
            "exit_kl": round(rep_st["exit_kl"], 4),
            "elapsed_s": round(time.time() - t_start, 1),
        }

        if u % args.eval_interval == 0 or u == args.total_updates:
            ev_v6 = evaluate_match_policy(actor, v6_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=91000 + u)
            ev_v5 = evaluate_match_policy(actor, v5_anchor, num_matches=args.eval_matches, device=device, deterministic=True, seed=92000 + u)
            ev_desp = eval_desperate_60v99(actor, v6_anchor, device=device, num_matches=1000, seed=88000 + u)
            bench_wrs: dict[str, float] = {}
            for bi, bn in enumerate(["combo_shark", "snipe_hunter", "disruptor", "pair_info"]):
                ev_b = evaluate_match_policy(actor, suite[bn], num_matches=args.eval_matches, device=device, deterministic=True, seed=93000 + bi * 100 + u)
                bench_wrs[bn] = ev_b["match_win_rate"]
            mix_wrs: dict[str, float] = {}
            for mi, (mn, mlist) in enumerate(eval_mixed_tables.items()):
                ev_m = evaluate_mixed_match_table(actor, mlist, num_matches=args.eval_matches, device=device, deterministic=True, seed=94000 + mi * 100 + u)
                mix_wrs[mn] = ev_m["match_win_rate"]

            wr_v6 = ev_v6["match_win_rate"]
            wr_v5 = ev_v5["match_win_rate"]
            avg_bench = float(np.mean(list(bench_wrs.values())))
            avg_mix = float(np.mean(list(mix_wrs.values())))
            desp_wr = ev_desp["desp_wr"]
            v7_score = 0.40 * wr_v6 + 0.25 * avg_mix + 0.15 * avg_bench + 0.20 * desp_wr

            rec.update({
                "wr_v6": round(wr_v6, 4),
                "pen_v6": round(ev_v6["avg_round_score"], 2),
                "opp_pen_v6": round(ev_v6["opp_avg_round_score"], 2),
                "wr_v5": round(wr_v5, 4),
                **{f"wr_{k}": round(v, 4) for k, v in bench_wrs.items()},
                **{f"wr_{k}": round(v, 4) for k, v in mix_wrs.items()},
                "desp_wr": round(desp_wr, 4),
                "desp_r100": round(ev_desp["desp_r100"], 4),
                "desp_b2": round(ev_desp["desp_b2"], 3),
                "desp_b3": round(ev_desp["desp_b3"], 3),
                "v7_score": round(v7_score, 4),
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
                "v7_score": v7_score,
                "metrics": rec,
            }
            torch.save(ckpt_payload, run_dir / "latest.pt")
            if v7_score > best_score:
                best_score = v7_score
                torch.save(ckpt_payload, run_dir / "best_v7.pt")

            print(
                f"[v7 U{u:03d}/{args.total_updates}] steps={total_env_steps/1e6:5.2f}M ({sps/1e3:4.1f}k/s) | "
                f"vs4v6={wr_v6*100:5.2f}% (Pen {ev_v6['avg_round_score']:.2f}/{ev_v6['opp_avg_round_score']:.2f}) "
                f"vs4v5={wr_v5*100:5.2f}% | "
                f"comb={bench_wrs['combo_shark']*100:4.1f}% snip={bench_wrs['snipe_hunter']*100:4.1f}% "
                f"disr={bench_wrs['disruptor']*100:4.1f}% pair={bench_wrs['pair_info']*100:4.1f}% || "
                f"mix_v6={mix_wrs['mix_v6_apex']*100:4.1f}% | "
                f"Desp60v99: WR={desp_wr*100:5.2f}% r100={ev_desp['desp_r100']*100:4.1f}% "
                f"b2={ev_desp['desp_b2']:.3f} b3={ev_desp['desp_b3']:.3f} | best={best_score*100:.2f}%",
                flush=True,
            )
        elif u == 1 or u % 10 == 0:
            rl_str = f"{rl_opp_tag}WR={rl_wins/rl_done*100:4.1f}%" if rl_done > 0 else f"{rl_opp_tag}WR=--"
            mx_str = f"mixWR={mx_wins/mx_done*100:4.1f}%" if mx_done > 0 else "mixWR=--"
            print(
                f"  u{u:03d}/{args.total_updates} steps={total_env_steps/1e6:5.2f}M sps={sps/1e3:4.1f}k/s "
                f"N={stats['N']//1000}k stk={stacks_cnt} b2={bloat2_cnt} b3={bloat3_cnt} r100={r100_cnt} "
                f"{rl_str} {mx_str} | vf={stats['vf_loss']:.3f} ent={stats['entropy']:.3f} "
                f"kl={stats['approx_kl']:.4f} exKL={rep_st['exit_kl']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    print(
        f"[v7 ExIt+PPO Complete in {(time.time()-t_start)/60:.1f}m] Best v7 score={best_score*100:.2f}% -> {run_dir / 'best_v7.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
