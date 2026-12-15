"""Route 1 (v2.5): Exploiter League + 60% 5-Seat R-NaD Nash Self-Play Fine-Tuning.

Stage 1 (~8-10 min):
  Train a dedicated Best-Response League Exploiter (`exploiter.pt`) initialized from `v2`
  exclusively against `4x v2_champion` to discover every exploitable habit in `v2`.

Stage 2 (~28-32 min):
  Fine-tune `v2` -> `v2.5` using:
    - 60% 5-seat Pure Self-Play (5x learner transitions per env step!)
    - 15% Exploiter Defense (pure 4x Exploiter + hybrid Exploiter/Pool tables)
    - 15% Historical RL Pool (with `v2_champion` permanently anchored)
    - 10% Diverse 8-Benchmark Mixed-Combination tables (anti-forgetting)
  regularized with R-NaD KL anchor to approach an unexploitable Nash equilibrium.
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
from cabo.train import OpponentPool, compute_match_rewards, compute_round_rewards
from cabo.vec_env import CaboVecEnv


def load_full_agent(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    actor = CaboActorBeliefNet.from_checkpoint(ckpt, device)
    model_cfg = dict(ckpt["model_cfg"])
    critic_hidden = int(ckpt.get("critic_hidden", 384))
    mc_hidden = int(ckpt.get("match_critic_hidden", 128))
    critic = CaboOracleCritic(hidden_dim=critic_hidden).to(device)
    critic.load_state_dict(ckpt["critic"])
    match_critic = CaboMatchBoundaryCritic(hidden_dim=mc_hidden).to(device)
    if "match_critic" in ckpt:
        match_critic.load_state_dict(ckpt["match_critic"])
    return actor, critic, match_critic, model_cfg, critic_hidden, mc_hidden


def ppo_update_step(
    actor: CaboActorBeliefNet,
    critic: CaboOracleCritic,
    match_critic: CaboMatchBoundaryCritic,
    ref_actor: CaboActorBeliefNet | None,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    opt_mcritic: torch.optim.Optimizer,
    buffers: dict[str, torch.Tensor],
    mc_feats_list: list[torch.Tensor],
    mc_targets_list: list[torch.Tensor],
    *,
    ent_coef: float,
    rnad_kl_coef: float,
    ppo_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    belief_coef: float,
    local_vf_coef: float,
    max_grad_norm: float,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    # 1. Match Boundary Critic update
    mc_loss_val = 0.0
    if mc_feats_list:
        match_critic.train()
        mc_x = torch.cat(mc_feats_list, dim=0)
        mc_y = torch.cat(mc_targets_list, dim=0)
        for _ in range(2):
            pred_mc = match_critic(mc_x)
            mc_loss = F.smooth_l1_loss(pred_mc, mc_y)
            opt_mcritic.zero_grad(set_to_none=True)
            mc_loss.backward()
            nn.utils.clip_grad_norm_(match_critic.parameters(), 1.0)
            opt_mcritic.step()
        mc_loss_val = float(mc_loss.item())

    # 2. Masked PPO + Belief + Oracle Critic
    flat_sel = buffers["valid_learner"].reshape(-1)
    f_obs = buffers["obs"].reshape(-1, OBS_DIM)[flat_sel]
    f_oracle = buffers["oracle"].reshape(-1, ORACLE_DIM)[flat_sel]
    f_mask = buffers["mask"].reshape(-1, NUM_ACTIONS)[flat_sel]
    f_act = buffers["act"].reshape(-1)[flat_sel]
    f_old_logp = buffers["logp"].reshape(-1)[flat_sel]
    f_old_val = buffers["val"].reshape(-1)[flat_sel]
    f_adv = buffers["adv"].reshape(-1)[flat_sel]
    f_ret = buffers["ret"].reshape(-1)[flat_sel]
    f_belief = buffers["belief"].reshape(-1, NUM_SLOTS_TOTAL)[flat_sel]

    N = int(f_act.shape[0])
    if N > 1:
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std(unbiased=False) + 1e-8)

    actor.train()
    critic.train()
    pg_losses, vf_losses, entropies, kls, rnad_kls = [], [], [], [], []
    use_amp = device.type == "cuda"

    for _ in range(ppo_epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, minibatch_size):
            mb = perm[start : start + minibatch_size]
            if mb.numel() < 128:
                continue
            mb_obs = f_obs[mb].float()
            mb_ora = f_oracle[mb].float()
            mb_mask = f_mask[mb]
            mb_act = f_act[mb]
            mb_old_lp = f_old_logp[mb]
            mb_old_v = f_old_val[mb]
            mb_adv = f_adv[mb]
            mb_ret = f_ret[mb]
            mb_bel = f_belief[mb].long()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, local_v, bel_logits = actor(mb_obs, return_belief=True)
                oracle_v = critic(mb_obs, mb_ora)

            m_logits = actor.masked_logits(logits.float(), mb_mask)
            log_probs_all = F.log_softmax(m_logits, dim=-1)
            probs_all = log_probs_all.exp()
            new_lp = log_probs_all.gather(1, mb_act.unsqueeze(1)).squeeze(1)

            log_ratio = (new_lp - mb_old_lp).clamp(-20.0, 20.0)
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()

            surr1 = ratio * mb_adv
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            pg_loss = -torch.minimum(surr1, surr2).mean()
            entropy = -(probs_all * log_probs_all.clamp(min=-30.0)).sum(dim=-1).mean()

            b_loss = F.cross_entropy(
                bel_logits.float().reshape(-1, 14),
                mb_bel.reshape(-1),
                ignore_index=-100,
            )
            lv_loss = F.smooth_l1_loss(local_v.float(), mb_ret)

            rnad_kl_val = torch.tensor(0.0, device=device)
            if ref_actor is not None and rnad_kl_coef > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        ref_logits, _, _ = ref_actor(mb_obs, return_belief=False)
                    ref_lp = F.log_softmax(ref_actor.masked_logits(ref_logits.float(), mb_mask), dim=-1)
                rnad_kl_val = (probs_all * (log_probs_all - ref_lp).clamp(-20.0, 20.0)).sum(dim=-1).mean()

            actor_loss = (
                pg_loss
                - ent_coef * entropy
                + belief_coef * b_loss
                + local_vf_coef * lv_loss
                + rnad_kl_coef * rnad_kl_val
            )

            ov = oracle_v.float()
            ov_clipped = mb_old_v + (ov - mb_old_v).clamp(-0.5, 0.5)
            vf_loss = torch.maximum(
                F.smooth_l1_loss(ov, mb_ret, reduction="none"),
                F.smooth_l1_loss(ov_clipped, mb_ret, reduction="none"),
            ).mean()

            opt_actor.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            opt_actor.step()

            opt_critic.zero_grad(set_to_none=True)
            vf_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            opt_critic.step()

            pg_losses.append(float(pg_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            entropies.append(float(entropy.item()))
            kls.append(float(approx_kl.item()))
            rnad_kls.append(float(rnad_kl_val.item()))

    return {
        "N": N,
        "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
        "mc_loss": mc_loss_val,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "rnad_kl": float(np.mean(rnad_kls)) if rnad_kls else 0.0,
    }


def compute_gae_exact(
    buffers: dict[str, torch.Tensor],
    match_critic: CaboMatchBoundaryCritic,
    gamma: float,
    gamma_round: float,
    gae_lambda: float,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    T, B = buffers["act"].shape
    next_val = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    next_gae = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    pending_rew = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    has_boundary = torch.zeros((B, NUM_PLAYERS), dtype=torch.bool, device=device)

    adv = buffers["adv"]
    ret = buffers["ret"]
    valid_l = buffers["valid_learner"]
    adv.zero_()
    ret.zero_()
    valid_l.zero_()

    mc_feats_list: list[torch.Tensor] = []
    mc_targets_list: list[torch.Tensor] = []

    buf_rdone = buffers["rdone"]
    buf_mdone = buffers["mdone"]
    buf_rrew = buffers["rrew"]
    buf_mrew = buffers["mrew"]
    buf_bfeats = buffers["bfeats"]
    buf_is_l = buffers["is_learner"]
    buf_player = buffers["player"]
    buf_val = buffers["val"]

    for t in range(T - 1, -1, -1):
        md_t = buf_rdone[t] & buf_mdone[t]
        if md_t.any():
            pending_rew[md_t] = buf_rrew[t, md_t] + buf_mrew[t, md_t]
            next_val[md_t] = 0.0
            next_gae[md_t] = 0.0
            has_boundary[md_t] = True

        cr_t = buf_rdone[t] & (~buf_mdone[t])
        if cr_t.any():
            already_has = cr_t & has_boundary.all(dim=-1)
            if already_has.any():
                a_idx = torch.nonzero(already_has, as_tuple=False).squeeze(-1)
                b_ret = pending_rew[a_idx] + next_val[a_idx] + next_gae[a_idx]
                mc_feats_list.append(buf_bfeats[t, a_idx].float().reshape(-1, MATCH_STATE_DIM))
                mc_targets_list.append(b_ret.reshape(-1))
                pending_rew[a_idx] = buf_rrew[t, a_idx] + gamma_round * pending_rew[a_idx]
                next_val[a_idx] = gamma_round * next_val[a_idx]
                next_gae[a_idx] = gamma_round * gae_lambda * next_gae[a_idx]

            first_b = cr_t & (~has_boundary.all(dim=-1))
            if first_b.any():
                f_idx = torch.nonzero(first_b, as_tuple=False).squeeze(-1)
                bf = buf_bfeats[t, f_idx].float().reshape(-1, MATCH_STATE_DIM)
                v_boot = match_critic(bf).view(-1, NUM_PLAYERS)
                pending_rew[f_idx] = buf_rrew[t, f_idx]
                next_val[f_idx] = gamma_round * v_boot
                next_gae[f_idx] = 0.0
                has_boundary[f_idx] = True

        is_l = buf_is_l[t]
        if is_l.any():
            l_idx = torch.nonzero(is_l, as_tuple=False).squeeze(-1)
            lp = buf_player[t, l_idx]
            ok = has_boundary[l_idx, lp]
            if ok.any():
                c_idx = l_idx[ok]
                cp_c = lp[ok]
                r_t = pending_rew[c_idx, cp_c]
                v_t = buf_val[t, c_idx]
                delta = r_t + gamma * next_val[c_idx, cp_c] - v_t
                gae = delta + gamma * gae_lambda * next_gae[c_idx, cp_c]
                adv[t, c_idx] = gae
                ret[t, c_idx] = gae + v_t
                valid_l[t, c_idx] = True
                next_val[c_idx, cp_c] = v_t
                next_gae[c_idx, cp_c] = gae
                pending_rew[c_idx, cp_c] = 0.0

    return mc_feats_list, mc_targets_list


def alloc_buffers(T: int, B: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "obs": torch.zeros((T, B, OBS_DIM), dtype=torch.float16, device=device),
        "oracle": torch.zeros((T, B, ORACLE_DIM), dtype=torch.float16, device=device),
        "mask": torch.zeros((T, B, NUM_ACTIONS), dtype=torch.bool, device=device),
        "act": torch.zeros((T, B), dtype=torch.long, device=device),
        "logp": torch.zeros((T, B), dtype=torch.float32, device=device),
        "val": torch.zeros((T, B), dtype=torch.float32, device=device),
        "belief": torch.full((T, B, NUM_SLOTS_TOTAL), -100, dtype=torch.int8, device=device),
        "player": torch.zeros((T, B), dtype=torch.long, device=device),
        "is_learner": torch.zeros((T, B), dtype=torch.bool, device=device),
        "rdone": torch.zeros((T, B), dtype=torch.bool, device=device),
        "mdone": torch.zeros((T, B), dtype=torch.bool, device=device),
        "rrew": torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device),
        "mrew": torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device),
        "bfeats": torch.zeros((T, B, NUM_PLAYERS, MATCH_STATE_DIM), dtype=torch.float16, device=device),
        "adv": torch.zeros((T, B), dtype=torch.float32, device=device),
        "ret": torch.zeros((T, B), dtype=torch.float32, device=device),
        "valid_learner": torch.zeros((T, B), dtype=torch.bool, device=device),
    }


def train_exploiter(
    base_ckpt: Path,
    run_dir: Path,
    updates: int,
    B: int,
    T: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    from_scratch: bool = False,
    critic_warmup: int = 6,
) -> Path:
    mode_tag = "FROM_SCRATCH" if from_scratch else "WARMSTART+CRITIC_WARMUP"
    print(
        f"\n================ STAGE 1: DEEP RED-TEAM EXPLOITER vs 4x v2 ({updates} updates, {mode_tag}) ================",
        flush=True,
    )
    exp_actor, exp_critic, exp_mc, model_cfg, c_hid, mc_hid = load_full_agent(base_ckpt, device)
    v2_frozen = copy.deepcopy(exp_actor).eval()
    for p in v2_frozen.parameters():
        p.requires_grad_(False)

    if from_scratch:
        exp_actor = CaboActorBeliefNet(**model_cfg).to(device)
        exp_critic = CaboOracleCritic(hidden_dim=c_hid).to(device)
        exp_mc = CaboMatchBoundaryCritic(hidden_dim=mc_hid).to(device)
        critic_warmup = 0

    lr_a0 = 3.0e-4 if from_scratch else 2.2e-4
    lr_c0 = 5.0e-4 if from_scratch else 4.0e-4
    opt_a = torch.optim.AdamW(exp_actor.parameters(), lr=lr_a0, eps=1e-5, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(exp_critic.parameters(), lr=lr_c0, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(exp_mc.parameters(), lr=8e-4, eps=1e-5, weight_decay=1e-4)

    env = CaboVecEnv(num_envs=B, device=device, seed=1001, allow_blind_multi=False)
    env.reset_match(random_start_player=True, late_game_prob=0.35)
    buffers = alloc_buffers(T, B, device)

    best_wr = 0.0
    exp_path = run_dir / ("exploiter_scratch.pt" if from_scratch else "exploiter.pt")
    t0 = time.time()
    use_amp = device.type == "cuda"

    for u in range(1, updates + 1):
        tu = time.time()
        in_warmup = u <= critic_warmup
        frac = max(0.0, (u - critic_warmup - 1) / max(1, updates - critic_warmup - 1))
        lr_s = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_a.param_groups[0]["lr"] = 0.0 if in_warmup else (lr_a0 * lr_s)
        opt_c.param_groups[0]["lr"] = lr_c0 * (1.0 if in_warmup else lr_s)
        ent_c = (0.028 if from_scratch else 0.024) * (1.0 - frac) + 0.0025 * frac

        exp_actor.eval()
        exp_critic.eval()
        exp_mc.eval()
        m_done_cnt = 0
        m_win_sum = 0.0
        stacks_cnt = 0
        r100_cnt = 0

        with torch.no_grad():
            for t in range(T):
                cp = env.current_player
                mask = env.legal_action_mask()
                is_l = cp == 0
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
                        lg, _, _ = exp_actor(obs[li], return_belief=False)
                        vl = exp_critic(obs[li], ora[li])
                    ml = exp_actor.masked_logits(lg.float(), mask[li])
                    al = torch.multinomial(F.softmax(ml, dim=-1), 1).squeeze(-1)
                    actions[li] = al
                    logp[li] = F.log_softmax(ml, dim=-1).gather(1, al.unsqueeze(1)).squeeze(1)
                    val[li] = vl.float()
                    stacks_cnt += int((al >= ACT_STACK_SLOT_BASE).sum().item())

                opp = ~is_l
                if opp.any():
                    oi = torch.nonzero(opp, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg_o, _, _ = v2_frozen(obs[oi], return_belief=False)
                    ml_o = v2_frozen.masked_logits(lg_o.float(), mask[oi])
                    # 80% deterministic v2 (exact eval target!) + 20% mild temp=0.20 for robustness
                    a_det = ml_o.argmax(dim=-1)
                    a_sto = torch.multinomial(F.softmax(ml_o / 0.20, dim=-1), 1).squeeze(-1)
                    actions[oi] = torch.where(oi < int(B * 0.80), a_det, a_sto)

                buffers["act"][t] = actions
                buffers["logp"][t] = logp
                buffers["val"][t] = val

                rd = env.step(actions)
                buffers["rdone"][t] = rd
                buffers["mdone"][t].zero_()
                buffers["rrew"][t].zero_()
                buffers["mrew"][t].zero_()
                if rd.any():
                    ri = torch.nonzero(rd, as_tuple=False).squeeze(-1)
                    buffers["rrew"][t, ri] = compute_round_rewards(env, ri)
                    r100_cnt += int(env.last_hit_100[ri, 0].sum().item())
                    md = rd & env.match_done
                    buffers["mdone"][t] = md
                    if md.any():
                        mi = torch.nonzero(md, as_tuple=False).squeeze(-1)
                        buffers["mrew"][t, mi] = compute_match_rewards(env, mi)
                        m_done_cnt += int(mi.numel())
                        m_win_sum += float(env.match_win_shares[mi, 0].sum().item())
                        env.reset_match(env_mask=md, random_start_player=True, late_game_prob=0.35)
                    ct = rd & (~env.match_done)
                    if ct.any():
                        ci = torch.nonzero(ct, as_tuple=False).squeeze(-1)
                        buffers["bfeats"][t, ci] = env.get_match_state_feats(ci).half()
                        env.start_round(env_mask=ct)

            mc_x, mc_y = compute_gae_exact(buffers, exp_mc, 0.995, 0.92, 0.95, device)

        stats = ppo_update_step(
            exp_actor, exp_critic, exp_mc, None, opt_a, opt_c, opt_mc, buffers, mc_x, mc_y,
            ent_coef=ent_c, rnad_kl_coef=0.0, ppo_epochs=4, minibatch_size=2048,
            clip_eps=0.2, belief_coef=0.05, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )
        sps = (B * T) / max(time.time() - tu, 1e-6)
        if u % 10 == 0 or u == 1 or u == critic_warmup:
            tr_wr = (m_win_sum / max(1, m_done_cnt)) * 100.0
            tag_w = "WARM" if in_warmup else "EXP "
            print(
                f"  [{tag_w} u{u:03d}/{updates}] sps={sps/1e3:4.1f}k/s N={stats['N']//1000}k "
                f"trainWR={tr_wr:5.1f}% stk={stacks_cnt} r100={r100_cnt} | "
                f"vf={stats['vf_loss']:.3f} mc={stats['mc_loss']:.3f} ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f}",
                flush=True,
            )
        if u % 25 == 0 or u == updates:
            ev = evaluate_match_policy(exp_actor, v2_frozen, num_matches=1000, device=device, deterministic=True, seed=5555)
            wr = ev["match_win_rate"]
            print(
                f"  >>> [Exp EVAL u{u:03d}] vs 4x v2_champion (1000m): WR={wr*100:5.2f}% "
                f"(rk {ev['match_avg_rank']:.3f}, Pen {ev['avg_round_score']:.2f}/{ev['opp_avg_round_score']:.2f}, "
                f"100->50={ev['reset_100_rate']*100:4.1f}%)",
                flush=True,
            )
            if wr > best_wr:
                best_wr = wr
                torch.save(
                    {
                        "update": u,
                        "model_cfg": model_cfg,
                        "critic_hidden": c_hid,
                        "match_critic_hidden": mc_hid,
                        "actor": exp_actor.state_dict(),
                        "critic": exp_critic.state_dict(),
                        "match_critic": exp_mc.state_dict(),
                        "wr_vs_v2": wr,
                    },
                    exp_path,
                )

    print(f"[Stage 1 Done in {(time.time()-t0)/60:.1f}m] Best Exploiter vs 4x v2_champion = {best_wr*100:.2f}% -> {exp_path}", flush=True)
    return exp_path


def train_v25_nash(
    base_ckpt: Path,
    exploiter_path: Path,
    run_dir: Path,
    updates: int,
    B: int,
    T: int,
    eval_interval: int,
    eval_matches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Path:
    print(f"\n================ STAGE 2: TRAIN v2.5 (60% 5-SEAT SELF-PLAY + EXPLOITER + R-NaD, {updates} updates) ================", flush=True)
    actor, critic, match_critic, model_cfg, c_hid, mc_hid = load_full_agent(base_ckpt, device)
    v2_anchor = copy.deepcopy(actor).eval()
    for p in v2_anchor.parameters():
        p.requires_grad_(False)

    exp_ckpt = torch.load(exploiter_path, map_location=device, weights_only=False)
    exploiter_model = CaboActorBeliefNet.from_checkpoint(exp_ckpt, device)
    for p in exploiter_model.parameters():
        p.requires_grad_(False)

    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    pool = OpponentPool(max_size=10, model_cfg=model_cfg, device=device)
    pool.add_snapshot(v2_anchor, 0)  # Permanently anchor v2_champion at index 0!

    suite = make_benchmark_suite()
    bench_list = list(suite.values())
    eval_mix_top4 = [suite["pair_info"], suite["snipe_hunter"], suite["disruptor"], suite["pair_shark"]]
    eval_mix_hyb = [suite["pair_info"], suite["pure_card"], suite["rush_cabo"], v2_anchor]

    opt_a = torch.optim.AdamW(actor.parameters(), lr=1.2e-4, eps=1e-5, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=2.5e-4, eps=1e-5, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=5e-4, eps=1e-5, weight_decay=1e-4)

    env = CaboVecEnv(num_envs=B, device=device, seed=2025, allow_blind_multi=False)
    env.reset_match(random_start_player=True, late_game_prob=0.35)
    buffers = alloc_buffers(T, B, device)
    rng = np.random.default_rng(2025)

    metrics_path = run_dir / "metrics_v25.jsonl"
    best_score = -1.0
    best_path = run_dir / "best_v25.pt"
    latest_path = run_dir / "latest_v25.pt"
    t0 = time.time()
    use_amp = device.type == "cuda"

    for u in range(1, updates + 1):
        tu = time.time()
        frac = (u - 1) / max(1, updates - 1)
        lr_s = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt_a.param_groups[0]["lr"] = 1.2e-4 * lr_s
        opt_c.param_groups[0]["lr"] = 2.5e-4 * lr_s
        ent_c = 0.008 + (0.002 - 0.008) * frac

        # Periodic R-NaD reference sync every 25 updates
        if u > 1 and (u - 1) % 25 == 0:
            ref_actor = copy.deepcopy(actor).eval()
            for p_ref in ref_actor.parameters():
                p_ref.requires_grad_(False)

        # Sample historical pool opponent & 4 random benchmark archetypes for anti-forgetting mix
        pfsp_idx, pfsp_model = pool.sample_opponent(rng)
        mix_idx = rng.choice(len(bench_list), size=4, replace=False)
        mix_bots: list[BaseBot] = [bench_list[int(i)] for i in mix_idx]

        # Table split (B=2048):
        # 60% 5-seat Pure Self-Play (0), 15% Exploiter Defense (1), 15% Historical Pool (2), 10% Mixed Benchmarks (3)
        n_sp = int(B * 0.60)
        n_ex = int(B * 0.15)
        n_pl = int(B * 0.15)
        table_modes = torch.zeros(B, dtype=torch.long, device=device)
        table_modes[n_sp : n_sp + n_ex] = 1
        table_modes[n_sp + n_ex : n_sp + n_ex + n_pl] = 2
        table_modes[n_sp + n_ex + n_pl :] = 3

        is_sp = table_modes == 0
        is_ex = table_modes == 1
        is_pl = table_modes == 2
        is_mx = table_modes == 3

        actor.eval()
        critic.eval()
        match_critic.eval()
        ex_done, ex_wins = 0, 0.0
        pl_done, pl_wins = 0, 0.0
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

                opp_ex = (~is_l) & is_ex
                if opp_ex.any():
                    ei = torch.nonzero(opp_ex, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg_e, _, _ = exploiter_model(obs[ei], return_belief=False)
                    ml_e = exploiter_model.masked_logits(lg_e.float(), mask[ei])
                    actions[ei] = torch.multinomial(F.softmax(ml_e / 0.5, dim=-1), 1).squeeze(-1)

                opp_pl = (~is_l) & is_pl
                if opp_pl.any():
                    pi = torch.nonzero(opp_pl, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg_p, _, _ = pfsp_model(obs[pi], return_belief=False)
                    ml_p = pfsp_model.masked_logits(lg_p.float(), mask[pi])
                    actions[pi] = torch.multinomial(F.softmax(ml_p, dim=-1), 1).squeeze(-1)

                opp_mx = (~is_l) & is_mx
                if opp_mx.any():
                    for seat_k in range(1, NUM_PLAYERS):
                        sel_s = opp_mx & (cp == seat_k)
                        if sel_s.any():
                            a_b = mix_bots[seat_k - 1].act(env, mask)
                            actions = torch.where(sel_s, a_b, actions)

                buffers["act"][t] = actions
                buffers["logp"][t] = logp
                buffers["val"][t] = val

                rd = env.step(actions)
                buffers["rdone"][t] = rd
                buffers["mdone"][t].zero_()
                buffers["rrew"][t].zero_()
                buffers["mrew"][t].zero_()
                if rd.any():
                    ri = torch.nonzero(rd, as_tuple=False).squeeze(-1)
                    buffers["rrew"][t, ri] = compute_round_rewards(env, ri)
                    r100_cnt += int(env.last_hit_100[ri, 0].sum().item())
                    md = rd & env.match_done
                    buffers["mdone"][t] = md
                    if md.any():
                        mi = torch.nonzero(md, as_tuple=False).squeeze(-1)
                        buffers["mrew"][t, mi] = compute_match_rewards(env, mi)
                        m_ex = md & is_ex
                        if m_ex.any():
                            ex_done += int(m_ex.sum().item())
                            ex_wins += float(env.match_win_shares[m_ex, 0].sum().item())
                        m_pl = md & is_pl
                        if m_pl.any():
                            pl_done += int(m_pl.sum().item())
                            pl_wins += float(env.match_win_shares[m_pl, 0].sum().item())
                        env.reset_match(env_mask=md, random_start_player=True, late_game_prob=0.35)
                    ct = rd & (~env.match_done)
                    if ct.any():
                        ci = torch.nonzero(ct, as_tuple=False).squeeze(-1)
                        buffers["bfeats"][t, ci] = env.get_match_state_feats(ci).half()
                        env.start_round(env_mask=ct)

            mc_x, mc_y = compute_gae_exact(buffers, match_critic, 0.995, 0.92, 0.95, device)

        if pl_done >= 10:
            pool.update_wr(pfsp_idx, pl_wins / pl_done)

        stats = ppo_update_step(
            actor, critic, match_critic, ref_actor, opt_a, opt_c, opt_mc, buffers, mc_x, mc_y,
            ent_coef=ent_c, rnad_kl_coef=0.015, ppo_epochs=3, minibatch_size=4096,
            clip_eps=0.2, belief_coef=0.06, local_vf_coef=0.05, max_grad_norm=1.0,
            device=device, amp_dtype=amp_dtype,
        )

        if u % 20 == 0:
            pool.add_snapshot(actor, u)

        sps = (B * T) / max(time.time() - tu, 1e-6)
        row = {
            "update": u,
            "samples": stats["N"],
            "sps": round(sps, 1),
            "stacks": stacks_cnt,
            "r100": r100_cnt,
            "vf_loss": round(stats["vf_loss"], 4),
            "mc_loss": round(stats["mc_loss"], 4),
            "entropy": round(stats["entropy"], 4),
            "approx_kl": round(stats["approx_kl"], 4),
            "rnad_kl": round(stats["rnad_kl"], 4),
            "elapsed_s": round(time.time() - t0, 1),
        }

        if u % eval_interval == 0 or u == updates:
            ev_v2 = evaluate_match_policy(actor, v2_anchor, num_matches=eval_matches, device=device, deterministic=True, seed=9001)
            ev_ex = evaluate_match_policy(actor, exploiter_model, num_matches=eval_matches, device=device, deterministic=True, seed=9002)
            ev_pi = evaluate_match_policy(actor, suite["pair_info"], num_matches=eval_matches, device=device, deterministic=True, seed=9003, eval_belief=True)
            ev_pc = evaluate_match_policy(actor, suite["pure_card"], num_matches=eval_matches, device=device, deterministic=True, seed=9004)
            ev_m4 = evaluate_mixed_match_table(actor, eval_mix_top4, num_matches=eval_matches, device=device, deterministic=True, seed=9005)
            ev_mh = evaluate_mixed_match_table(actor, eval_mix_hyb, num_matches=eval_matches, device=device, deterministic=True, seed=9006)

            w_v2 = ev_v2["match_win_rate"]
            w_ex = ev_ex["match_win_rate"]
            w_pi = ev_pi["match_win_rate"]
            w_pc = ev_pc["match_win_rate"]
            w_m4 = ev_m4["match_win_rate"]
            w_mh = ev_mh["match_win_rate"]
            comp = 0.30 * w_v2 + 0.25 * w_ex + 0.20 * min(w_pi, w_m4) + 0.25 * ((w_pi + w_pc + w_m4 + w_mh) / 4.0)

            row.update({
                "wr_v2": round(w_v2, 4),
                "wr_exploiter": round(w_ex, 4),
                "wr_pair_info": round(w_pi, 4),
                "wr_pure_card": round(w_pc, 4),
                "wr_mix_top4": round(w_m4, 4),
                "wr_mix_hybrid": round(w_mh, 4),
                "rst_pair_info": round(ev_pi["reset_100_rate"], 4),
                "belief_acc": round(ev_pi.get("belief_top1_acc", 0.0), 4),
                "comp_score": round(comp, 4),
            })

            payload = {
                "update": 240 + u,
                "v25_update": u,
                "model_cfg": model_cfg,
                "critic_hidden": c_hid,
                "match_critic_hidden": mc_hid,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "eval_v25": row,
            }
            torch.save(payload, latest_path)
            if comp > best_score:
                best_score = comp
                torch.save(payload, best_path)

            print(
                f"[v2.5 U{u:03d}/{updates}] sps={sps/1e3:4.1f}k/s N={stats['N']//1000}k | "
                f"vs4v2={w_v2*100:5.2f}% vs4Exp={w_ex*100:5.2f}% | "
                f"pair={w_pi*100:5.2f}% pure={w_pc*100:5.2f}% top4={w_m4*100:5.2f}% hyb={w_mh*100:5.2f}% | "
                f"100->50={ev_pi['reset_100_rate']*100:4.1f}% Bel={row['belief_acc']*100:4.1f}% score={comp*100:5.2f}%",
                flush=True,
            )
        elif u % 10 == 0 or u == 1:
            ex_str = f"{ex_wins/ex_done*100:4.1f}%" if ex_done > 0 else " n/a "
            print(
                f"  u{u:03d}/{updates} sps={sps/1e3:4.1f}k/s N={stats['N']//1000}k stacks={stacks_cnt} "
                f"exWR={ex_str} | vf={stats['vf_loss']:.3f} ent={stats['entropy']:.3f} "
                f"kl={stats['approx_kl']:.4f} rnad={stats['rnad_kl']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"[Stage 2 Done in {(time.time()-t0)/60:.1f}m] Best v2.5 score={best_score*100:.2f}% -> {best_path}", flush=True)
    return best_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, default="both", choices=["exploiter_only", "nash_only", "both"])
    p.add_argument("--base-ckpt", type=str, default="runs/cabo5_100pt_v2/champion.pt")
    p.add_argument("--exploiter-ckpt", type=str, default="")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v25")
    p.add_argument("--exp-updates", type=int, default=200)
    p.add_argument("--exp-from-scratch", action="store_true")
    p.add_argument("--nash-updates", type=int, default=180)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--eval-interval", type=int, default=45)
    p.add_argument("--eval-matches", type=int, default=600)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    run_dir = Path("runs") / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path(args.base_ckpt)

    exp_path = Path(args.exploiter_ckpt) if args.exploiter_ckpt else (run_dir / "exploiter.pt")
    if args.stage in ("exploiter_only", "both"):
        exp_path = train_exploiter(
            base_ckpt, run_dir, args.exp_updates, args.num_envs, args.rollout_steps,
            device, amp_dtype, from_scratch=args.exp_from_scratch,
        )
    if args.stage in ("nash_only", "both"):
        train_v25_nash(
            base_ckpt, exp_path, run_dir, args.nash_updates, args.num_envs, args.rollout_steps,
            args.eval_interval, args.eval_matches, device, amp_dtype,
        )


if __name__ == "__main__":
    main()
