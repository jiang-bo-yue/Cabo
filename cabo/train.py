"""GPU-vectorized Multi-Archetype League RL Trainer (v2) for 5-Player 100-Point Cabo.

Upgrades over v1:
- 41-action space with 1-step atomic known-pair/triple stacking (ACT_STACK_SLOT_BASE 35..40)
- 964-dim observation with exact legal 100->50 sniping features
- Warmstart from the 5-rule PairInfoBot + SnipeHunterBot champions (instead of weak HeuristicBot)
- Adaptive PFSP League against ALL 7 diverse strong benchmark archetypes + Self-Play + Historical Pool
- Saves `best_all_bench.pt` maximizing worst-case & mean MatchWR across ALL 7 benchmarks!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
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
from cabo.vec_env import CaboVecEnv


@dataclass
class TrainConfig:
    exp_name: str = "cabo5_100pt_v2"
    device: str = "cuda"
    seed: int = 42

    # Vectorized GPU rollout (B=2048, T=96 -> 196k env steps/update)
    num_envs: int = 2048
    rollout_steps: int = 96
    total_updates: int = 240
    curriculum_updates: int = 50
    late_game_reset_prob: float = 0.35  # Rich endgame & 100->50 sniping exposure

    # Warmstart from top 5-rule champions (PairInfo + PureCard + SnipeHunter + Disruptor)
    bc_iters: int = 12
    bc_lr: float = 1e-3
    bc_ent_coef: float = 0.12

    # Model (slightly wider trunk for richer 7-benchmark multi-style play)
    d_slot: int = 64
    d_model: int = 256
    n_slot_layers: int = 2
    n_heads: int = 4
    critic_hidden: int = 384
    match_critic_hidden: int = 128

    # PPO / Multi-Round GAE
    gamma: float = 0.995
    gamma_round: float = 0.92
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 3
    minibatch_size: int = 4096
    lr_actor: float = 2.5e-4
    lr_critic: float = 5e-4
    min_lr_ratio: float = 0.15
    ent_coef_start: float = 0.015
    ent_coef_end: float = 0.0025
    belief_coef: float = 0.06
    local_vf_coef: float = 0.05
    max_grad_norm: float = 1.0

    # R-NaD style KL anchor (active in Phase B)
    rnad_kl_coef: float = 0.012
    rnad_sync_interval: int = 20

    # League / PFSP
    pool_max_size: int = 12
    pool_save_interval: int = 15
    eval_interval: int = 20
    eval_matches: int = 600
    resume: str = ""


def compute_round_rewards(env: CaboVecEnv, r_idx: torch.Tensor) -> torch.Tensor:
    """Zero-sum per-round reward minimizing penalty score & strongly rewarding exact 100->50 resets!"""
    eff_delta = env.last_effective_deltas[r_idx].float()
    mean_delta = eff_delta.mean(dim=-1, keepdim=True)
    return ((mean_delta - eff_delta) / 10.0).clamp(-3.5, 6.0)


def compute_match_rewards(env: CaboVecEnv, md_idx: torch.Tensor) -> torch.Tensor:
    """Zero-sum match-end reward maximizing 100-pt match win rate (lowest cumulative score)."""
    m_wins = env.match_win_shares[md_idx]
    cum = env.cum_scores[md_idx].float()
    mean_cum = cum.mean(dim=-1, keepdim=True)
    r_win = 4.5 * (m_wins - 0.2)
    r_gap = 0.5 * ((mean_cum - cum) / 25.0).clamp(-2.0, 2.0)
    return r_win + r_gap


class OpponentPool:
    """Historical RL checkpoints with PFSP weights."""

    def __init__(self, max_size: int, model_cfg: dict, device: torch.device):
        self.max_size = max_size
        self.model_cfg = model_cfg
        self.device = device
        self.entries: list[dict] = []
        self._active_model = CaboActorBeliefNet(**model_cfg).to(device)
        self._active_model.eval()
        self._active_idx: int = -1

    def __len__(self) -> int:
        return len(self.entries)

    def add_snapshot(self, actor: CaboActorBeliefNet, update: int) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        self.entries.append({"update": update, "state_dict": sd, "wr": 0.20})
        if len(self.entries) > self.max_size:
            self.entries.pop(1 if len(self.entries) > 2 else 0)

    def sample_opponent(self, rng: np.random.Generator) -> tuple[int, CaboActorBeliefNet]:
        wrs = np.array([e["wr"] for e in self.entries], dtype=np.float64)
        weights = np.clip(1.0 - wrs, 0.05, 1.0) ** 2
        probs = weights / weights.sum()
        idx = int(rng.choice(len(self.entries), p=probs))
        if idx != self._active_idx:
            self._active_model.load_state_dict(self.entries[idx]["state_dict"])
            self._active_model.eval()
            self._active_idx = idx
        return idx, self._active_model

    def update_wr(self, idx: int, batch_wr: float, ema: float = 0.3) -> None:
        if 0 <= idx < len(self.entries):
            old = self.entries[idx]["wr"]
            self.entries[idx]["wr"] = (1.0 - ema) * old + ema * batch_wr


class BenchmarkLeague:
    """Adaptive PFSP scheduler over the 7 diverse strong rule benchmarks."""

    def __init__(self, suite: dict[str, BaseBot]):
        self.names = list(suite.keys())
        self.bots = [suite[k] for k in self.names]
        # Track EMA match win rate of learner vs 4 copies of each benchmark
        self.wrs = np.full(len(self.names), 0.20, dtype=np.float64)

    def sample_four(self, rng: np.random.Generator) -> list[int]:
        """Sample 4 distinct archetypes: 2 hardest via PFSP + 2 diverse random, then shuffle seats."""
        hardness = np.clip(0.50 - self.wrs, 0.05, 0.50) ** 2.5
        probs = hardness / hardness.sum()
        hard2 = list(rng.choice(len(self.names), size=2, replace=False, p=probs))
        rem = [i for i in range(len(self.names)) if i not in hard2]
        extra2 = list(rng.choice(rem, size=min(2, len(rem)), replace=False))
        chosen = [int(x) for x in (hard2 + extra2)]
        rng.shuffle(chosen)
        return chosen

    def update_wr(self, idx: int, wr: float, ema: float = 0.35) -> None:
        self.wrs[idx] = (1.0 - ema) * self.wrs[idx] + ema * wr


def run_bc_warmstart(
    actor: CaboActorBeliefNet,
    critic: CaboOracleCritic,
    match_critic: CaboMatchBoundaryCritic,
    env: CaboVecEnv,
    suite: dict[str, BaseBot],
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """BC + Belief + Oracle/Match Critic warmstart from our top 5-rule champions."""
    if cfg.bc_iters <= 0:
        return
    t0 = time.time()
    teachers = [suite["pair_info"], suite["pure_card"], suite["snipe_hunter"], suite["disruptor"]]
    opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.bc_lr, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.bc_lr, weight_decay=1e-4)
    opt_mc = torch.optim.AdamW(match_critic.parameters(), lr=1e-3, weight_decay=1e-4)

    B = env.num_envs
    T = 64
    buf_obs = torch.zeros((T, B, OBS_DIM), dtype=torch.float16, device=device)
    buf_ora = torch.zeros((T, B, ORACLE_DIM), dtype=torch.float16, device=device)
    buf_mask = torch.zeros((T, B, NUM_ACTIONS), dtype=torch.bool, device=device)
    buf_act = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_bel = torch.full((T, B, NUM_SLOTS_TOTAL), -100, dtype=torch.int8, device=device)
    buf_player = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_rdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_mdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_rrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_mrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_bfeats = torch.zeros((T, B, NUM_PLAYERS, MATCH_STATE_DIM), dtype=torch.float16, device=device)

    print(
        f"[Warmstart] Running {cfg.bc_iters} BC+Belief+Critic iters from PairInfo/SnipeHunter/Disruptor (B={B}, T={T})...",
        flush=True,
    )
    for it in range(1, cfg.bc_iters + 1):
        teacher = teachers[(it - 1) % len(teachers)]
        with torch.no_grad():
            for t in range(T):
                mask = env.legal_action_mask()
                buf_obs[t] = env.get_obs().half()
                buf_ora[t] = env.get_oracle().half()
                buf_mask[t] = mask
                buf_bel[t] = env.get_belief_targets().to(torch.int8)
                buf_player[t] = env.current_player
                act = teacher.act(env, mask)
                buf_act[t] = act

                rd = env.step(act)
                buf_rdone[t] = rd
                buf_mdone[t].zero_()
                buf_rrew[t].zero_()
                buf_mrew[t].zero_()
                if rd.any():
                    r_idx = torch.nonzero(rd, as_tuple=False).squeeze(-1)
                    buf_rrew[t, r_idx] = compute_round_rewards(env, r_idx)
                    md = rd & env.match_done
                    buf_mdone[t] = md
                    if md.any():
                        md_idx = torch.nonzero(md, as_tuple=False).squeeze(-1)
                        buf_mrew[t, md_idx] = compute_match_rewards(env, md_idx)
                        env.reset_match(
                            env_mask=md, random_start_player=True, late_game_prob=cfg.late_game_reset_prob
                        )
                    cont = rd & (~env.match_done)
                    if cont.any():
                        c_idx = torch.nonzero(cont, as_tuple=False).squeeze(-1)
                        buf_bfeats[t, c_idx] = env.get_match_state_feats(c_idx).half()
                        env.start_round(env_mask=cont)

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
                    running_r[cr_t] = buf_rrew[t, cr_t] + cfg.gamma_round * running_r[cr_t]
                    has_term[cr_t] = True
                p_t = buf_player[t]
                ret[t] = running_r[ar, p_t]
                valid_ret[t] = has_term[ar, p_t]
                running_r[ar, p_t] *= cfg.gamma

        if mc_x_list:
            match_critic.train()
            mcx = torch.cat(mc_x_list, dim=0)
            mcy = torch.cat(mc_y_list, dim=0)
            for _ in range(3):
                mcl = F.smooth_l1_loss(match_critic(mcx), mcy)
                opt_mc.zero_grad(set_to_none=True)
                mcl.backward()
                opt_mc.step()

        f_obs = buf_obs.reshape(-1, OBS_DIM)
        f_ora = buf_ora.reshape(-1, ORACLE_DIM)
        f_mask = buf_mask.reshape(-1, NUM_ACTIONS)
        f_act = buf_act.reshape(-1)
        f_bel = buf_bel.reshape(-1, NUM_SLOTS_TOTAL).long()
        f_ret = ret.reshape(-1)
        f_vret = valid_ret.reshape(-1)

        actor.train()
        critic.train()
        N = f_act.shape[0]
        perm = torch.randperm(N, device=device)
        bc_losses, bel_losses, vf_losses, ents = [], [], [], []
        for s in range(0, N, cfg.minibatch_size):
            mb = perm[s : s + cfg.minibatch_size]
            mo = f_obs[mb].float()
            mor = f_ora[mb].float()
            mm = f_mask[mb]
            ma = f_act[mb]
            mbel = f_bel[mb]
            mret = f_ret[mb]
            mv = f_vret[mb]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, local_v, b_logits = actor(mo, return_belief=True)
                ov = critic(mo, mor)

            m_logits = actor.masked_logits(logits.float(), mm)
            lp_all = F.log_softmax(m_logits, dim=-1)
            probs = lp_all.exp()
            safe_lp = torch.where(mm, lp_all, torch.zeros_like(lp_all))
            ent = -(probs * safe_lp).sum(dim=-1).mean()

            bc_loss = F.nll_loss(lp_all, ma)
            bel_loss = F.cross_entropy(b_logits.float().reshape(-1, 14), mbel.reshape(-1), ignore_index=-100)
            lv_loss = F.smooth_l1_loss(local_v.float()[mv], mret[mv]) if mv.any() else torch.tensor(0.0, device=device)
            a_loss = bc_loss - cfg.bc_ent_coef * ent + 0.15 * bel_loss + 0.05 * lv_loss

            opt_a.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_a.step()

            if mv.any():
                c_loss = F.smooth_l1_loss(ov.float()[mv], mret[mv])
                opt_c.zero_grad(set_to_none=True)
                c_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
                vf_losses.append(float(c_loss.item()))

            bc_losses.append(float(bc_loss.item()))
            bel_losses.append(float(bel_loss.item()))
            ents.append(float(ent.item()))

        if it == cfg.bc_iters or it % 2 == 0:
            print(
                f"  [BC {it:02d}/{cfg.bc_iters} ({teacher.name:12s})] bc_nll={np.mean(bc_losses):.3f} "
                f"ent={np.mean(ents):.3f} bel_nll={np.mean(bel_losses):.3f} vf={np.mean(vf_losses):.3f}",
                flush=True,
            )

    del buf_obs, buf_ora, buf_mask, buf_act, buf_bel, f_obs, f_ora, f_mask, f_act, f_bel
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mp = evaluate_match_policy(actor, suite["pair_info"], num_matches=500, device=device, deterministic=True)
    mh = evaluate_match_policy(actor, suite["heuristic"], num_matches=500, device=device, deterministic=True)
    print(
        f"[Warmstart Done in {time.time()-t0:.1f}s] vs4PairInfo WR={mp['match_win_rate']*100:5.2f}% "
        f"(100->50={mp['reset_100_rate']*100:4.1f}%) | vs4Heur WR={mh['match_win_rate']*100:5.2f}% "
        f"(100->50={mh['reset_100_rate']*100:4.1f}%)",
        flush=True,
    )


def train(cfg: TrainConfig) -> Path:
    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(cfg.device if use_cuda else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(16, max(1, (os.cpu_count() or 8) // 2)))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    run_dir = Path("runs") / cfg.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    model_cfg = {
        "d_slot": cfg.d_slot,
        "d_model": cfg.d_model,
        "n_slot_layers": cfg.n_slot_layers,
        "n_heads": cfg.n_heads,
        "enable_atomic_stack": True,
    }
    actor = CaboActorBeliefNet(**model_cfg).to(device)
    critic = CaboOracleCritic(hidden_dim=cfg.critic_hidden).to(device)
    match_critic = CaboMatchBoundaryCritic(hidden_dim=cfg.match_critic_hidden).to(device)
    ref_actor: CaboActorBeliefNet | None = None

    suite = make_benchmark_suite()
    league = BenchmarkLeague(suite)

    n_actor_params = sum(p.numel() for p in actor.parameters())
    n_critic_params = sum(p.numel() for p in critic.parameters())
    print(
        f"[CaboRL v2 League (7 Benchmarks + AtomicStack + Snipe100)] device={device} "
        f"actor={n_actor_params/1e6:.2f}M critic={n_critic_params/1e6:.2f}M "
        f"B={cfg.num_envs} T={cfg.rollout_steps} updates={cfg.total_updates}",
        flush=True,
    )

    env = CaboVecEnv(num_envs=cfg.num_envs, device=device, seed=cfg.seed, allow_blind_multi=False)
    env.reset_match(random_start_player=True, late_game_prob=cfg.late_game_reset_prob)

    start_update = 1
    best_league_score = 0.0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        if "match_critic" in ckpt:
            match_critic.load_state_dict(ckpt["match_critic"])
        start_update = int(ckpt.get("update", 0)) + 1
        best_league_score = float(ckpt.get("best_league_score", 0.0))
        print(f"Resumed from {cfg.resume} at update {start_update}")
    else:
        run_bc_warmstart(actor, critic, match_critic, env, suite, cfg, device, amp_dtype)
        env.reset_match(random_start_player=True, late_game_prob=cfg.late_game_reset_prob)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=cfg.lr_actor, eps=1e-5, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=cfg.lr_critic, eps=1e-5, weight_decay=1e-4)
    opt_mcritic = torch.optim.AdamW(match_critic.parameters(), lr=1e-3, eps=1e-5, weight_decay=1e-4)

    pool = OpponentPool(cfg.pool_max_size, model_cfg, device)
    if start_update > cfg.curriculum_updates:
        pool.add_snapshot(actor, start_update - 1)
        ref_actor = copy.deepcopy(actor).eval()

    # Load veteran RL_v1 checkpoint (if available) for hybrid mixed-combination tables & eval
    rl_v1_model: CaboActorBeliefNet | None = None
    v1_path = Path("runs/cabo5_100pt_v1/best_heuristic.pt")
    if v1_path.exists():
        v1_ckpt = torch.load(v1_path, map_location=device, weights_only=False)
        rl_v1_model = CaboActorBeliefNet.from_checkpoint(v1_ckpt, device)
        print(f"[League] Loaded veteran RL_v1 from {v1_path} for mixed-combination training & eval!", flush=True)

    # 3 canonical heterogeneous mixed-combination tables for periodic evaluation
    eval_mixed_tables: dict[str, list[BaseBot | CaboActorBeliefNet]] = {
        "mix_top4": [suite["pair_info"], suite["snipe_hunter"], suite["disruptor"], suite["pair_shark"]],
        "mix_tempo": [suite["pure_card"], suite["rush_cabo"], suite["safe_cabo"], suite["snipe_hunter"]],
        "mix_hybrid": [
            suite["pair_info"],
            suite["pure_card"],
            suite["rush_cabo"],
            rl_v1_model if rl_v1_model is not None else suite["disruptor"],
        ],
    }

    B = cfg.num_envs
    T = cfg.rollout_steps

    buf_obs = torch.zeros((T, B, OBS_DIM), dtype=torch.float16, device=device)
    buf_oracle = torch.zeros((T, B, ORACLE_DIM), dtype=torch.float16, device=device)
    buf_mask = torch.zeros((T, B, NUM_ACTIONS), dtype=torch.bool, device=device)
    buf_act = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_belief = torch.full((T, B, NUM_SLOTS_TOTAL), -100, dtype=torch.int8, device=device)
    buf_player = torch.zeros((T, B), dtype=torch.long, device=device)
    buf_is_learner = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_rdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_mdone = torch.zeros((T, B), dtype=torch.bool, device=device)
    buf_rrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_mrew = torch.zeros((T, B, NUM_PLAYERS), dtype=torch.float32, device=device)
    buf_bfeats = torch.zeros((T, B, NUM_PLAYERS, MATCH_STATE_DIM), dtype=torch.float16, device=device)

    metrics_path = run_dir / "metrics.jsonl"
    total_env_steps = (start_update - 1) * B * T
    t_start = time.time()

    for update in range(start_update, cfg.total_updates + 1):
        t_u0 = time.time()
        frac = (update - 1) / max(1, cfg.total_updates - 1)
        lr_scale = cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * frac))
        for pg in opt_actor.param_groups:
            pg["lr"] = cfg.lr_actor * lr_scale
        for pg in opt_critic.param_groups:
            pg["lr"] = cfg.lr_critic * lr_scale

        ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac
        in_phase_b = update > cfg.curriculum_updates

        if in_phase_b and (ref_actor is None or (update - cfg.curriculum_updates) % cfg.rnad_sync_interval == 1):
            ref_actor = copy.deepcopy(actor).eval()
            for p_ref in ref_actor.parameters():
                p_ref.requires_grad_(False)

        pfsp_idx = -1
        pfsp_model: CaboActorBeliefNet | None = None
        if in_phase_b and len(pool) > 0:
            pfsp_idx, pfsp_model = pool.sample_opponent(rng)

        # Sample 4 diverse archetypes via adaptive PFSP (2 hardest + 2 random, shuffled)
        mix_indices = league.sample_four(rng)
        b1_idx = mix_indices[0]
        bot1 = league.bots[b1_idx]
        mix_agents: list[BaseBot | CaboActorBeliefNet] = [league.bots[i] for i in mix_indices]
        # Inject RL opponent into Seat 4 of mixed tables frequently so learner masters hybrid RL+Rule tables!
        if in_phase_b and pfsp_model is not None and rng.random() < 0.50:
            mix_agents[3] = pfsp_model
        elif rl_v1_model is not None and rng.random() < 0.30:
            mix_agents[3] = rl_v1_model

        # Table allocation (B=2048 parallel 5-player matches):
        # Phase A: 30% 5-seat Self-Play, 25% Hardest Homogeneous Bench, 45% Heterogeneous Mixed-Combo!
        # Phase B: 30% 5-seat Self-Play, 20% Historical RL PFSP, 18% Hardest Homogeneous, 32% Heterogeneous Mixed-Combo!
        table_modes = torch.zeros(B, dtype=torch.long, device=device)
        if not in_phase_b or pfsp_model is None:
            n_sp = int(B * 0.30)
            n_b1 = int(B * 0.25)
            table_modes[n_sp : n_sp + n_b1] = 1
            table_modes[n_sp + n_b1 :] = 2
        else:
            n_sp = int(B * 0.30)
            n_pf = int(B * 0.20)
            n_b1 = int(B * 0.18)
            table_modes[n_sp : n_sp + n_pf] = 3
            table_modes[n_sp + n_pf : n_sp + n_pf + n_b1] = 1
            table_modes[n_sp + n_pf + n_b1 :] = 2

        is_sp_table = table_modes == 0
        is_b1_table = table_modes == 1
        is_mix_table = table_modes == 2
        is_pfsp_table = table_modes == 3

        # --- 1. GPU VECTORIZED MULTI-ROUND ROLLOUT ---
        actor.eval()
        critic.eval()
        match_critic.eval()
        pfsp_m_done, pfsp_m_wins = 0, 0.0
        b1_m_done, b1_m_wins = 0, 0.0
        mix_m_done, mix_m_wins = 0, 0.0
        rounds_finished = 0
        matches_finished = 0
        learner_atomic_stacks = 0
        learner_100_resets = 0

        with torch.no_grad():
            for t in range(T):
                cp = env.current_player
                mask = env.legal_action_mask()
                is_learner = is_sp_table | (cp == 0)

                obs = env.get_obs()
                oracle = env.get_oracle()
                belief_t = env.get_belief_targets()

                buf_obs[t] = obs.half()
                buf_oracle[t] = oracle.half()
                buf_mask[t] = mask
                buf_belief[t] = belief_t.to(torch.int8)
                buf_player[t] = cp
                buf_is_learner[t] = is_learner

                actions = torch.zeros(B, dtype=torch.long, device=device)
                logp = torch.zeros(B, dtype=torch.float32, device=device)
                val = torch.zeros(B, dtype=torch.float32, device=device)

                if is_learner.any():
                    l_idx = torch.nonzero(is_learner, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits_l, _, _ = actor(obs[l_idx], return_belief=False)
                        val_l = critic(obs[l_idx], oracle[l_idx])
                    m_logits = actor.masked_logits(logits_l.float(), mask[l_idx])
                    probs = F.softmax(m_logits, dim=-1)
                    a_l = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    lp_l = F.log_softmax(m_logits, dim=-1).gather(1, a_l.unsqueeze(1)).squeeze(1)
                    actions[l_idx] = a_l
                    logp[l_idx] = lp_l
                    val[l_idx] = val_l.float()
                    learner_atomic_stacks += int((a_l >= ACT_STACK_SLOT_BASE).sum().item())

                opp_b1 = (~is_learner) & is_b1_table
                if opp_b1.any():
                    a_b1 = bot1.act(env, mask)
                    actions = torch.where(opp_b1, a_b1, actions)

                opp_mix = (~is_learner) & is_mix_table
                if opp_mix.any():
                    for seat_k in range(1, NUM_PLAYERS):
                        sel_s = opp_mix & (cp == seat_k)
                        if not sel_s.any():
                            continue
                        m_agent = mix_agents[seat_k - 1]
                        if isinstance(m_agent, CaboActorBeliefNet):
                            s_idx = torch.nonzero(sel_s, as_tuple=False).squeeze(-1)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                logits_m, _, _ = m_agent(obs[s_idx], return_belief=False)
                            m_logits_m = m_agent.masked_logits(logits_m.float(), mask[s_idx])
                            actions[s_idx] = torch.multinomial(F.softmax(m_logits_m, dim=-1), 1).squeeze(-1)
                        else:
                            a_m = m_agent.act(env, mask)
                            actions = torch.where(sel_s, a_m, actions)

                opp_pfsp = (~is_learner) & is_pfsp_table
                if opp_pfsp.any() and pfsp_model is not None:
                    p_idx = torch.nonzero(opp_pfsp, as_tuple=False).squeeze(-1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits_p, _, _ = pfsp_model(obs[p_idx], return_belief=False)
                    m_logits_p = pfsp_model.masked_logits(logits_p.float(), mask[p_idx])
                    a_p = torch.multinomial(F.softmax(m_logits_p, dim=-1), 1).squeeze(-1)
                    actions[p_idx] = a_p

                buf_act[t] = actions
                buf_logp[t] = logp
                buf_val[t] = val

                newly_rd = env.step(actions)
                buf_rdone[t] = newly_rd
                buf_mdone[t].zero_()
                buf_rrew[t].zero_()
                buf_mrew[t].zero_()

                if newly_rd.any():
                    r_idx = torch.nonzero(newly_rd, as_tuple=False).squeeze(-1)
                    rounds_finished += int(r_idx.numel())
                    buf_rrew[t, r_idx] = compute_round_rewards(env, r_idx)
                    learner_100_resets += int(env.last_hit_100[r_idx, 0].sum().item())

                    just_md = newly_rd & env.match_done
                    buf_mdone[t] = just_md
                    if just_md.any():
                        md_idx = torch.nonzero(just_md, as_tuple=False).squeeze(-1)
                        matches_finished += int(md_idx.numel())
                        buf_mrew[t, md_idx] = compute_match_rewards(env, md_idx)

                        m_pf = just_md & is_pfsp_table
                        if m_pf.any():
                            pfsp_m_done += int(m_pf.sum().item())
                            pfsp_m_wins += float(env.match_win_shares[m_pf, 0].sum().item())
                        m_b1 = just_md & is_b1_table
                        if m_b1.any():
                            b1_m_done += int(m_b1.sum().item())
                            b1_m_wins += float(env.match_win_shares[m_b1, 0].sum().item())
                        m_mx = just_md & is_mix_table
                        if m_mx.any():
                            mix_m_done += int(m_mx.sum().item())
                            mix_m_wins += float(env.match_win_shares[m_mx, 0].sum().item())

                        env.reset_match(
                            env_mask=just_md,
                            random_start_player=True,
                            late_game_prob=cfg.late_game_reset_prob,
                        )

                    cont_r = newly_rd & (~env.match_done)
                    if cont_r.any():
                        c_idx = torch.nonzero(cont_r, as_tuple=False).squeeze(-1)
                        buf_bfeats[t, c_idx] = env.get_match_state_feats(c_idx).half()
                        env.start_round(env_mask=cont_r)

            # --- 2. EXACT ROUND-BOUNDARY MULTI-ROUND GAE ---
            next_val = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
            next_gae = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
            pending_rew = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
            has_boundary = torch.zeros((B, NUM_PLAYERS), dtype=torch.bool, device=device)

            advantages = torch.zeros((T, B), dtype=torch.float32, device=device)
            returns = torch.zeros((T, B), dtype=torch.float32, device=device)
            valid_learner = torch.zeros((T, B), dtype=torch.bool, device=device)

            mc_feats_list: list[torch.Tensor] = []
            mc_targets_list: list[torch.Tensor] = []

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

                        pending_rew[a_idx] = buf_rrew[t, a_idx] + cfg.gamma_round * pending_rew[a_idx]
                        next_val[a_idx] = cfg.gamma_round * next_val[a_idx]
                        next_gae[a_idx] = cfg.gamma_round * cfg.gae_lambda * next_gae[a_idx]

                    first_b = cr_t & (~has_boundary.all(dim=-1))
                    if first_b.any():
                        f_idx = torch.nonzero(first_b, as_tuple=False).squeeze(-1)
                        bf = buf_bfeats[t, f_idx].float().reshape(-1, MATCH_STATE_DIM)
                        v_boot = match_critic(bf).view(-1, NUM_PLAYERS)
                        pending_rew[f_idx] = buf_rrew[t, f_idx]
                        next_val[f_idx] = cfg.gamma_round * v_boot
                        next_gae[f_idx] = 0.0
                        has_boundary[f_idx] = True

                is_l = buf_is_learner[t]
                if is_l.any():
                    l_idx = torch.nonzero(is_l, as_tuple=False).squeeze(-1)
                    lp = buf_player[t, l_idx]
                    ok = has_boundary[l_idx, lp]
                    if ok.any():
                        c_idx = l_idx[ok]
                        cp_c = lp[ok]
                        r_t = pending_rew[c_idx, cp_c]
                        v_t = buf_val[t, c_idx]
                        delta = r_t + cfg.gamma * next_val[c_idx, cp_c] - v_t
                        gae = delta + cfg.gamma * cfg.gae_lambda * next_gae[c_idx, cp_c]

                        advantages[t, c_idx] = gae
                        returns[t, c_idx] = gae + v_t
                        valid_learner[t, c_idx] = True

                        next_val[c_idx, cp_c] = v_t
                        next_gae[c_idx, cp_c] = gae
                        pending_rew[c_idx, cp_c] = 0.0

        if pfsp_idx >= 0 and pfsp_m_done >= 15:
            pool.update_wr(pfsp_idx, pfsp_m_wins / pfsp_m_done)
        if b1_m_done >= 15:
            league.update_wr(b1_idx, b1_m_wins / b1_m_done, ema=0.20)

        total_env_steps += B * T

        # --- 3. TRAIN MATCH BOUNDARY CRITIC ---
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

        # --- 4. MASKED PPO + BELIEF + ORACLE CRITIC UPDATE ---
        flat_sel = valid_learner.reshape(-1)
        f_obs = buf_obs.reshape(-1, OBS_DIM)[flat_sel]
        f_oracle = buf_oracle.reshape(-1, ORACLE_DIM)[flat_sel]
        f_mask = buf_mask.reshape(-1, NUM_ACTIONS)[flat_sel]
        f_act = buf_act.reshape(-1)[flat_sel]
        f_old_logp = buf_logp.reshape(-1)[flat_sel]
        f_old_val = buf_val.reshape(-1)[flat_sel]
        f_adv = advantages.reshape(-1)[flat_sel]
        f_ret = returns.reshape(-1)[flat_sel]
        f_belief = buf_belief.reshape(-1, NUM_SLOTS_TOTAL)[flat_sel].long()

        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        N = f_act.shape[0]
        actor.train()
        critic.train()

        pg_losses, vf_losses, belief_losses, entropies, kls, rnad_kls = [], [], [], [], [], []

        for _epoch in range(cfg.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for start in range(0, N, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                mb_obs = f_obs[mb].float()
                mb_oracle = f_oracle[mb].float()
                mb_mask = f_mask[mb]
                mb_act = f_act[mb]
                mb_old_logp = f_old_logp[mb]
                mb_old_val = f_old_val[mb]
                mb_adv = f_adv[mb]
                mb_ret = f_ret[mb]
                mb_belief = f_belief[mb]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits, local_val, belief_logits = actor(mb_obs, return_belief=True)
                    oracle_val = critic(mb_obs, mb_oracle)

                m_logits = actor.masked_logits(logits.float(), mb_mask)
                log_probs_all = F.log_softmax(m_logits, dim=-1)
                probs_all = log_probs_all.exp()
                new_logp = log_probs_all.gather(1, mb_act.unsqueeze(1)).squeeze(1)

                safe_lp = torch.where(mb_mask, log_probs_all, torch.zeros_like(log_probs_all))
                entropy = -(probs_all * safe_lp).sum(dim=-1).mean()

                log_ratio = new_logp - mb_old_logp
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()

                b_loss = F.cross_entropy(
                    belief_logits.float().reshape(-1, 14),
                    mb_belief.reshape(-1),
                    ignore_index=-100,
                )
                lv_loss = F.smooth_l1_loss(local_val.float(), mb_ret)

                rnad_kl_val = torch.tensor(0.0, device=device)
                if in_phase_b and ref_actor is not None and cfg.rnad_kl_coef > 0.0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                            ref_logits, _, _ = ref_actor(mb_obs, return_belief=False)
                        ref_m_logits = ref_actor.masked_logits(ref_logits.float(), mb_mask)
                        ref_lp_all = F.log_softmax(ref_m_logits, dim=-1)
                    safe_ref_lp = torch.where(mb_mask, ref_lp_all, torch.zeros_like(ref_lp_all))
                    rnad_kl_val = (probs_all * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()

                actor_loss = (
                    pg_loss
                    - ent_coef * entropy
                    + cfg.belief_coef * b_loss
                    + cfg.local_vf_coef * lv_loss
                    + cfg.rnad_kl_coef * rnad_kl_val
                )

                ov_f = oracle_val.float()
                ov_clipped = mb_old_val + (ov_f - mb_old_val).clamp(-0.5, 0.5)
                vf1 = F.smooth_l1_loss(ov_f, mb_ret, reduction="none")
                vf2 = F.smooth_l1_loss(ov_clipped, mb_ret, reduction="none")
                vf_loss = torch.maximum(vf1, vf2).mean()

                opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                opt_actor.step()

                opt_critic.zero_grad(set_to_none=True)
                vf_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                opt_critic.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                belief_losses.append(float(b_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(approx_kl.item()))
                rnad_kls.append(float(rnad_kl_val.item()))

        del f_obs, f_oracle, f_mask, f_act, f_old_logp, f_old_val, f_adv, f_ret, f_belief
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dt_u = time.time() - t_u0
        sps = (B * T) / max(dt_u, 1e-6)

        if update == cfg.curriculum_updates or (
            update > cfg.curriculum_updates and (update - cfg.curriculum_updates) % cfg.pool_save_interval == 0
        ):
            pool.add_snapshot(actor, update)
            torch.save(
                {"update": update, "model_cfg": model_cfg, "actor": actor.state_dict()},
                run_dir / f"pool_u{update:04d}.pt",
            )

        log_row = {
            "update": update,
            "phase": "B_PFSP" if in_phase_b else "A_CURR",
            "total_env_steps": total_env_steps,
            "learner_samples": N,
            "rounds": rounds_finished,
            "matches": matches_finished,
            "stacks": learner_atomic_stacks,
            "resets_p0": learner_100_resets,
            "sps": round(sps, 1),
            "pg_loss": round(float(np.mean(pg_losses)), 4),
            "vf_loss": round(float(np.mean(vf_losses)), 4),
            "mc_loss": round(mc_loss_val, 4),
            "belief_loss": round(float(np.mean(belief_losses)), 4),
            "entropy": round(float(np.mean(entropies)), 4),
            "approx_kl": round(float(np.mean(kls)), 4),
            "rnad_kl": round(float(np.mean(rnad_kls)), 4),
            "elapsed_s": round(time.time() - t_start, 1),
        }

        do_eval = (update % cfg.eval_interval == 0) or (update == cfg.total_updates)
        if do_eval:
            eval_dict: dict[str, dict] = {}
            wrs = []
            for idx_b, bname in enumerate(league.names):
                mb = evaluate_match_policy(
                    actor,
                    league.bots[idx_b],
                    num_matches=cfg.eval_matches,
                    device=device,
                    deterministic=True,
                    seed=2026 + idx_b * 17,
                    eval_belief=(bname == "pair_info"),
                )
                eval_dict[bname] = mb
                wrs.append(mb["match_win_rate"])
                league.update_wr(idx_b, mb["match_win_rate"], ema=0.6)
                log_row[f"wr_{bname}"] = round(mb["match_win_rate"], 4)
                log_row[f"rst_{bname}"] = round(mb["reset_100_rate"], 4)

            mix_wrs = []
            for m_i, (mname, mopps) in enumerate(eval_mixed_tables.items()):
                mm = evaluate_mixed_match_table(
                    actor,
                    mopps,
                    num_matches=cfg.eval_matches,
                    device=device,
                    deterministic=True,
                    seed=3030 + m_i * 29,
                )
                eval_dict[mname] = mm
                mix_wrs.append(mm["match_win_rate"])
                log_row[f"wr_{mname}"] = round(mm["match_win_rate"], 4)

            all_wrs = wrs + mix_wrs
            min_wr = float(min(all_wrs))
            avg_indiv_wr = float(np.mean(wrs))
            avg_mix_wr = float(np.mean(mix_wrs))
            league_score = 0.50 * min_wr + 0.30 * avg_indiv_wr + 0.20 * avg_mix_wr
            log_row["min_bench_wr"] = round(min_wr, 4)
            log_row["avg_bench_wr"] = round(avg_indiv_wr, 4)
            log_row["avg_mix_wr"] = round(avg_mix_wr, 4)
            log_row["league_score"] = round(league_score, 4)
            log_row["eval_belief_acc"] = round(eval_dict["pair_info"].get("belief_top1_acc", 0.0), 4)

            ckpt_payload = {
                "update": update,
                "total_env_steps": total_env_steps,
                "model_cfg": model_cfg,
                "critic_hidden": cfg.critic_hidden,
                "match_critic_hidden": cfg.match_critic_hidden,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "match_critic": match_critic.state_dict(),
                "best_league_score": max(best_league_score, league_score),
                "eval_suite": eval_dict,
            }
            torch.save(ckpt_payload, run_dir / "latest.pt")
            if league_score > best_league_score:
                best_league_score = league_score
                torch.save(ckpt_payload, run_dir / "best_all_bench.pt")

            short_lbl = {
                "pair_info": "pair", "pure_card": "pure", "snipe_hunter": "snip",
                "rush_cabo": "rush", "pair_shark": "shrk", "disruptor": "disr",
                "safe_cabo": "safe", "heuristic": "heur",
            }
            summary = " ".join(
                f"{short_lbl.get(k, k[:4])}={eval_dict[k]['match_win_rate']*100:4.1f}%" for k in league.names
            )
            mix_sum = " ".join(f"{k[4:]}={eval_dict[k]['match_win_rate']*100:4.1f}%" for k in eval_mixed_tables)
            print(
                f"[U{update:03d}/{cfg.total_updates} {log_row['phase']}] "
                f"steps={total_env_steps/1e6:5.2f}M ({sps/1e3:4.1f}k/s) stacks={learner_atomic_stacks} | "
                f"MIN={min_wr*100:5.2f}% AVG={avg_indiv_wr*100:5.2f}% MIX={avg_mix_wr*100:5.2f}% | "
                f"{summary} || {mix_sum} | "
                f"100->50={eval_dict['pair_info']['reset_100_rate']*100:4.1f}% "
                f"Bel={log_row['eval_belief_acc']*100:4.1f}% best={best_league_score*100:5.2f}%",
                flush=True,
            )
        elif update % 5 == 0 or update == 1:
            mix_wr_str = f"{mix_m_wins/mix_m_done*100:4.1f}%" if mix_m_done > 0 else " n/a "
            print(
                f"  u{update:03d} ({log_row['phase']}) steps={total_env_steps/1e6:5.2f}M "
                f"sps={sps/1e3:4.1f}k/s stacks={learner_atomic_stacks} r100={learner_100_resets} "
                f"b1={league.names[b1_idx][:5]} mixWR={mix_wr_str} | "
                f"vf={log_row['vf_loss']:.3f} mc={log_row['mc_loss']:.3f} "
                f"ent={log_row['entropy']:.3f} kl={log_row['approx_kl']:.4f}",
                flush=True,
            )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log_row) + "\n")

    print(f"Training complete! Best league score={best_league_score*100:.2f}%. Saved to {run_dir}", flush=True)
    return run_dir


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train 5-player 100-Pt Cabo League RL AI (v2)")
    p.add_argument("--exp-name", type=str, default="cabo5_100pt_v2")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=96)
    p.add_argument("--total-updates", type=int, default=240)
    p.add_argument("--curriculum-updates", type=int, default=50)
    p.add_argument("--bc-iters", type=int, default=10)
    p.add_argument("--d-slot", type=int, default=64)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--critic-hidden", type=int, default=384)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-matches", type=int, default=600)
    p.add_argument("--lr-actor", type=float, default=2.5e-4)
    p.add_argument("--lr-critic", type=float, default=5e-4)
    p.add_argument("--rnad-kl-coef", type=float, default=0.012)
    p.add_argument("--resume", type=str, default="")
    args = p.parse_args()
    return TrainConfig(
        exp_name=args.exp_name,
        device=args.device,
        seed=args.seed,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.total_updates,
        curriculum_updates=args.curriculum_updates,
        bc_iters=args.bc_iters,
        d_slot=args.d_slot,
        d_model=args.d_model,
        critic_hidden=args.critic_hidden,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        eval_interval=args.eval_interval,
        eval_matches=args.eval_matches,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        rnad_kl_coef=args.rnad_kl_coef,
        resume=args.resume,
    )


if __name__ == "__main__":
    train(parse_args())
