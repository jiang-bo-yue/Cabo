"""Unbiased seat-balanced GPU evaluation suite for 5-player 100-Point Multi-Round Cabo."""

from __future__ import annotations

import argparse
from typing import Optional

import torch
import torch.nn.functional as F

from cabo.bots import BaseBot, GreedyBot, HeuristicBot, RandomBot, make_benchmark_suite
from cabo.model import CaboActorBeliefNet
from cabo.rules import NUM_PLAYERS
from cabo.vec_env import CaboVecEnv


@torch.no_grad()
def evaluate_match_policy(
    actor: CaboActorBeliefNet | BaseBot,
    opponent: BaseBot | CaboActorBeliefNet | str,
    num_matches: int = 1000,
    device: torch.device | str = "cuda",
    deterministic: bool = True,
    seed: int = 2026,
    eval_belief: bool = False,
) -> dict[str, float]:
    """Evaluate `actor` (seat 0) vs 4 copies of `opponent` (seats 1..4) in FULL 100-point matches.

    Starting seat of Round 0 is balanced evenly across seats 0..4 to eliminate turn-order bias.
    """
    device = torch.device(device)
    if isinstance(actor, CaboActorBeliefNet):
        actor.eval()

    if isinstance(opponent, str):
        suite = make_benchmark_suite()
        if opponent == "random":
            opp_obj: BaseBot | CaboActorBeliefNet = RandomBot(seed=seed + 1)
        elif opponent == "greedy":
            opp_obj = GreedyBot()
        elif opponent in suite:
            opp_obj = suite[opponent]
        else:
            raise ValueError(f"Unknown opponent string: {opponent}")
    else:
        opp_obj = opponent
        if isinstance(opp_obj, CaboActorBeliefNet):
            opp_obj.eval()

    matches_per_seat = max(1, num_matches // NUM_PLAYERS)
    B = matches_per_seat * NUM_PLAYERS

    env = CaboVecEnv(num_envs=B, device=device, seed=seed)
    start_players = torch.arange(NUM_PLAYERS, device=device).repeat_interleave(matches_per_seat)
    env.reset_match(start_players=start_players)

    # Track per-round statistics across all rounds of all B matches
    total_rounds = 0
    p0_round_score_sum = 0.0
    opp_round_score_sum = 0.0
    p0_eff_delta_sum = 0.0
    opp_eff_delta_sum = 0.0
    p0_round_wins = 0.0
    p0_cabo_calls = 0
    p0_cabo_successes = 0
    p0_hit_100_count = 0
    opp_hit_100_count = 0

    belief_correct = 0
    belief_total = 0
    belief_nll_sum = 0.0

    # Store final match metrics once each match finishes
    finished_match = torch.zeros(B, dtype=torch.bool, device=device)
    final_cum = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=device)
    final_m_wins = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    final_m_ranks = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    final_rounds_played = torch.zeros(B, dtype=torch.long, device=device)

    while not finished_match.all():
        active = ~finished_match
        mask = env.legal_action_mask()
        is_p0 = active & (env.current_player == 0)
        is_opp = active & (env.current_player != 0)

        actions = torch.zeros(B, dtype=torch.long, device=device)
        obs_cache: Optional[torch.Tensor] = None

        if is_p0.any():
            idx0 = torch.nonzero(is_p0, as_tuple=False).squeeze(-1)
            if isinstance(actor, CaboActorBeliefNet):
                obs_cache = env.get_obs()
                obs0 = obs_cache[idx0]
                mask0 = mask[idx0]
                if eval_belief:
                    logits0, _, b_logits = actor(obs0, return_belief=True)
                    m_logits = actor.masked_logits(logits0, mask0)
                    a0 = (
                        m_logits.argmax(dim=-1)
                        if deterministic
                        else torch.multinomial(F.softmax(m_logits, dim=-1), 1).squeeze(-1)
                    )
                    b_targets = env.get_belief_targets()[idx0]
                    valid_b = b_targets != -100
                    if valid_b.any():
                        bl = b_logits[valid_b]
                        bt = b_targets[valid_b]
                        belief_correct += int((bl.argmax(dim=-1) == bt).sum().item())
                        belief_total += int(bt.numel())
                        belief_nll_sum += float(F.cross_entropy(bl, bt, reduction="sum").item())
                else:
                    a0, _ = actor.act(obs0, mask0, deterministic=deterministic)
                actions[idx0] = a0
            else:
                a_bot = actor.act(env, mask)
                actions[idx0] = a_bot[idx0]

        if is_opp.any():
            idx_o = torch.nonzero(is_opp, as_tuple=False).squeeze(-1)
            if isinstance(opp_obj, CaboActorBeliefNet):
                if obs_cache is None:
                    obs_cache = env.get_obs()
                ao, _ = opp_obj.act(obs_cache[idx_o], mask[idx_o], deterministic=deterministic)
                actions[idx_o] = ao
            else:
                a_bot = opp_obj.act(env, mask)
                actions[idx_o] = a_bot[idx_o]

        newly_round_done = env.step(actions) & active
        if newly_round_done.any():
            r_idx = torch.nonzero(newly_round_done, as_tuple=False).squeeze(-1)
            n_r = int(r_idx.numel())
            total_rounds += n_r

            rs = env.final_scores[r_idx].float()
            ed = env.last_effective_deltas[r_idx].float()
            p0_round_score_sum += float(rs[:, 0].sum().item())
            opp_round_score_sum += float(rs[:, 1:].mean(dim=-1).sum().item())
            p0_eff_delta_sum += float(ed[:, 0].sum().item())
            opp_eff_delta_sum += float(ed[:, 1:].mean(dim=-1).sum().item())
            p0_round_wins += float(env.win_shares[r_idx, 0].sum().item())

            called0 = env.cabo_caller[r_idx] == 0
            if called0.any():
                p0_cabo_calls += int(called0.sum().item())
                p0_cabo_successes += int((env.final_scores[r_idx[called0], 0] == 0).sum().item())

            h100 = env.last_hit_100[r_idx]
            p0_hit_100_count += int(h100[:, 0].sum().item())
            opp_hit_100_count += int(h100[:, 1:].sum().item())

            # Record finished matches
            just_match_done = newly_round_done & env.match_done
            if just_match_done.any():
                md_idx = torch.nonzero(just_match_done, as_tuple=False).squeeze(-1)
                finished_match[md_idx] = True
                final_cum[md_idx] = env.cum_scores[md_idx]
                final_m_wins[md_idx] = env.match_win_shares[md_idx]
                final_m_ranks[md_idx] = env.match_ranks[md_idx]
                final_rounds_played[md_idx] = env.round_num[md_idx]

            # Start next round for matches that continue
            cont_round = newly_round_done & (~env.match_done)
            if cont_round.any():
                env.start_round(env_mask=cont_round)

    fc = final_cum.float()
    metrics = {
        "match_win_rate": float(final_m_wins[:, 0].mean().item()),
        "match_strict_wr": float((final_m_wins[:, 0] == 1.0).float().mean().item()),
        "match_avg_rank": float(final_m_ranks[:, 0].mean().item()) + 1.0,
        "match_avg_score": float(fc[:, 0].mean().item()),
        "opp_match_avg_score": float(fc[:, 1:].mean().item()),
        "avg_round_score": p0_round_score_sum / max(1, total_rounds),
        "opp_avg_round_score": opp_round_score_sum / max(1, total_rounds),
        "round_score_edge": (opp_round_score_sum - p0_round_score_sum) / max(1, total_rounds),
        "avg_eff_delta": p0_eff_delta_sum / max(1, total_rounds),
        "opp_avg_eff_delta": opp_eff_delta_sum / max(1, total_rounds),
        "round_win_rate": p0_round_wins / max(1, total_rounds),
        "cabo_call_rate": p0_cabo_calls / max(1, total_rounds),
        "cabo_success_rate": p0_cabo_successes / max(1, p0_cabo_calls),
        "reset_100_rate": p0_hit_100_count / float(B),
        "opp_reset_100_rate": opp_hit_100_count / float(B * 4),
        "avg_rounds_per_match": float(final_rounds_played.float().mean().item()),
        "total_rounds": total_rounds,
    }
    if eval_belief and belief_total > 0:
        metrics["belief_top1_acc"] = belief_correct / belief_total
        metrics["belief_nll"] = belief_nll_sum / belief_total
    return metrics


@torch.no_grad()
def evaluate_mixed_match_table(
    actor: CaboActorBeliefNet | BaseBot,
    opponents: list[BaseBot | CaboActorBeliefNet],
    num_matches: int = 1000,
    device: torch.device | str = "cuda",
    deterministic: bool = True,
    seed: int = 3030,
) -> dict[str, float]:
    """Evaluate `actor` (seat 0) vs 4 heterogeneous opponents in full 100-point matches."""
    assert len(opponents) == NUM_PLAYERS - 1
    device = torch.device(device)
    if isinstance(actor, CaboActorBeliefNet):
        actor.eval()
    for o in opponents:
        if isinstance(o, CaboActorBeliefNet):
            o.eval()

    matches_per_seat = max(1, num_matches // NUM_PLAYERS)
    B = matches_per_seat * NUM_PLAYERS
    env = CaboVecEnv(num_envs=B, device=device, seed=seed)
    start_players = torch.arange(NUM_PLAYERS, device=device).repeat_interleave(matches_per_seat)
    env.reset_match(start_players=start_players)

    finished_match = torch.zeros(B, dtype=torch.bool, device=device)
    final_cum = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=device)
    final_m_wins = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    final_m_ranks = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=device)
    total_rounds = 0
    p0_rs_sum = 0.0
    opp_rs_sum = 0.0

    while not finished_match.all():
        active = ~finished_match
        mask = env.legal_action_mask()
        actions = torch.zeros(B, dtype=torch.long, device=device)
        obs_cache: Optional[torch.Tensor] = None

        for seat in range(NUM_PLAYERS):
            sel = active & (env.current_player == seat)
            if not sel.any():
                continue
            idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
            agent = actor if seat == 0 else opponents[seat - 1]
            if isinstance(agent, CaboActorBeliefNet):
                if obs_cache is None:
                    obs_cache = env.get_obs()
                a, _ = agent.act(obs_cache[idx], mask[idx], deterministic=deterministic)
                actions[idx] = a
            else:
                a_bot = agent.act(env, mask)
                actions[idx] = a_bot[idx]

        newly_round_done = env.step(actions) & active
        if newly_round_done.any():
            r_idx = torch.nonzero(newly_round_done, as_tuple=False).squeeze(-1)
            total_rounds += int(r_idx.numel())
            rs = env.final_scores[r_idx].float()
            p0_rs_sum += float(rs[:, 0].sum().item())
            opp_rs_sum += float(rs[:, 1:].mean(dim=-1).sum().item())

            just_md = newly_round_done & env.match_done
            if just_md.any():
                md_idx = torch.nonzero(just_md, as_tuple=False).squeeze(-1)
                finished_match[md_idx] = True
                final_cum[md_idx] = env.cum_scores[md_idx]
                final_m_wins[md_idx] = env.match_win_shares[md_idx]
                final_m_ranks[md_idx] = env.match_ranks[md_idx]

            cont = newly_round_done & (~env.match_done)
            if cont.any():
                env.start_round(env_mask=cont)

    fc = final_cum.float()
    return {
        "match_win_rate": float(final_m_wins[:, 0].mean().item()),
        "match_strict_wr": float((final_m_wins[:, 0] == 1.0).float().mean().item()),
        "match_avg_rank": float(final_m_ranks[:, 0].mean().item()) + 1.0,
        "match_avg_score": float(fc[:, 0].mean().item()),
        "opp_match_avg_score": float(fc[:, 1:].mean().item()),
        "avg_round_score": p0_rs_sum / max(1, total_rounds),
        "opp_avg_round_score": opp_rs_sum / max(1, total_rounds),
    }


# Backward-compatible alias for single-round helpers if needed
evaluate_policy = evaluate_match_policy


def main():
    parser = argparse.ArgumentParser(description="Evaluate 5-player 100-pt Cabo RL checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    actor = CaboActorBeliefNet.from_checkpoint(ckpt, args.device)

    det = not args.stochastic
    print(f"=== 100-Point Multi-Round Cabo Eval: {args.checkpoint} (update={ckpt.get('update','?')}, det={det}) ===")
    for opp in ["random", "greedy", "heuristic"]:
        m = evaluate_match_policy(
            actor, opp, num_matches=args.matches, device=args.device, deterministic=det, eval_belief=(opp == "heuristic")
        )
        line = (
            f"vs 4x {opp:9s} | MatchWR={m['match_win_rate']*100:5.2f}% (rk {m['match_avg_rank']:.2f}) "
            f"| AvgPenalty={m['avg_round_score']:5.2f} vs {m['opp_avg_round_score']:5.2f}/rd "
            f"| Final={m['match_avg_score']:5.1f} vs {m['opp_match_avg_score']:5.1f} "
            f"| Cabo={m['cabo_call_rate']*100:4.1f}%/{m['cabo_success_rate']*100:4.1f}% "
            f"| 100->50={m['reset_100_rate']*100:4.1f}%"
        )
        if "belief_top1_acc" in m:
            line += f" | BelAcc={m['belief_top1_acc']*100:4.1f}%"
        print(line)

    mixed = evaluate_mixed_match_table(
        actor, [HeuristicBot(), HeuristicBot(), GreedyBot(), GreedyBot()],
        num_matches=args.matches, device=args.device, deterministic=det
    )
    print(
        f"vs Mixed(2H+2G) | MatchWR={mixed['match_win_rate']*100:5.2f}% (rk {mixed['match_avg_rank']:.2f}) "
        f"| AvgPenalty={mixed['avg_round_score']:5.2f} vs {mixed['opp_avg_round_score']:5.2f}/rd "
        f"| Final={mixed['match_avg_score']:5.1f} vs {mixed['opp_match_avg_score']:5.1f}"
    )


if __name__ == "__main__":
    main()
