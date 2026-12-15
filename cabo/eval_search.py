"""Paired 100-Point Multi-Round benchmark comparing raw Actor vs Belief-Sampled Lookahead."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from cabo.bots import HeuristicBot
from cabo.model import CaboActorBeliefNet, CaboMatchBoundaryCritic, CaboOracleCritic
from cabo.ref_env import CaboRefEnv
from cabo.rules import FULL_DECK, MAX_ROUNDS_PER_MATCH, NUM_PLAYERS
from cabo.search import BeliefLookaheadAgent
from cabo.vec_env import CaboVecEnv


def _heuristic_single_action(
    env: CaboRefEnv, hbot: HeuristicBot, vec: CaboVecEnv, device: torch.device
) -> int:
    vec.cum_scores[0] = torch.from_numpy(env.cum_scores).to(device)
    vec.reset_used[0] = torch.from_numpy(env.reset_used).to(device)
    vec.round_num[0] = env.round_num
    vec.hands[0] = torch.from_numpy(env.hands).to(device)
    vec.decks[0] = torch.from_numpy(env.deck).to(device)
    vec.deck_ptr[0] = env.deck_ptr
    vec.discard_stack[0] = torch.from_numpy(env.discard_stack).to(device)
    vec.discard_len[0] = env.discard_len
    vec.known[0] = torch.from_numpy(env.known).to(device)
    vec.is_public[0] = torch.from_numpy(env.is_public).to(device)
    vec.slot_last_changed[0] = torch.from_numpy(env.slot_last_changed).to(device)
    vec.discard_draws_count[0] = torch.from_numpy(env.discard_draws_count).to(device)
    vec.last_discard_draw_val[0] = torch.from_numpy(env.last_discard_draw_val).to(device)
    vec.peeks_used[0] = torch.from_numpy(env.peeks_used).to(device)
    vec.spies_used[0] = torch.from_numpy(env.spies_used).to(device)
    vec.swaps_used[0] = torch.from_numpy(env.swaps_used).to(device)
    vec.multi_successes[0] = torch.from_numpy(env.multi_successes).to(device)
    vec.history[0] = torch.from_numpy(env.history).to(device)
    vec.current_player[0] = env.current_player
    vec.phase[0] = env.phase
    vec.turn_count[0] = env.turn_count
    vec.cabo_caller[0] = env.cabo_caller
    vec.cabo_turns_left[0] = env.cabo_turns_left
    vec.has_drawn[0] = env.has_drawn
    vec.drawn_card[0] = env.drawn_card
    vec.drawn_from_discard[0] = env.drawn_from_discard
    vec.multi_selected[0] = torch.from_numpy(env.multi_selected).to(device)
    vec.swap_own_slot[0] = env.swap_own_slot
    vec.done[0] = env.done
    mask = vec.legal_action_mask()
    return int(hbot.act(vec, mask)[0].item())


@torch.no_grad()
def benchmark_search(
    checkpoint: str,
    num_matches: int = 40,
    num_worlds: int = 32,
    rollout_plies: int = 6,
    opp_type: str = "heuristic",
    device: str = "cuda",
    seed: int = 999,
) -> dict:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=dev, weights_only=False)
    actor = CaboActorBeliefNet.from_checkpoint(ckpt, dev)

    critic = CaboOracleCritic(hidden_dim=ckpt.get("critic_hidden", 384)).to(dev)
    critic.load_state_dict(ckpt["critic"])
    critic.eval()

    mcritic = None
    if "match_critic" in ckpt:
        mcritic = CaboMatchBoundaryCritic(hidden_dim=ckpt.get("match_critic_hidden", 128)).to(dev)
        mcritic.load_state_dict(ckpt["match_critic"])
        mcritic.eval()

    search_agent = BeliefLookaheadAgent(
        actor,
        critic,
        mcritic,
        device=dev,
        num_worlds=num_worlds,
        rollout_plies=rollout_plies,
        seed=seed,
    )
    hbot = HeuristicBot()
    h_vec = CaboVecEnv(num_envs=1, device=dev, seed=0)
    rng = np.random.default_rng(seed)

    raw_mwins, search_mwins = [], []
    raw_mranks, search_mranks = [], []
    raw_pens, search_pens = [], []
    t0 = time.time()
    search_decisions = 0

    for g in range(num_matches):
        decks = [rng.permutation(FULL_DECK) for _ in range(MAX_ROUNDS_PER_MATCH)]
        start_p = g % NUM_PLAYERS

        for mode in ("raw", "search"):
            env = CaboRefEnv(seed=g)
            env.reset_match(deck=decks[0], start_player=start_p)
            r_idx = 0
            r_scores = []
            while not env.match_done:
                while not env.done:
                    p = env.current_player
                    mask = env.legal_action_mask()
                    if p == 0 and mode == "search":
                        act, _ = search_agent.select_action(env)
                        search_decisions += 1
                    elif p == 0 or opp_type == "self":
                        obs_t = torch.from_numpy(env.get_obs(p)).unsqueeze(0).to(dev)
                        mask_t = torch.from_numpy(mask).unsqueeze(0).to(dev)
                        a_t, _ = actor.act(obs_t, mask_t, deterministic=True)
                        act = int(a_t.item())
                    else:
                        act = _heuristic_single_action(env, hbot, h_vec, dev)
                    env.step(act)
                r_scores.append(float(env.final_scores[0]))
                r_idx += 1
                if not env.match_done:
                    env.start_round(deck=decks[min(r_idx, MAX_ROUNDS_PER_MATCH - 1)])

            if mode == "raw":
                raw_mwins.append(float(env.match_win_shares[0]))
                raw_mranks.append(float(env.match_ranks[0]) + 1.0)
                raw_pens.append(float(np.mean(r_scores)))
            else:
                search_mwins.append(float(env.match_win_shares[0]))
                search_mranks.append(float(env.match_ranks[0]) + 1.0)
                search_pens.append(float(np.mean(r_scores)))

    dt = time.time() - t0
    res = {
        "matches": num_matches,
        "opp_type": opp_type,
        "raw_mwr": float(np.mean(raw_mwins)),
        "search_mwr": float(np.mean(search_mwins)),
        "raw_mrank": float(np.mean(raw_mranks)),
        "search_mrank": float(np.mean(search_mranks)),
        "raw_pen": float(np.mean(raw_pens)),
        "search_pen": float(np.mean(search_pens)),
        "ms_per_search_decision": (dt * 1000.0) / max(1, search_decisions),
    }
    print(
        f"[Paired {num_matches} 100-pt matches vs 4x {opp_type}] "
        f"Raw Actor: MatchWR={res['raw_mwr']*100:.1f}% rk={res['raw_mrank']:.2f} Pen={res['raw_pen']:.2f}/rd | "
        f"BeliefLookahead(K={num_worlds}): MatchWR={res['search_mwr']*100:.1f}% rk={res['search_mrank']:.2f} "
        f"Pen={res['search_pen']:.2f}/rd ({res['ms_per_search_decision']:.1f} ms/move)"
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--matches", type=int, default=40)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--plies", type=int, default=6)
    p.add_argument("--opp", type=str, default="heuristic", choices=["self", "heuristic"])
    args = p.parse_args()
    benchmark_search(args.checkpoint, args.matches, args.worlds, args.plies, args.opp)
