"""Interactive CLI to play a full 100-Point Multi-Round 5-Player Cabo match vs trained RL agents."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from cabo.model import CaboActorBeliefNet, CaboMatchBoundaryCritic, CaboOracleCritic
from cabo.ref_env import CaboRefEnv
from cabo.rules import (
    EMPTY_SLOT,
    MAX_HAND_SIZE,
    NUM_PLAYERS,
    action_to_str,
)
from cabo.search import BeliefLookaheadAgent


def render_table(env: CaboRefEnv, viewer: int = 0, reveal_all: bool = False) -> str:
    lines = []
    dtop = env._discard_top()
    cabo_info = (
        f"CABO by P{env.cabo_caller} ({env.cabo_turns_left} turns left)"
        if env.cabo_caller >= 0
        else "No Cabo yet"
    )
    disp_round = env.round_num if env.done else env.round_num + 1
    lines.append(
        f"\n=== Round {disp_round} | Turn {env.turn_count} | Deck left: {52 - env.deck_ptr} | "
        f"Discard top: {dtop if dtop >= 0 else '-'} | {cabo_info} ==="
    )
    for p in range(NUM_PLAYERS):
        tag = "YOU (P0)" if p == viewer else f"AI  (P{p})"
        rst_tag = "R" if not env.reset_used[p] else "-"
        marker = " <-- ACTING" if (not env.done and env.current_player == p) else ""
        cards_str = []
        for s in range(MAX_HAND_SIZE):
            v = int(env.hands[p, s])
            if v == EMPTY_SLOT:
                continue
            if reveal_all or env.done:
                cards_str.append(f"[{s}:{v}]")
            else:
                kv = int(env.known[viewer, p, s])
                if kv >= 0:
                    pub = "*" if env.is_public[p, s] else ""
                    cards_str.append(f"[{s}:{kv}{pub}]")
                else:
                    cards_str.append(f"[{s}:??]")
        lines.append(
            f"  {tag} [Total:{env.cum_scores[p]:3d} {rst_tag}]: {' '.join(cards_str)}{marker}"
        )

    if env.has_drawn and (env.current_player == viewer or env.drawn_from_discard or reveal_all):
        src = "DISCARD" if env.drawn_from_discard else "DECK"
        lines.append(f"  Drawn card ({src}): {env.drawn_card}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Play 100-pt 5-player Cabo match vs trained RL model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--use-search", action="store_true", help="Enable Belief-Sampled Lookahead for AIs")
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--watch", action="store_true", help="Spectate 5 AIs playing (reveal all cards)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    actor = CaboActorBeliefNet.from_checkpoint(ckpt, device)

    search_agent = None
    if args.use_search and "critic" in ckpt:
        critic = CaboOracleCritic(hidden_dim=ckpt.get("critic_hidden", 384)).to(device)
        critic.load_state_dict(ckpt["critic"])
        critic.eval()
        mcritic = None
        if "match_critic" in ckpt:
            mcritic = CaboMatchBoundaryCritic(hidden_dim=ckpt.get("match_critic_hidden", 128)).to(device)
            mcritic.load_state_dict(ckpt["match_critic"])
            mcritic.eval()
        search_agent = BeliefLookaheadAgent(actor, critic, mcritic, device=device, num_worlds=args.worlds)

    env = CaboRefEnv(seed=args.seed)
    env.reset_match(start_player=0)

    print("5-Player 100-Point Cabo (2nd Edition) — 'R' = 100->50 reset still available, '*' = public card.")
    if not args.watch:
        print("You are P0. Lowest cumulative score when anyone reaches >= 100 wins!")

    while not env.match_done:
        while not env.done:
            p = env.current_player
            mask = env.legal_action_mask()
            legal = np.flatnonzero(mask)

            if not args.watch and p == 0:
                print(render_table(env, viewer=0, reveal_all=False))
                print("Legal actions:")
                for a in legal:
                    print(f"  {a:2d}: {action_to_str(int(a), env.phase)}")
                while True:
                    raw = input("Choose action id: ").strip()
                    if raw.isdigit() and int(raw) in legal:
                        act = int(raw)
                        break
                    print(f"Invalid choice. Pick from {legal.tolist()}.")
                env.step(act)
            else:
                if args.watch:
                    print(render_table(env, viewer=0, reveal_all=True))
                if search_agent is not None:
                    act, info = search_agent.select_action(env)
                else:
                    obs_t = torch.from_numpy(env.get_obs(p)).unsqueeze(0).to(device)
                    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
                    a_t, _ = actor.act(obs_t, mask_t, deterministic=True)
                    act = int(a_t.item())
                    info = {}
                print(
                    f"  -> P{p} chose {action_to_str(act, env.phase)}"
                    + (f" ({info.get('method', '')})" if info else "")
                )
                env.step(act)

        print(render_table(env, viewer=0, reveal_all=True))
        print(f"\n--- ROUND {env.round_num} SHOWDOWN ---")
        for p in range(NUM_PLAYERS):
            tag = "YOU (P0)" if (not args.watch and p == 0) else f"AI  (P{p})"
            rst = " [100 -> 50 RESET!]" if env.last_hit_100[p] else ""
            print(
                f"  {tag}: round_score=+{env.final_scores[p]:2d} | cum_total={env.cum_scores[p]:3d}{rst}"
            )
        if not env.match_done:
            env.start_round()

    print("\n================ FINAL 100-POINT MATCH RESULT ================")
    for p in range(NUM_PLAYERS):
        tag = "YOU (P0)" if (not args.watch and p == 0) else f"AI  (P{p})"
        win_mark = "  <-- MATCH WINNER!" if env.match_win_shares[p] > 0 else ""
        print(
            f"  {tag}: final_total={env.cum_scores[p]:3d} | match_rank={env.match_ranks[p]+1:.1f}{win_mark}"
        )


if __name__ == "__main__":
    main()
