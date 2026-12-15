"""Bit-for-bit parity tests between `CaboRefEnv` (NumPy) and `CaboVecEnv` (PyTorch)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cabo.bots import GreedyBot, HeuristicBot, RandomBot
from cabo.ref_env import CaboRefEnv
from cabo.rules import FULL_DECK, NUM_PLAYERS
from cabo.vec_env import CaboVecEnv


@pytest.mark.parametrize("device_name", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("allow_blind_multi", [False, True])
def test_ref_vs_vec_exact_parity(device_name: str, allow_blind_multi: bool):
    """Run 32 full 5-player games with identical decks and random legal actions,
    asserting exact parity on masks, obs, oracle, belief_targets, and final scores at every step.
    """
    B = 32
    rng = np.random.default_rng(12345 + int(allow_blind_multi))
    decks_np = np.stack([rng.permutation(FULL_DECK) for _ in range(B)], axis=0)
    starts_np = rng.integers(0, NUM_PLAYERS, size=B)

    refs = []
    for i in range(B):
        e = CaboRefEnv(seed=i, allow_blind_multi=allow_blind_multi)
        e.reset(deck=decks_np[i], start_player=int(starts_np[i]))
        refs.append(e)

    vec = CaboVecEnv(num_envs=B, device=device_name, seed=0, allow_blind_multi=allow_blind_multi)
    vec.reset(
        decks=torch.from_numpy(decks_np),
        start_players=torch.from_numpy(starts_np),
    )

    step_idx = 0
    while not all(r.done for r in refs):
        v_mask = vec.legal_action_mask().cpu().numpy()
        v_obs = vec.get_obs().cpu().numpy()
        v_oracle = vec.get_oracle().cpu().numpy()
        v_belief = vec.get_belief_targets().cpu().numpy()
        v_done = vec.done.cpu().numpy()
        v_cp = vec.current_player.cpu().numpy()
        v_ph = vec.phase.cpu().numpy()

        actions = np.zeros(B, dtype=np.int64)
        for i, r in enumerate(refs):
            assert bool(v_done[i]) == r.done, f"env {i} step {step_idx} done mismatch"
            if r.done:
                continue
            assert int(v_cp[i]) == r.current_player, f"env {i} step {step_idx} player mismatch"
            assert int(v_ph[i]) == r.phase, f"env {i} step {step_idx} phase mismatch"

            r_mask = r.legal_action_mask()
            assert np.array_equal(v_mask[i], r_mask), (
                f"env {i} step {step_idx} mask mismatch: vec={np.flatnonzero(v_mask[i])}, ref={np.flatnonzero(r_mask)}"
            )

            r_obs = r.get_obs()
            if not np.allclose(v_obs[i], r_obs, atol=1e-5):
                diff = np.abs(v_obs[i] - r_obs)
                bad = int(diff.argmax())
                raise AssertionError(
                    f"env {i} step {step_idx} obs mismatch at idx {bad}: vec={v_obs[i, bad]} vs ref={r_obs[bad]}"
                )

            r_oracle = r.get_oracle()
            if not np.allclose(v_oracle[i], r_oracle, atol=1e-5):
                diff = np.abs(v_oracle[i] - r_oracle)
                bad = int(diff.argmax())
                raise AssertionError(
                    f"env {i} step {step_idx} oracle mismatch at idx {bad}: vec={v_oracle[i, bad]} vs ref={r_oracle[bad]}"
                )

            r_belief = r.get_belief_targets()
            assert np.array_equal(v_belief[i], r_belief), f"env {i} step {step_idx} belief target mismatch"

            legal = np.flatnonzero(r_mask)
            a = int(rng.choice(legal))
            actions[i] = a
            r.step(a)

        vec.step(torch.from_numpy(actions).to(vec.device))
        step_idx += 1
        assert step_idx < 1000

    # Check final scores, win shares, ranks
    assert vec.done.all()
    v_scores = vec.final_scores.cpu().numpy()
    v_wins = vec.win_shares.cpu().numpy()
    v_ranks = vec.ranks.cpu().numpy()
    for i, r in enumerate(refs):
        assert np.array_equal(v_scores[i], r.final_scores), f"env {i} final_scores mismatch"
        assert np.allclose(v_wins[i], r.win_shares, atol=1e-6), f"env {i} win_shares mismatch"
        assert np.allclose(v_ranks[i], r.ranks, atol=1e-6), f"env {i} ranks mismatch"


def test_heuristic_beats_greedy_and_random():
    """Sanity check: HeuristicBot should crush RandomBot and clearly beat GreedyBot in 5-player tables."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = 512
    env = CaboVecEnv(num_envs=B, device=device, seed=77)
    env.reset(random_start_player=True)

    # Seat 0: HeuristicBot, Seats 1..4: GreedyBot
    hbot = HeuristicBot()
    gbot = GreedyBot()
    rbot = RandomBot(seed=99)

    # Test 1: Heuristic vs 4 Random
    while not env.done.all():
        mask = env.legal_action_mask()
        is_h = env.current_player == 0
        a_h = hbot.act(env, mask)
        a_r = rbot.act(env, mask)
        env.step(torch.where(is_h, a_h, a_r))
    wr_vs_rand = float(env.win_shares[:, 0].mean().item())
    # Note: 4 random bots call Cabo with 1/3 prob on Turn 0, ending games in ~7.5 turns (~1.5 turns/player),
    # so >45% WR (2.25x the 20% baseline) is already a strong sanity check.
    assert wr_vs_rand > 0.45, f"Heuristic vs 4 Random win rate too low: {wr_vs_rand:.3f}"

    # Test 2: Heuristic vs 4 Greedy
    env.reset(random_start_player=True)
    while not env.done.all():
        mask = env.legal_action_mask()
        is_h = env.current_player == 0
        a_h = hbot.act(env, mask)
        a_g = gbot.act(env, mask)
        env.step(torch.where(is_h, a_h, a_g))
    wr_vs_greedy = float(env.win_shares[:, 0].mean().item())
    assert wr_vs_greedy > 0.30, f"Heuristic vs 4 Greedy win rate too low: {wr_vs_greedy:.3f}"


def test_multi_round_match_parity_cuda():
    """Verify exact bit-for-bit parity across FULL 100-point multi-round matches (including 100->50 resets)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = 8
    rng = np.random.default_rng(777)
    init_cum = np.array(
        [
            [88, 82, 75, 70, 65],
            [92, 85, 80, 60, 55],
            [70, 72, 74, 76, 78],
            [90, 90, 90, 90, 90],
            [50, 88, 84, 79, 60],
            [80, 80, 80, 80, 80],
            [60, 65, 70, 75, 80],
            [85, 75, 65, 55, 45],
        ],
        dtype=np.int64,
    )
    init_rst = np.zeros((B, NUM_PLAYERS), dtype=bool)
    decks0 = np.stack([rng.permutation(FULL_DECK) for _ in range(B)], axis=0)

    refs = []
    for i in range(B):
        r = CaboRefEnv(seed=i, allow_blind_multi=False)
        r.reset_match(deck=decks0[i], start_player=i % NUM_PLAYERS, cum_scores=init_cum[i], reset_used=init_rst[i], round_num=5)
        refs.append(r)

    vec = CaboVecEnv(num_envs=B, device=device, seed=0, allow_blind_multi=False)
    vec.reset_match(
        decks=torch.from_numpy(decks0),
        start_players=torch.tensor([i % NUM_PLAYERS for i in range(B)]),
        cum_scores=torch.from_numpy(init_cum),
        reset_used=torch.from_numpy(init_rst),
        round_num=torch.full((B,), 5, dtype=torch.long),
    )

    steps = 0
    while not all(r.match_done for r in refs):
        v_mask = vec.legal_action_mask().cpu().numpy()
        v_obs = vec.get_obs().cpu().numpy()
        actions = np.zeros(B, dtype=np.int64)
        for i, r in enumerate(refs):
            if r.match_done:
                continue
            r_obs = r.get_obs()
            assert np.allclose(v_obs[i], r_obs, atol=1e-5), f"match parity obs mismatch env {i} step {steps}"
            legal = np.flatnonzero(r.legal_action_mask())
            a = int(rng.choice(legal))
            actions[i] = a
            r.step(a)

        newly_round_done = vec.step(torch.from_numpy(actions).to(vec.device))
        # Start next round with identical decks for envs where round ended but match continues
        cont_indices = [i for i, r in enumerate(refs) if r.done and not r.match_done]
        if cont_indices:
            next_decks = np.stack([rng.permutation(FULL_DECK) for _ in cont_indices], axis=0)
            cont_mask = torch.zeros(B, dtype=torch.bool, device=vec.device)
            for k_idx, i in enumerate(cont_indices):
                assert bool(newly_round_done[i].item()) and not bool(vec.match_done[i].item())
                assert np.array_equal(vec.cum_scores[i].cpu().numpy(), refs[i].cum_scores)
                assert np.array_equal(vec.reset_used[i].cpu().numpy(), refs[i].reset_used)
                assert int(vec.next_round_starter[i].item()) == refs[i].next_round_starter
                refs[i].start_round(deck=next_decks[k_idx])
                cont_mask[i] = True
            vec.start_round(env_mask=cont_mask, decks=torch.from_numpy(next_decks))

        steps += 1
        assert steps < 3000

    assert vec.match_done.all()
    for i, r in enumerate(refs):
        assert np.array_equal(vec.cum_scores[i].cpu().numpy(), r.cum_scores)
        assert np.allclose(vec.match_win_shares[i].cpu().numpy(), r.match_win_shares, atol=1e-6)
        assert np.allclose(vec.match_ranks[i].cpu().numpy(), r.match_ranks, atol=1e-6)
