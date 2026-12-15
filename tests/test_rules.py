"""Unit tests for 5-player Cabo rules, edge cases, and information-set non-leakage."""

from __future__ import annotations

import numpy as np
import pytest

from cabo.ref_env import CaboRefEnv
from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_CABO,
    ACT_DISCARD_OR_SKIP,
    ACT_DRAW_DECK,
    ACT_DRAW_DISCARD,
    ACT_MULTI_MATCH,
    ACT_OWN_SLOT_BASE,
    ACT_STACK_SLOT_BASE,
    DECK_COUNTS,
    DECK_SIZE,
    EMPTY_SLOT,
    FULL_DECK,
    NUM_PLAYERS,
    PHASE_PEEK,
    PHASE_RESOLVE_DRAWN,
    PHASE_SPY,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
    UNKNOWN_CARD,
    compute_final_scores,
    opp_slot_action,
)


def _assert_card_conservation(env: CaboRefEnv) -> None:
    counts = np.zeros(14, dtype=np.int64)
    # Remaining draw pile
    for c in env.deck[env.deck_ptr :]:
        counts[c] += 1
    # Discard pile
    for c in env.discard_stack[: env.discard_len]:
        counts[c] += 1
    # Table hands
    for c in env.hands[env.hands >= 0]:
        counts[c] += 1
    # Held drawn card
    if env.has_drawn:
        counts[env.drawn_card] += 1
    assert np.array_equal(counts, DECK_COUNTS), f"Card conservation violated: {counts}"
    assert int(counts.sum()) == DECK_SIZE

    # Also verify unseen_counts is non-negative and matches total unseen count
    for p in range(NUM_PLAYERS):
        uc = env.get_unseen_counts(p)
        assert (uc >= 0).all(), f"Negative unseen counts for player {p}: {uc}"
        n_unknown_slots = int(((env.hands >= 0) & (env.known[p] < 0)).sum())
        hidden_drawn = 1 if (env.has_drawn and p != env.current_player and not env.drawn_from_discard) else 0
        expected_unseen = (DECK_SIZE - env.deck_ptr) + n_unknown_slots + hidden_drawn
        assert int(uc.sum()) == expected_unseen


def _make_custom_deck(prefix: list[int]) -> np.ndarray:
    """Build a valid 52-card Cabo deck starting with `prefix`."""
    rem = DECK_COUNTS.copy()
    for c in prefix:
        rem[c] -= 1
        assert rem[c] >= 0, f"Too many copies of card {c} in prefix"
    tail = np.repeat(np.arange(14, dtype=np.int64), rem)
    return np.concatenate([np.array(prefix, dtype=np.int64), tail])


def test_initial_setup_and_conservation():
    env = CaboRefEnv(seed=7)
    _assert_card_conservation(env)
    assert env.deck_ptr == 21
    assert env.discard_len == 1
    for p in range(NUM_PLAYERS):
        assert (env.hands[p, :4] >= 0).all()
        assert (env.hands[p, 4:] == EMPTY_SLOT).all()
        # Each player knows only own slots 0 and 1
        assert env.known[p, p, 0] == env.hands[p, 0]
        assert env.known[p, p, 1] == env.hands[p, 1]
        assert env.known[p, p, 2] == UNKNOWN_CARD
        assert env.known[p, p, 3] == UNKNOWN_CARD
        for q in range(NUM_PLAYERS):
            if q != p:
                assert (env.known[p, q] == UNKNOWN_CARD).all()


def test_strict_no_information_leakage():
    """Mutating cards hidden from player 0 MUST NOT alter get_obs(0)."""
    env = CaboRefEnv(seed=42)
    obs0_before = env.get_obs(0).copy()

    # Swap player 0's unknown slots (2 and 3) with player 1's unknown slots (0 and 1)
    # Wait: preserve multiset of unseen cards (swap two unknown cards on table or in draw pile)
    tmp = int(env.hands[1, 0])
    env.hands[1, 0] = env.hands[2, 3]
    env.hands[2, 3] = tmp
    # Also shuffle remaining draw pile
    env.deck[env.deck_ptr :] = env.deck[env.deck_ptr :][::-1]
    # Also swap player 0's own unknown slot 2 with a draw pile card
    tmp2 = int(env.hands[0, 2])
    env.hands[0, 2] = env.deck[env.deck_ptr]
    env.deck[env.deck_ptr] = tmp2

    obs0_after = env.get_obs(0)
    assert np.allclose(obs0_before, obs0_after, atol=0.0), "Information leakage detected in get_obs!"


def test_powers_peek_spy_swap_knowledge():
    # Craft deck:
    # P0: [1, 2, 11, 12], P1: [0, 3, 4, 5], P2..P4: 12 cards, discard: [6]
    # Draw pile top 3 cards: [7 (Peek), 9 (Spy), 11 (Swap)]
    prefix = [
        1, 2, 11, 12,  # P0
        0, 3, 4, 5,    # P1
        1, 2, 3, 4,    # P2
        5, 6, 6, 8,    # P3
        8, 9, 10, 10,  # P4
        6,             # initial discard
        7,             # P0 draws 7 (Peek)
        9,             # P1 draws 9 (Spy)
        11,            # P2 draws 11 (Swap)
    ]
    deck = _make_custom_deck(prefix)
    env = CaboRefEnv(seed=0)
    env.reset(deck=deck, start_player=0)

    # P0 draws 7, discards -> PHASE_PEEK -> peeks own slot 2 (value 11)
    env.step(ACT_DRAW_DECK)
    assert env.phase == PHASE_RESOLVE_DRAWN
    env.step(ACT_DISCARD_OR_SKIP)
    assert env.phase == PHASE_PEEK
    env.step(ACT_OWN_SLOT_BASE + 2)
    assert env.known[0, 0, 2] == 11
    assert env.known[1, 0, 2] == UNKNOWN_CARD
    assert env.current_player == 1
    _assert_card_conservation(env)

    # P1 draws 9, discards -> PHASE_SPY -> spies P0 slot 2 (value 11)
    env.step(ACT_DRAW_DECK)
    env.step(ACT_DISCARD_OR_SKIP)
    assert env.phase == PHASE_SPY
    # From P1, P0 is rel_opp = (0 - 1) % 5 = 4
    env.step(opp_slot_action(4, 2))
    assert env.known[1, 0, 2] == 11
    assert env.known[2, 0, 2] == UNKNOWN_CARD
    assert env.current_player == 2
    _assert_card_conservation(env)

    # P2 draws 11, discards -> PHASE_SWAP_OWN -> gives own slot 0 (val 1, known to P2)
    # -> PHASE_SWAP_OPP -> swaps with P0 slot 2 (val 11, known to P0 and P1!)
    env.step(ACT_DRAW_DECK)
    env.step(ACT_DISCARD_OR_SKIP)
    assert env.phase == PHASE_SWAP_OWN
    env.step(ACT_OWN_SLOT_BASE + 0)
    assert env.phase == PHASE_SWAP_OPP
    # From P2, P0 is rel_opp = (0 - 2) % 5 = 3
    env.step(opp_slot_action(3, 2))
    assert env.hands[2, 0] == 11
    assert env.hands[0, 2] == 1
    # Knowledge swap check:
    # P0 & P1 knew old (P0, 2) == 11 -> now they know (P2, 0) == 11, and (P0, 2) is UNKNOWN to them!
    assert env.known[0, 2, 0] == 11
    assert env.known[1, 2, 0] == 11
    assert env.known[0, 0, 2] == UNKNOWN_CARD
    assert env.known[1, 0, 2] == UNKNOWN_CARD
    # P2 knew old (P2, 0) == 1 -> now P2 knows (P0, 2) == 1, and (P2, 0) is UNKNOWN to P2!
    assert env.known[2, 0, 2] == 1
    assert env.known[2, 2, 0] == UNKNOWN_CARD
    _assert_card_conservation(env)


def test_multi_card_match_success_and_failure():
    # P0 has [5, 5, 9, 10], P1 has [1, 2, 3, 4], discard = [0], next draw = [2, 3]
    prefix = [
        5, 5, 9, 10,   # P0
        1, 2, 3, 4,    # P1
        1, 2, 3, 4,    # P2
        6, 6, 7, 7,    # P3
        8, 8, 9, 10,   # P4
        0,             # discard
        2,             # P0 draw
        3,             # P1 draw
    ]
    env = CaboRefEnv(seed=0)
    env.reset(deck=_make_custom_deck(prefix), start_player=0)

    # P0 draws 2 from deck, multi-matches slots 0 and 1 (both 5!) -> hand size shrinks 4 -> 3
    env.step(ACT_DRAW_DECK)
    env.step(ACT_MULTI_MATCH)
    env.step(ACT_OWN_SLOT_BASE + 0)
    env.step(ACT_OWN_SLOT_BASE + 1)
    env.step(ACT_MULTI_MATCH)
    assert env.hands[0, 0] == 2
    assert env.hands[0, 1] == EMPTY_SLOT
    assert int((env.hands[0] >= 0).sum()) == 3
    assert env.discard_len == 3  # 0, 5, 5
    assert env._discard_top() == 5
    _assert_card_conservation(env)

    # P1 draws 3 from deck, attempts failed multi-match on slots 0 (1) and 1 (2) -> hand grows 4 -> 5, both revealed
    env.step(ACT_DRAW_DECK)
    env.step(ACT_MULTI_MATCH)
    env.step(ACT_OWN_SLOT_BASE + 0)
    env.step(ACT_OWN_SLOT_BASE + 1)
    env.step(ACT_MULTI_MATCH)
    assert int((env.hands[1] >= 0).sum()) == 5
    assert env.hands[1, 4] == 3
    assert env.is_public[1, 0] and env.is_public[1, 1]
    assert (env.known[:, 1, 0] == 1).all()
    assert (env.known[:, 1, 1] == 2).all()
    assert env.known[1, 1, 4] == 3
    assert env.known[0, 1, 4] == UNKNOWN_CARD
    _assert_card_conservation(env)


def test_cabo_scoring_and_kamikaze():
    # Case 1: Caller strictly lowest -> gets 0
    hands = np.full((5, 6), EMPTY_SLOT, dtype=np.int64)
    hands[0, :4] = [0, 1, 1, 2]  # 4
    hands[1, :4] = [2, 2, 2, 2]  # 8
    hands[2, :4] = [3, 3, 3, 3]  # 12
    hands[3, :4] = [4, 4, 4, 4]  # 16
    hands[4, :4] = [5, 5, 5, 5]  # 20
    scores, wins, ranks = compute_final_scores(hands, cabo_caller=0)
    assert scores.tolist() == [0, 8, 12, 16, 20]
    assert wins[0] == 1.0

    # Case 2: Caller tied for lowest raw sum -> caller gets 0 and wins outright!
    hands[1, :4] = [0, 1, 1, 2]  # also 4
    scores, wins, ranks = compute_final_scores(hands, cabo_caller=0)
    assert scores.tolist() == [0, 4, 12, 16, 20]
    assert wins[0] == 1.0

    # Case 3: Caller fails to be lowest -> +10 penalty!
    scores, wins, ranks = compute_final_scores(hands, cabo_caller=2)
    assert scores[2] == 22
    assert np.isclose(wins[0], 0.5) and np.isclose(wins[1], 0.5)

    # Case 4: Kamikaze (two 12s + two 13s) overrides everything!
    hands[4, :4] = [12, 12, 13, 13]
    scores, wins, ranks = compute_final_scores(hands, cabo_caller=0)
    assert scores.tolist() == [50, 50, 50, 50, 0]
    assert wins[4] == 1.0


def test_cabo_final_round_exact_turns():
    env = CaboRefEnv(seed=99)
    # P0 calls CABO on turn 0 -> P1, P2, P3, P4 each get exactly 1 turn, then done!
    env.step(ACT_CABO)
    assert env.cabo_caller == 0
    assert env.cabo_turns_left == 4
    assert not env.done

    for expected_p in [1, 2, 3, 4]:
        assert env.current_player == expected_p
        # Draw from discard and swap slot 0 (1-turn action without powers)
        env.step(ACT_DRAW_DISCARD)
        env.step(ACT_OWN_SLOT_BASE + 0)
        _assert_card_conservation(env)
        if expected_p < 4:
            assert not env.done
        else:
            assert env.done
            assert env.final_scores is not None


def test_random_playouts_conservation():
    rng = np.random.default_rng(2026)
    for g in range(25):
        env = CaboRefEnv(seed=g)
        steps = 0
        while not env.done:
            mask = env.legal_action_mask()
            legal = np.flatnonzero(mask)
            assert len(legal) > 0
            a = int(rng.choice(legal))
            env.step(a)
            _assert_card_conservation(env)
            steps += 1
            assert steps < 1000
        assert env.final_scores is not None
        assert np.isclose(env.win_shares.sum(), 1.0)


def test_match_100_reset_to_50_and_termination():
    from cabo.rules import apply_round_to_match

    # Player 0 lands on EXACTLY 100 -> resets to 50, match continues!
    cum = np.array([88, 70, 60, 50, 40], dtype=np.int64)
    rst = np.array([False, False, False, False, False], dtype=bool)
    r_sc = np.array([12, 15, 20, 10, 8], dtype=np.int64)
    out = apply_round_to_match(cum, rst, r_sc, round_num=4, prev_starter=0)
    assert out["new_cum"].tolist() == [50, 85, 80, 60, 48]
    assert out["new_reset_used"].tolist() == [True, False, False, False, False]
    assert out["effective_deltas"].tolist() == [-38, 15, 20, 10, 8]
    assert out["match_done"] is False
    assert out["next_starter"] == 4  # P4 had lowest round score (8)

    # Next round: P0 hits 100 AGAIN (reset_used is True!) -> does NOT reset, match ENDS!
    # P4 has lowest cumulative score (48 + 10 = 58) -> P4 wins the match!
    r_sc2 = np.array([50, 10, 12, 14, 10], dtype=np.int64)
    out2 = apply_round_to_match(out["new_cum"], out["new_reset_used"], r_sc2, round_num=5, prev_starter=4)
    assert out2["new_cum"].tolist() == [100, 95, 92, 74, 58]
    assert out2["match_done"] is True
    assert out2["match_win_shares"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert out2["match_ranks"][4] == 0.0
    assert out2["match_ranks"][0] == 4.0


def test_atomic_stacking_dedup_and_execution():
    """Verify 1-step atomic known-pair/triple stacking legality, deduplication, and execution."""
    # P0 has [5, 5, 5, 2]; initial peek knows slots 0 and 1 (both 5!), slot 2 is UNKNOWN 5.
    prefix = [
        5, 5, 5, 2,    # P0
        1, 2, 3, 4,    # P1
        1, 2, 3, 4,    # P2
        6, 6, 7, 7,    # P3
        8, 8, 9, 10,   # P4
        0,             # discard
        1,             # P0 draws 1
    ]
    env = CaboRefEnv(seed=0, allow_blind_multi=False)
    env.reset(deck=_make_custom_deck(prefix), start_player=0)
    env.step(ACT_DRAW_DECK)

    mask = env.legal_action_mask()
    # Blind multi-select disabled
    assert not mask[ACT_MULTI_MATCH]
    # Only lowest-indexed slot (slot 0) of the known 5s is legal (deduplicated from slot 1!)
    assert mask[ACT_STACK_SLOT_BASE + 0]
    assert not mask[ACT_STACK_SLOT_BASE + 1]
    assert not mask[ACT_STACK_SLOT_BASE + 2]
    assert not mask[ACT_STACK_SLOT_BASE + 3]

    # Execute 1-step atomic stack on slot 0 -> replaces ONLY the 2 KNOWN 5s (slots 0 & 1), NOT unknown slot 2!
    env.step(ACT_STACK_SLOT_BASE + 0)
    assert env.hands[0, 0] == 1
    assert env.hands[0, 1] == EMPTY_SLOT
    assert env.hands[0, 2] == 5  # untouched because P0 did NOT legally know slot 2!
    assert env.hands[0, 3] == 2
    assert env.known[0, 0, 0] == 1
    assert env.known[0, 0, 2] == UNKNOWN_CARD
    assert env.multi_successes[0] == 1
    assert env.current_player == 1
    _assert_card_conservation(env)


def test_failed_3card_match_extra_penalty():
    """Official Cabo 2nd Ed: failing a 3+ card match reveals all 3, keeps drawn (+1), AND draws 1 extra blind card (+2 total)."""
    prefix = [
        12, 5, 9, 4,   # P0: known 12, 5; unknown 9, 4
        1, 2, 3, 4,    # P1
        1, 2, 3, 4,    # P2
        5, 6, 7, 8,    # P3
        6, 7, 8, 9,    # P4
        0,             # discard
        11,            # P0 draws 11
        13,            # extra blind penalty card on top of deck!
    ]
    env = CaboRefEnv(seed=0, allow_blind_multi=True)
    env.reset(deck=_make_custom_deck(prefix), start_player=0)
    env.step(ACT_DRAW_DECK)
    ptr_after_draw = env.deck_ptr

    # Manual 3-card mismatch on slots 0, 1, 2 (12, 5, 9)
    env.step(ACT_MULTI_MATCH)
    env.step(ACT_OWN_SLOT_BASE + 0)
    env.step(ACT_OWN_SLOT_BASE + 1)
    env.step(ACT_OWN_SLOT_BASE + 2)
    env.step(ACT_MULTI_MATCH)

    assert (env.hands[0] >= 0).sum() == 6  # 4 + drawn(11) + blind penalty(13) = 6 cards!
    assert env.hands[0, 4] == 11
    assert env.hands[0, 5] == 13
    assert env.deck_ptr == ptr_after_draw + 1
    # Slid slots 0, 1, 2 flipped face-up to everyone
    assert bool(env.is_public[0, 0]) and bool(env.is_public[0, 1]) and bool(env.is_public[0, 2])
    assert int(env.known[1, 0, 2]) == 9
    # Extra penalty card at slot 5 is face-down & unknown to EVERYONE (including owner P0!)
    assert not bool(env.is_public[0, 5])
    assert int(env.known[0, 0, 5]) == UNKNOWN_CARD
    assert int(env.known[1, 0, 5]) == UNKNOWN_CARD
    _assert_card_conservation(env)


def test_atomic_bloat_2_and_3_parity():
    """Verify ACT_BLOAT_2 (+1 card) and ACT_BLOAT_3 (+2 cards + free dark-card reveal) match bit-for-bit in Ref & Vec env."""
    import torch
    from cabo.vec_env import CaboVecEnv

    prefix = [
        12, 5, 9, 4,   # P0: known 12, 5; unknown 9, 4
        1, 2, 3, 4,    # P1
        1, 2, 3, 4,    # P2
        5, 6, 7, 8,    # P3
        6, 7, 8, 9,    # P4
        0,             # discard
        11,            # P0 draws 11
        13,            # extra blind penalty card for ACT_BLOAT_3
    ]
    deck = _make_custom_deck(prefix)
    for act, exp_cards, exp_pub2 in [(ACT_BLOAT_2, 5, False), (ACT_BLOAT_3, 6, True)]:
        ref = CaboRefEnv(seed=0, allow_blind_multi=False)
        ref.reset(deck=deck.copy(), start_player=0)

        vec = CaboVecEnv(num_envs=1, device="cpu", seed=0, allow_blind_multi=False)
        vec.reset_match(
            decks=torch.from_numpy(deck.copy()).unsqueeze(0),
            start_players=torch.zeros(1, dtype=torch.long),
        )

        ref.step(ACT_DRAW_DECK)
        vec.step(torch.tensor([ACT_DRAW_DECK], dtype=torch.long))
        assert np.array_equal(ref.legal_action_mask(), vec.legal_action_mask()[0].numpy())
        assert ref.legal_action_mask()[act]

        ref.step(act)
        vec.step(torch.tensor([act], dtype=torch.long))

        assert int((ref.hands[0] >= 0).sum()) == exp_cards
        assert bool(ref.is_public[0, 2]) == exp_pub2
        assert np.array_equal(ref.hands, vec.hands[0].numpy())
        assert np.array_equal(ref.known, vec.known[0].numpy())
        assert np.array_equal(ref.is_public, vec.is_public[0].numpy())
        assert np.array_equal(ref.public_known_by, vec.public_known_by[0].numpy())
        assert np.array_equal(ref.card_origin, vec.card_origin[0].numpy())
        assert int(ref.deck_ptr) == int(vec.deck_ptr[0].item())
        assert np.allclose(ref.get_obs(ref.current_player), vec.get_obs()[0].numpy(), atol=1e-5)
        _assert_card_conservation(ref)
