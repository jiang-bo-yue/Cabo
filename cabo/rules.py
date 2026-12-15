"""Constants, deck definition, action space, round & 100-point match scoring rules for 5-player Cabo (2nd Ed)."""

from __future__ import annotations

import numpy as np

# Game dimensions
NUM_PLAYERS = 5
INIT_HAND_SIZE = 4
MAX_HAND_SIZE = 6
NUM_CARD_VALUES = 14  # 0..13
DECK_SIZE = 52
MAX_TURNS = 100  # Safety cap per round
HISTORY_LEN = 24  # v3: 3x longer public event memory (~4.5-5 full 5-player orbits!)

# 100-Point Multi-Round Match rules (Cabo 2nd Edition)
MATCH_TARGET_SCORE = 100
MATCH_RESET_SCORE = 50
MAX_ROUNDS_PER_MATCH = 30

EMPTY_SLOT = -1
UNKNOWN_CARD = -1

# Cabo 2nd Edition 52-card deck counts: 0x2, 1..12 x4, 13x2
DECK_COUNTS = np.array(
    [2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2], dtype=np.int64
)
assert int(DECK_COUNTS.sum()) == DECK_SIZE

FULL_DECK = np.repeat(np.arange(NUM_CARD_VALUES, dtype=np.int64), DECK_COUNTS)

# Special power card ranges (triggered ONLY when drawn from deck and discarded)
PEEK_VALUES = (7, 8)
SPY_VALUES = (9, 10)
SWAP_VALUES = (11, 12)

# Turn phases
PHASE_TURN_START = 0
PHASE_RESOLVE_DRAWN = 1
PHASE_MULTI_SELECT = 2
PHASE_PEEK = 3
PHASE_SPY = 4
PHASE_SWAP_OWN = 5
PHASE_SWAP_OPP = 6
NUM_PHASES = 7

# Unified discrete action space (43 actions)
ACT_CABO = 0
ACT_DRAW_DECK = 1
ACT_DRAW_DISCARD = 2
ACT_DISCARD_OR_SKIP = 3
ACT_OWN_SLOT_BASE = 4  # 4..9 -> own slots 0..5
ACT_MULTI_MATCH = 10  # manual multi-select (optional / human UI)
ACT_OPP_SLOT_BASE = 11  # 11..34 -> 4 relative opponents (1..4) x 6 slots (0..5)
ACT_STACK_SLOT_BASE = ACT_OPP_SLOT_BASE + (NUM_PLAYERS - 1) * MAX_HAND_SIZE  # 35..40 -> atomic known-pair/triple stack anchored at slot 0..5
ACT_STACK_SLOT_END = ACT_STACK_SLOT_BASE + MAX_HAND_SIZE  # 41
ACT_BLOAT_2 = ACT_STACK_SLOT_END  # 41 -> atomic intentional 2-card mismatch (+1 card, keep drawn)
ACT_BLOAT_3 = ACT_STACK_SLOT_END + 1  # 42 -> atomic intentional 3-card mismatch (+2 cards: keep drawn + 1 blind deck penalty)
NUM_ACTIONS = ACT_BLOAT_3 + 1  # 43

# Public event types for action history
EVT_NONE = 0
EVT_DRAW_DECK_DISCARD = 1
EVT_DRAW_DECK_SWAP = 2
EVT_DRAW_DISCARD_SWAP = 3
EVT_MULTI_OK = 4
EVT_MULTI_FAIL = 5
EVT_PEEK_OR_SPY = 6
EVT_SWAP_POWER = 7
NUM_EVENT_TYPES = 7

# Card Passport origin categories (100% legal public provenance, moves/updates on Swap!)
ORIGIN_INIT_PEEKED = 0      # Initial slot 0/1 (owner peeked at start, untouched)
ORIGIN_INIT_BLIND = 1       # Initial slot 2/3 (untouched blind card)
ORIGIN_DECK_REPLACE = 2     # Owner drew from deck & actively swapped into slot
ORIGIN_DISCARD_PICK = 3     # Owner drew face-up card from discard into slot
ORIGIN_SWAPPED_BY_SELF = 4  # Owner actively used 11/12 Swap to take this card
ORIGIN_FORCED_OPP_SWAP = 5  # Opponent forced this card into owner's slot via 11/12 Swap!
NUM_CARD_ORIGINS = 6

# Feature dimensions (v5: v3/v4 1260-dim + Card Passport [5-dim public_known_by + 6-dim origin + 1-dim swap_cnt] + history actor_slot!)
GLOBAL_DIM = 64  # 60 round context + 4 match context
CARD_COUNT_DIM = 22  # 18 card-counting + 4 exact-100 snipe legal features
PLAYER_SUMMARY_DIM = 26  # 14 round + 4 match + 4 opp snipe-100 threat + 4 cross-round opponent style
SLOT_FEAT_DIM = 34  # 22 base + 5 public_known_by_rel + 6 card_origin_oh + 1 swap_count
HIST_FEAT_DIM = 17  # 16 base + 1 actor_slot (completes full Swap s_own <-> s_opp tracking!)
NUM_SLOTS_TOTAL = NUM_PLAYERS * MAX_HAND_SIZE  # 30

OBS_DIM = (
    GLOBAL_DIM
    + CARD_COUNT_DIM
    + NUM_PLAYERS * PLAYER_SUMMARY_DIM
    + NUM_SLOTS_TOTAL * SLOT_FEAT_DIM
    + HISTORY_LEN * HIST_FEAT_DIM
)  # 64 + 22 + 130 + 1020 + 408 = 1644

ORACLE_SLOT_DIM = 15  # 14 one-hot + 1 norm val
ORACLE_PLAYER_DIM = 6
ORACLE_DIM = (
    NUM_SLOTS_TOTAL * ORACLE_SLOT_DIM
    + NUM_PLAYERS * ORACLE_PLAYER_DIM
    + NUM_CARD_VALUES
)  # 450 + 30 + 14 = 494

# Symmetric round-boundary match state feature dim (for MatchBoundaryCritic)
MATCH_STATE_DIM = NUM_PLAYERS * 3 + 1  # 5 rel_cum + 5 rel_reset_avail + 5 rel_starter_oh + 1 max_cum = 16


def opp_slot_action(rel_opp: int, slot: int) -> int:
    assert 1 <= rel_opp < NUM_PLAYERS and 0 <= slot < MAX_HAND_SIZE
    return ACT_OPP_SLOT_BASE + (rel_opp - 1) * MAX_HAND_SIZE + slot


def decode_opp_slot_action(action: int) -> tuple[int, int]:
    idx = action - ACT_OPP_SLOT_BASE
    rel_opp = idx // MAX_HAND_SIZE + 1
    slot = idx % MAX_HAND_SIZE
    return rel_opp, slot


def compute_final_scores(
    hands: np.ndarray, cabo_caller: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute single-round Cabo scores, round win shares, and round ranks for 5 players."""
    occupied = hands >= 0
    hand_sizes = occupied.sum(axis=1)
    raw_sums = np.where(occupied, hands, 0).sum(axis=1).astype(np.int64)

    # Kamikaze: exactly 4 cards consisting of two 12s and two 13s
    cnt_12 = (hands == 12).sum(axis=1)
    cnt_13 = (hands == 13).sum(axis=1)
    is_kamikaze = (hand_sizes == 4) & (cnt_12 == 2) & (cnt_13 == 2)

    if is_kamikaze.any():
        scores = np.where(is_kamikaze, 0, 50).astype(np.int64)
    else:
        scores = raw_sums.copy()
        if cabo_caller >= 0:
            min_raw = int(raw_sums.min())
            if raw_sums[cabo_caller] == min_raw:
                scores[cabo_caller] = 0
            else:
                scores[cabo_caller] = raw_sums[cabo_caller] + 10

    min_score = scores.min()
    winners = scores == min_score
    win_shares = winners.astype(np.float32) / float(winners.sum())

    less = (scores[None, :] < scores[:, None]).sum(axis=1)
    equal = (scores[None, :] == scores[:, None]).sum(axis=1) - 1
    ranks = (less + 0.5 * equal).astype(np.float32)
    return scores, win_shares, ranks


def apply_round_to_match(
    cum_scores: np.ndarray,
    reset_used: np.ndarray,
    round_scores: np.ndarray,
    round_num: int,
    prev_starter: int,
) -> dict:
    """Apply round scores to cumulative 100-point match scores (with exact 100 -> 50 once per player).

    Match ends when ANY player has cum_score >= 100 AFTER applying the 100 -> 50 reset,
    or when round_num + 1 >= MAX_ROUNDS_PER_MATCH.
    Lowest cumulative score at match end wins!
    """
    added = cum_scores + round_scores
    hit_100 = (added == MATCH_TARGET_SCORE) & (~reset_used)
    new_cum = np.where(hit_100, MATCH_RESET_SCORE, added).astype(np.int64)
    new_reset_used = reset_used | hit_100
    effective_deltas = (new_cum - cum_scores).astype(np.int64)

    next_round_num = round_num + 1
    match_done = bool((new_cum >= MATCH_TARGET_SCORE).any() or (next_round_num >= MAX_ROUNDS_PER_MATCH))

    # Next round starter: lowest round score, tie-broken clockwise from prev_starter
    min_rs = int(round_scores.min())
    next_starter = prev_starter
    for offset in range(NUM_PLAYERS):
        cand = (prev_starter + offset) % NUM_PLAYERS
        if int(round_scores[cand]) == min_rs:
            next_starter = cand
            break

    match_win_shares = np.zeros(NUM_PLAYERS, dtype=np.float32)
    match_ranks = np.zeros(NUM_PLAYERS, dtype=np.float32)
    if match_done:
        # Official Cabo 2nd Ed tie-breaker: lowest cumulative score wins; ties broken by lowest final-round score!
        tie_key = new_cum * 1000 + round_scores
        min_key = tie_key.min()
        winners = tie_key == min_key
        match_win_shares = winners.astype(np.float32) / float(winners.sum())
        less = (tie_key[None, :] < tie_key[:, None]).sum(axis=1)
        equal = (tie_key[None, :] == tie_key[:, None]).sum(axis=1) - 1
        match_ranks = (less + 0.5 * equal).astype(np.float32)

    return {
        "new_cum": new_cum,
        "new_reset_used": new_reset_used,
        "hit_100": hit_100,
        "effective_deltas": effective_deltas,
        "match_done": match_done,
        "next_starter": next_starter,
        "match_win_shares": match_win_shares,
        "match_ranks": match_ranks,
    }


def action_to_str(action: int, phase: int) -> str:
    if action == ACT_CABO:
        return "CALL_CABO"
    if action == ACT_DRAW_DECK:
        return "DRAW_DECK"
    if action == ACT_DRAW_DISCARD:
        return "DRAW_DISCARD"
    if action == ACT_DISCARD_OR_SKIP:
        return "DISCARD_DRAWN" if phase == PHASE_RESOLVE_DRAWN else "SKIP_POWER"
    if ACT_OWN_SLOT_BASE <= action < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE:
        s = action - ACT_OWN_SLOT_BASE
        if phase == PHASE_RESOLVE_DRAWN:
            return f"SWAP_OWN_SLOT_{s}"
        if phase == PHASE_MULTI_SELECT:
            return f"SELECT_SLOT_{s}"
        if phase == PHASE_PEEK:
            return f"PEEK_SLOT_{s}"
        if phase == PHASE_SWAP_OWN:
            return f"GIVE_OWN_SLOT_{s}"
        return f"OWN_SLOT_{s}"
    if action == ACT_MULTI_MATCH:
        return "START_MULTI_MATCH" if phase == PHASE_RESOLVE_DRAWN else "CONFIRM_MULTI_MATCH"
    if ACT_OPP_SLOT_BASE <= action < ACT_STACK_SLOT_BASE:
        rel, s = decode_opp_slot_action(action)
        verb = "SPY" if phase == PHASE_SPY else "SWAP_WITH"
        return f"{verb}_OPP+{rel}_SLOT_{s}"
    if ACT_STACK_SLOT_BASE <= action < ACT_STACK_SLOT_END:
        s = action - ACT_STACK_SLOT_BASE
        return f"STACK_KNOWN_SLOT_{s}"
    if action == ACT_BLOAT_2:
        return "BLOAT_2(+1)"
    if action == ACT_BLOAT_3:
        return "BLOAT_3(+2)"
    return f"ACTION_{action}"
