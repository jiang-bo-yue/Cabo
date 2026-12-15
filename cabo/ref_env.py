"""Pure-Python/NumPy reference environment for 5-player 100-Point Multi-Round Cabo (2nd Edition)."""

from __future__ import annotations

from typing import Optional

import numpy as np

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
    ACT_STACK_SLOT_END,
    DECK_COUNTS,
    DECK_SIZE,
    EMPTY_SLOT,
    EVT_DRAW_DECK_DISCARD,
    EVT_DRAW_DECK_SWAP,
    EVT_DRAW_DISCARD_SWAP,
    EVT_MULTI_FAIL,
    EVT_MULTI_OK,
    EVT_NONE,
    EVT_PEEK_OR_SPY,
    EVT_SWAP_POWER,
    FULL_DECK,
    HISTORY_LEN,
    INIT_HAND_SIZE,
    MATCH_STATE_DIM,
    MATCH_TARGET_SCORE,
    MAX_HAND_SIZE,
    MAX_TURNS,
    NUM_ACTIONS,
    NUM_CARD_ORIGINS,
    NUM_CARD_VALUES,
    NUM_PHASES,
    NUM_PLAYERS,
    NUM_SLOTS_TOTAL,
    OBS_DIM,
    ORACLE_DIM,
    ORIGIN_DECK_REPLACE,
    ORIGIN_DISCARD_PICK,
    ORIGIN_FORCED_OPP_SWAP,
    ORIGIN_INIT_BLIND,
    ORIGIN_INIT_PEEKED,
    ORIGIN_SWAPPED_BY_SELF,
    PEEK_VALUES,
    PHASE_MULTI_SELECT,
    PHASE_PEEK,
    PHASE_RESOLVE_DRAWN,
    PHASE_SPY,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
    PLAYER_SUMMARY_DIM,
    SLOT_FEAT_DIM,
    HIST_FEAT_DIM,
    SPY_VALUES,
    SWAP_VALUES,
    UNKNOWN_CARD,
    apply_round_to_match,
    compute_final_scores,
    decode_opp_slot_action,
    opp_slot_action,
)


class CaboRefEnv:
    """Single-table 5-player 100-point multi-round Cabo reference environment."""

    def __init__(self, seed: Optional[int] = None, allow_blind_multi: bool = True):
        self.rng = np.random.default_rng(seed)
        self.allow_blind_multi = bool(allow_blind_multi)
        self.reset_match()

    def reset_match(
        self,
        deck: Optional[np.ndarray] = None,
        start_player: int = 0,
        cum_scores: Optional[np.ndarray] = None,
        reset_used: Optional[np.ndarray] = None,
        round_num: int = 0,
    ) -> dict:
        """Start a new 100-point match (optionally from custom cumulative scores)."""
        if cum_scores is None:
            self.cum_scores = np.zeros(NUM_PLAYERS, dtype=np.int64)
        else:
            self.cum_scores = np.asarray(cum_scores, dtype=np.int64).copy()
        if reset_used is None:
            self.reset_used = np.zeros(NUM_PLAYERS, dtype=bool)
        else:
            self.reset_used = np.asarray(reset_used, dtype=bool).copy()

        self.round_num = int(round_num)
        self.match_done = False
        self.match_win_shares: Optional[np.ndarray] = None
        self.match_ranks: Optional[np.ndarray] = None
        self.last_hit_100 = np.zeros(NUM_PLAYERS, dtype=bool)
        self.last_effective_deltas = np.zeros(NUM_PLAYERS, dtype=np.int64)
        # v3: Cross-round legal public opponent-modeling accumulators (reset each 100-pt match)
        self.match_cabo_calls = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.match_cabo_fails = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.match_score_sum = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.match_disc_draws = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.next_round_starter = int(start_player)
        return self.start_round(deck=deck, start_player=start_player)

    def reset(
        self,
        deck: Optional[np.ndarray] = None,
        start_player: int = 0,
    ) -> dict:
        """Alias for reset_match (backward compatible with single-round tests)."""
        return self.reset_match(deck=deck, start_player=start_player)

    def start_round(
        self,
        deck: Optional[np.ndarray] = None,
        start_player: Optional[int] = None,
    ) -> dict:
        """Deal a fresh round within the ongoing 100-point match."""
        if start_player is None:
            start_player = self.next_round_starter
        self.round_starter = int(start_player)

        if deck is None:
            self.deck = self.rng.permutation(FULL_DECK).astype(np.int64)
        else:
            self.deck = np.asarray(deck, dtype=np.int64).copy()
            assert self.deck.shape == (DECK_SIZE,)

        self.hands = np.full((NUM_PLAYERS, MAX_HAND_SIZE), EMPTY_SLOT, dtype=np.int64)
        ptr = 0
        for p in range(NUM_PLAYERS):
            self.hands[p, :INIT_HAND_SIZE] = self.deck[ptr : ptr + INIT_HAND_SIZE]
            ptr += INIT_HAND_SIZE

        self.discard_stack = np.full(DECK_SIZE, EMPTY_SLOT, dtype=np.int64)
        self.discard_stack[0] = self.deck[ptr]
        self.discard_len = 1
        ptr += 1
        self.deck_ptr = ptr

        self.known = np.full(
            (NUM_PLAYERS, NUM_PLAYERS, MAX_HAND_SIZE), UNKNOWN_CARD, dtype=np.int64
        )
        for p in range(NUM_PLAYERS):
            self.known[p, p, 0] = self.hands[p, 0]
            self.known[p, p, 1] = self.hands[p, 1]

        self.is_public = np.zeros((NUM_PLAYERS, MAX_HAND_SIZE), dtype=bool)
        self.slot_last_changed = np.zeros((NUM_PLAYERS, MAX_HAND_SIZE), dtype=np.int64)

        # v5: 100% legal public Card Passport (moves with the card on Swap!)
        self.public_known_by = np.zeros((NUM_PLAYERS, MAX_HAND_SIZE, NUM_PLAYERS), dtype=bool)
        self.card_origin = np.full((NUM_PLAYERS, MAX_HAND_SIZE), -1, dtype=np.int64)
        self.card_swap_count = np.zeros((NUM_PLAYERS, MAX_HAND_SIZE), dtype=np.int64)
        for p in range(NUM_PLAYERS):
            self.public_known_by[p, 0, p] = True
            self.public_known_by[p, 1, p] = True
            self.card_origin[p, 0] = ORIGIN_INIT_PEEKED
            self.card_origin[p, 1] = ORIGIN_INIT_PEEKED
            self.card_origin[p, 2] = ORIGIN_INIT_BLIND
            self.card_origin[p, 3] = ORIGIN_INIT_BLIND

        self.discard_draws_count = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.last_discard_draw_val = np.full(NUM_PLAYERS, -1, dtype=np.int64)
        self.peeks_used = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.spies_used = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.swaps_used = np.zeros(NUM_PLAYERS, dtype=np.int64)
        self.multi_successes = np.zeros(NUM_PLAYERS, dtype=np.int64)

        self.history = np.zeros((HISTORY_LEN, 7), dtype=np.int64)
        self.history[:, 0] = -1
        self.history[:, 2] = -1
        self.history[:, 4] = -1
        self.history[:, 5] = -1
        self.history[:, 6] = -1

        self.current_player = int(start_player)
        self.phase = PHASE_TURN_START
        self.turn_count = 0
        self.cabo_caller = -1
        self.cabo_turns_left = 0

        self.has_drawn = False
        self.drawn_card = -1
        self.drawn_from_discard = False
        self.multi_selected = np.zeros(MAX_HAND_SIZE, dtype=bool)
        self.swap_own_slot = -1

        self.done = False  # round_done
        self.final_scores: Optional[np.ndarray] = None  # round scores
        self.win_shares: Optional[np.ndarray] = None  # round win shares
        self.ranks: Optional[np.ndarray] = None  # round ranks

        return self.get_state_dict()

    def _push_history(
        self,
        actor: int,
        event_type: int,
        card_val: int = -1,
        num_cards: int = 0,
        target_player: int = -1,
        target_slot: int = -1,
        actor_slot: int = -1,
    ) -> None:
        self.history[:-1] = self.history[1:]
        self.history[-1] = [
            actor,
            event_type,
            card_val,
            num_cards,
            target_player,
            target_slot,
            actor_slot,
        ]

    def _push_discard(self, card: int) -> None:
        self.discard_stack[self.discard_len] = card
        self.discard_len += 1

    def _pop_discard(self) -> int:
        assert self.discard_len > 0
        self.discard_len -= 1
        card = int(self.discard_stack[self.discard_len])
        self.discard_stack[self.discard_len] = EMPTY_SLOT
        return card

    def _discard_top(self) -> int:
        if self.discard_len <= 0:
            return -1
        return int(self.discard_stack[self.discard_len - 1])

    def legal_action_mask(self) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if self.done:
            return mask

        p = self.current_player
        own_occ = self.hands[p] >= 0
        hand_size = int(own_occ.sum())

        if self.phase == PHASE_TURN_START:
            if self.cabo_caller == -1:
                mask[ACT_CABO] = True
            if self.deck_ptr < DECK_SIZE:
                mask[ACT_DRAW_DECK] = True
            if self.discard_len > 0:
                mask[ACT_DRAW_DISCARD] = True

        elif self.phase == PHASE_RESOLVE_DRAWN:
            if not self.drawn_from_discard:
                mask[ACT_DISCARD_OR_SKIP] = True
            for s in range(MAX_HAND_SIZE):
                if own_occ[s]:
                    mask[ACT_OWN_SLOT_BASE + s] = True
            if self.allow_blind_multi and 2 <= hand_size < MAX_HAND_SIZE:
                mask[ACT_MULTI_MATCH] = True
            # Atomic 1-step stacking of legally known matching slots (deduplicated to lowest index per value)
            seen_vals: set[int] = set()
            has_unk = False
            for s in range(MAX_HAND_SIZE):
                if own_occ[s]:
                    kv = int(self.known[p, p, s])
                    if kv < 0:
                        has_unk = True
                    elif kv not in seen_vals:
                        seen_vals.add(kv)
                        cnt = int(((self.hands[p] >= 0) & (self.known[p, p] == kv)).sum())
                        if cnt >= 2:
                            mask[ACT_STACK_SLOT_BASE + s] = True
            # Atomic intentional mismatch bloat actions (+1 card via 2-card fail, +2 cards via 3-card fail)
            can_bloat_mismatch = has_unk or (len(seen_vals) >= 2)
            if can_bloat_mismatch and 2 <= hand_size < MAX_HAND_SIZE:
                mask[ACT_BLOAT_2] = True
            if can_bloat_mismatch and 3 <= hand_size <= MAX_HAND_SIZE - 2 and self.deck_ptr < DECK_SIZE:
                mask[ACT_BLOAT_3] = True

        elif self.phase == PHASE_MULTI_SELECT:
            sel_count = int(self.multi_selected.sum())
            if sel_count < 4:
                for s in range(MAX_HAND_SIZE):
                    if own_occ[s] and not self.multi_selected[s]:
                        mask[ACT_OWN_SLOT_BASE + s] = True
            if sel_count >= 2:
                mask[ACT_MULTI_MATCH] = True

        elif self.phase == PHASE_PEEK:
            mask[ACT_DISCARD_OR_SKIP] = True
            for s in range(MAX_HAND_SIZE):
                if own_occ[s]:
                    mask[ACT_OWN_SLOT_BASE + s] = True

        elif self.phase == PHASE_SPY:
            mask[ACT_DISCARD_OR_SKIP] = True
            for rel in range(1, NUM_PLAYERS):
                opp = (p + rel) % NUM_PLAYERS
                for s in range(MAX_HAND_SIZE):
                    if self.hands[opp, s] >= 0:
                        mask[opp_slot_action(rel, s)] = True

        elif self.phase == PHASE_SWAP_OWN:
            mask[ACT_DISCARD_OR_SKIP] = True
            for s in range(MAX_HAND_SIZE):
                if own_occ[s]:
                    mask[ACT_OWN_SLOT_BASE + s] = True

        elif self.phase == PHASE_SWAP_OPP:
            for rel in range(1, NUM_PLAYERS):
                opp = (p + rel) % NUM_PLAYERS
                for s in range(MAX_HAND_SIZE):
                    if self.hands[opp, s] >= 0:
                        mask[opp_slot_action(rel, s)] = True

        return mask

    def _select_bloat_slots(self, p: int, target_k: int) -> np.ndarray:
        """Deterministically pick 2 or 3 occupied slots using ONLY player p's legal knowledge."""
        own_occ = self.hands[p] >= 0
        own_k = self.known[p, p]
        own_pub = self.is_public[p]

        sc1 = np.full(MAX_HAND_SIZE, -1000, dtype=np.int64)
        for s in range(MAX_HAND_SIZE):
            if not own_occ[s]:
                continue
            if own_k[s] >= 0:
                sc1[s] = (300 if own_pub[s] else 200) + (MAX_HAND_SIZE - 1 - s)
            else:
                sc1[s] = 100 + (MAX_HAND_SIZE - 1 - s)
        s1 = int(np.argmax(sc1))
        k1 = int(own_k[s1])

        sc2 = np.full(MAX_HAND_SIZE, -1000, dtype=np.int64)
        for s in range(MAX_HAND_SIZE):
            if (not own_occ[s]) or s == s1:
                continue
            tie = MAX_HAND_SIZE - 1 - s
            if k1 >= 0 and own_k[s] >= 0 and int(own_k[s]) != k1:
                sc2[s] = 300 + (20 if own_pub[s] else 0) + tie
            elif own_k[s] < 0:
                sc2[s] = 200 + tie
            elif k1 < 0 and own_k[s] >= 0:
                sc2[s] = 200 + (20 if own_pub[s] else 0) + tie
            else:
                sc2[s] = 50 + tie
        s2 = int(np.argmax(sc2))

        if target_k == 2:
            return np.array(sorted([s1, s2]), dtype=np.int64)

        sc3 = np.full(MAX_HAND_SIZE, -1000, dtype=np.int64)
        for s in range(MAX_HAND_SIZE):
            if (not own_occ[s]) or s == s1 or s == s2:
                continue
            tie = MAX_HAND_SIZE - 1 - s
            if own_k[s] < 0:
                sc3[s] = 300 + tie
            elif own_pub[s]:
                sc3[s] = 200 + tie
            else:
                sc3[s] = 100 + tie
        s3 = int(np.argmax(sc3))
        return np.array(sorted([s1, s2, s3]), dtype=np.int64)

    def _resolve_multi_sel(self, p: int, sel_slots: np.ndarray) -> None:
        """Resolve official Cabo 2nd-Edition multi-card match (success stack, or fail +1 / 3+ fail +2)."""
        vals = self.hands[p, sel_slots]
        matched = bool(np.all(vals == vals[0]))
        k = len(sel_slots)

        if matched:
            matched_val = int(vals[0])
            first_s = int(sel_slots[0])
            for _ in range(k):
                self._push_discard(matched_val)
            self.hands[p, first_s] = self.drawn_card
            self.slot_last_changed[p, first_s] = self.turn_count + 1
            self.card_swap_count[p, first_s] = 0
            if self.drawn_from_discard:
                self.known[:, p, first_s] = self.drawn_card
                self.is_public[p, first_s] = True
                self.public_known_by[p, first_s, :] = True
                self.card_origin[p, first_s] = ORIGIN_DISCARD_PICK
            else:
                self.known[:, p, first_s] = UNKNOWN_CARD
                self.known[p, p, first_s] = self.drawn_card
                self.is_public[p, first_s] = False
                self.public_known_by[p, first_s, :] = False
                self.public_known_by[p, first_s, p] = True
                self.card_origin[p, first_s] = ORIGIN_DECK_REPLACE

            for s in sel_slots[1:]:
                self.hands[p, s] = EMPTY_SLOT
                self.known[:, p, s] = UNKNOWN_CARD
                self.is_public[p, s] = False
                self.public_known_by[p, s, :] = False
                self.card_origin[p, s] = -1
                self.card_swap_count[p, s] = 0
                self.slot_last_changed[p, s] = self.turn_count + 1

            self.multi_successes[p] += 1
            self._push_history(
                p, EVT_MULTI_OK, card_val=matched_val, num_cards=k, target_slot=first_s, actor_slot=first_s
            )
        else:
            for s in sel_slots:
                self.known[:, p, s] = self.hands[p, s]
                self.is_public[p, s] = True
                self.public_known_by[p, s, :] = True
            empty_slots = np.flatnonzero(self.hands[p] == EMPTY_SLOT)
            assert len(empty_slots) > 0
            new_s = int(empty_slots[0])
            self.hands[p, new_s] = self.drawn_card
            self.slot_last_changed[p, new_s] = self.turn_count + 1
            self.card_swap_count[p, new_s] = 0
            if self.drawn_from_discard:
                self.known[:, p, new_s] = self.drawn_card
                self.is_public[p, new_s] = True
                self.public_known_by[p, new_s, :] = True
                self.card_origin[p, new_s] = ORIGIN_DISCARD_PICK
            else:
                self.known[:, p, new_s] = UNKNOWN_CARD
                self.known[p, p, new_s] = self.drawn_card
                self.is_public[p, new_s] = False
                self.public_known_by[p, new_s, :] = False
                self.public_known_by[p, new_s, p] = True
                self.card_origin[p, new_s] = ORIGIN_DECK_REPLACE

            # Official Cabo 2nd Edition: failed 3+ card match draws 1 EXTRA blind penalty card from deck!
            if k >= 3 and self.deck_ptr < DECK_SIZE and len(empty_slots) >= 2:
                pen_s = int(empty_slots[1])
                pen_card = int(self.deck[self.deck_ptr])
                self.deck_ptr += 1
                self.hands[p, pen_s] = pen_card
                self.known[:, p, pen_s] = UNKNOWN_CARD
                self.is_public[p, pen_s] = False
                self.public_known_by[p, pen_s, :] = False
                self.card_origin[p, pen_s] = ORIGIN_INIT_BLIND
                self.card_swap_count[p, pen_s] = 0
                self.slot_last_changed[p, pen_s] = self.turn_count + 1

            self._push_history(
                p, EVT_MULTI_FAIL, card_val=-1, num_cards=k, target_slot=new_s, actor_slot=new_s
            )

    def _finish_turn(self, called_cabo: bool = False) -> None:
        self.has_drawn = False
        self.drawn_card = -1
        self.drawn_from_discard = False
        self.multi_selected[:] = False
        self.swap_own_slot = -1
        self.phase = PHASE_TURN_START

        self.turn_count += 1
        if (not called_cabo) and (self.cabo_caller != -1):
            self.cabo_turns_left -= 1

        round_over = (
            (self.cabo_caller != -1 and self.cabo_turns_left <= 0)
            or (self.deck_ptr >= DECK_SIZE)
            or (self.turn_count >= MAX_TURNS)
        )
        if round_over:
            self.done = True
            self.final_scores, self.win_shares, self.ranks = compute_final_scores(
                self.hands, self.cabo_caller
            )
            res = apply_round_to_match(
                self.cum_scores,
                self.reset_used,
                self.final_scores,
                self.round_num,
                self.round_starter,
            )
            self.cum_scores = res["new_cum"]
            self.reset_used = res["new_reset_used"]
            self.last_hit_100 = res["hit_100"]
            self.last_effective_deltas = res["effective_deltas"]
            # Update cross-round public opponent-modeling stats
            if self.cabo_caller >= 0:
                self.match_cabo_calls[self.cabo_caller] += 1
                if int(self.final_scores[self.cabo_caller]) > 0:
                    self.match_cabo_fails[self.cabo_caller] += 1
            self.match_score_sum += self.final_scores
            self.match_disc_draws += self.discard_draws_count
            self.round_num += 1
            self.next_round_starter = int(res["next_starter"])
            self.match_done = bool(res["match_done"])
            if self.match_done:
                self.match_win_shares = res["match_win_shares"]
                self.match_ranks = res["match_ranks"]
        else:
            self.current_player = (self.current_player + 1) % NUM_PLAYERS

    def step(self, action: int) -> dict:
        if self.done:
            raise RuntimeError("Round finished; call start_round() or reset_match().")
        mask = self.legal_action_mask()
        if not (0 <= action < NUM_ACTIONS) or not mask[action]:
            raise ValueError(
                f"Illegal action {action} in phase {self.phase} for player {self.current_player}"
            )

        p = self.current_player

        if self.phase == PHASE_TURN_START:
            if action == ACT_CABO:
                self.cabo_caller = p
                self.cabo_turns_left = NUM_PLAYERS - 1
                self._finish_turn(called_cabo=True)
            elif action == ACT_DRAW_DECK:
                self.drawn_card = int(self.deck[self.deck_ptr])
                self.deck_ptr += 1
                self.has_drawn = True
                self.drawn_from_discard = False
                self.phase = PHASE_RESOLVE_DRAWN
            elif action == ACT_DRAW_DISCARD:
                self.drawn_card = self._pop_discard()
                self.has_drawn = True
                self.drawn_from_discard = True
                self.discard_draws_count[p] += 1
                self.last_discard_draw_val[p] = self.drawn_card
                self.phase = PHASE_RESOLVE_DRAWN

        elif self.phase == PHASE_RESOLVE_DRAWN:
            if action == ACT_DISCARD_OR_SKIP:
                card = self.drawn_card
                self._push_discard(card)
                self._push_history(p, EVT_DRAW_DECK_DISCARD, card_val=card, num_cards=1)
                self.has_drawn = False
                self.drawn_card = -1
                if card in PEEK_VALUES:
                    self.phase = PHASE_PEEK
                elif card in SPY_VALUES:
                    self.phase = PHASE_SPY
                elif card in SWAP_VALUES:
                    self.phase = PHASE_SWAP_OWN
                else:
                    self._finish_turn()

            elif ACT_OWN_SLOT_BASE <= action < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE:
                s = action - ACT_OWN_SLOT_BASE
                old_card = int(self.hands[p, s])
                self.hands[p, s] = self.drawn_card
                self._push_discard(old_card)
                self.slot_last_changed[p, s] = self.turn_count + 1

                if self.drawn_from_discard:
                    self.known[:, p, s] = self.drawn_card
                    self.is_public[p, s] = True
                    self.public_known_by[p, s, :] = True
                    self.card_origin[p, s] = ORIGIN_DISCARD_PICK
                    self.card_swap_count[p, s] = 0
                    self._push_history(
                        p, EVT_DRAW_DISCARD_SWAP, card_val=old_card, num_cards=1, target_slot=s, actor_slot=s
                    )
                else:
                    self.known[:, p, s] = UNKNOWN_CARD
                    self.known[p, p, s] = self.drawn_card
                    self.is_public[p, s] = False
                    self.public_known_by[p, s, :] = False
                    self.public_known_by[p, s, p] = True
                    self.card_origin[p, s] = ORIGIN_DECK_REPLACE
                    self.card_swap_count[p, s] = 0
                    self._push_history(
                        p, EVT_DRAW_DECK_SWAP, card_val=old_card, num_cards=1, target_slot=s, actor_slot=s
                    )
                self._finish_turn()

            elif action == ACT_MULTI_MATCH:
                self.multi_selected[:] = False
                self.phase = PHASE_MULTI_SELECT

            elif ACT_STACK_SLOT_BASE <= action < ACT_STACK_SLOT_END:
                first_s = action - ACT_STACK_SLOT_BASE
                matched_val = int(self.known[p, p, first_s])
                assert matched_val >= 0 and matched_val == int(self.hands[p, first_s])
                sel_slots = np.flatnonzero((self.hands[p] >= 0) & (self.known[p, p] == matched_val))
                k = len(sel_slots)
                assert k >= 2 and int(sel_slots[0]) == first_s
                self._resolve_multi_sel(p, sel_slots)
                self._finish_turn()

            elif action == ACT_BLOAT_2:
                sel_slots = self._select_bloat_slots(p, 2)
                self._resolve_multi_sel(p, sel_slots)
                self._finish_turn()

            elif action == ACT_BLOAT_3:
                sel_slots = self._select_bloat_slots(p, 3)
                self._resolve_multi_sel(p, sel_slots)
                self._finish_turn()

        elif self.phase == PHASE_MULTI_SELECT:
            if ACT_OWN_SLOT_BASE <= action < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE:
                s = action - ACT_OWN_SLOT_BASE
                self.multi_selected[s] = True
            elif action == ACT_MULTI_MATCH:
                sel_slots = np.flatnonzero(self.multi_selected)
                self._resolve_multi_sel(p, sel_slots)
                self._finish_turn()

        elif self.phase == PHASE_PEEK:
            if action != ACT_DISCARD_OR_SKIP:
                s = action - ACT_OWN_SLOT_BASE
                self.known[p, p, s] = self.hands[p, s]
                self.public_known_by[p, s, p] = True
                self.peeks_used[p] += 1
                self._push_history(p, EVT_PEEK_OR_SPY, target_player=p, target_slot=s)
            self._finish_turn()

        elif self.phase == PHASE_SPY:
            if action != ACT_DISCARD_OR_SKIP:
                rel, s = decode_opp_slot_action(action)
                target = (p + rel) % NUM_PLAYERS
                self.known[p, target, s] = self.hands[target, s]
                self.public_known_by[target, s, p] = True
                self.spies_used[p] += 1
                self._push_history(p, EVT_PEEK_OR_SPY, target_player=target, target_slot=s)
            self._finish_turn()

        elif self.phase == PHASE_SWAP_OWN:
            if action == ACT_DISCARD_OR_SKIP:
                self._finish_turn()
            else:
                self.swap_own_slot = action - ACT_OWN_SLOT_BASE
                self.phase = PHASE_SWAP_OPP

        elif self.phase == PHASE_SWAP_OPP:
            rel, s_opp = decode_opp_slot_action(action)
            target = (p + rel) % NUM_PLAYERS
            s_own = self.swap_own_slot

            tmp = int(self.hands[p, s_own])
            self.hands[p, s_own] = self.hands[target, s_opp]
            self.hands[target, s_opp] = tmp

            tmp_k = self.known[:, p, s_own].copy()
            self.known[:, p, s_own] = self.known[:, target, s_opp]
            self.known[:, target, s_opp] = tmp_k

            tmp_pub = bool(self.is_public[p, s_own])
            self.is_public[p, s_own] = self.is_public[target, s_opp]
            self.is_public[target, s_opp] = tmp_pub

            # v5: Card Passport moves with the physical cards on Swap!
            tmp_pkb = self.public_known_by[p, s_own].copy()
            self.public_known_by[p, s_own] = self.public_known_by[target, s_opp]
            self.public_known_by[target, s_opp] = tmp_pkb

            tmp_sc = int(self.card_swap_count[p, s_own])
            self.card_swap_count[p, s_own] = int(self.card_swap_count[target, s_opp]) + 1
            self.card_swap_count[target, s_opp] = tmp_sc + 1

            self.card_origin[p, s_own] = ORIGIN_SWAPPED_BY_SELF
            self.card_origin[target, s_opp] = ORIGIN_FORCED_OPP_SWAP

            self.slot_last_changed[p, s_own] = self.turn_count + 1
            self.slot_last_changed[target, s_opp] = self.turn_count + 1

            self.swaps_used[p] += 1
            self._push_history(
                p, EVT_SWAP_POWER, target_player=target, target_slot=s_opp, actor_slot=s_own
            )
            self._finish_turn()

        return self.get_state_dict()

    def get_unseen_counts(self, player: int) -> np.ndarray:
        counts = DECK_COUNTS.copy()
        if self.discard_len > 0:
            vals, c = np.unique(self.discard_stack[: self.discard_len], return_counts=True)
            counts[vals] -= c
        known_p = self.known[player]
        known_vals = known_p[known_p >= 0]
        if len(known_vals) > 0:
            vals, c = np.unique(known_vals, return_counts=True)
            counts[vals] -= c
        if self.has_drawn and (player == self.current_player or self.drawn_from_discard):
            counts[self.drawn_card] -= 1
        return counts

    def get_match_state_feats(self, player: int) -> np.ndarray:
        """16-dim symmetric match state vector for MatchBoundaryCritic."""
        out = np.zeros(MATCH_STATE_DIM, dtype=np.float32)
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            out[rel] = float(self.cum_scores[ap]) / float(MATCH_TARGET_SCORE)
            out[5 + rel] = 0.0 if self.reset_used[ap] else 1.0
            out[10 + rel] = 1.0 if ap == self.next_round_starter else 0.0
        out[15] = min(float(self.cum_scores.max()) / float(MATCH_TARGET_SCORE), 1.5)
        return out

    def get_obs(self, player: Optional[int] = None) -> np.ndarray:
        """Build 960-dim strictly legal observation vector (includes 100-pt match state)."""
        if player is None:
            player = self.current_player
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        idx = 0

        # 1. Global & Phase + Match Context (64 dims)
        obs[idx + self.phase] = 1.0
        idx += NUM_PHASES  # 7

        can_see_drawn = self.has_drawn and (
            player == self.current_player or self.drawn_from_discard
        )
        obs[idx] = 1.0 if self.has_drawn else 0.0
        obs[idx + 1] = 1.0 if (self.has_drawn and self.drawn_from_discard) else 0.0
        if can_see_drawn:
            obs[idx + 2 + self.drawn_card] = 1.0
            obs[idx + 16] = self.drawn_card / 13.0
        idx += 17  # 24

        dtop = self._discard_top()
        if dtop >= 0:
            obs[idx] = 1.0
            obs[idx + 1 + dtop] = 1.0
        idx += 15  # 39

        obs[idx] = (DECK_SIZE - self.deck_ptr) / 31.0
        obs[idx + 1] = min(self.turn_count / float(MAX_TURNS), 1.0)
        if self.cabo_caller >= 0:
            obs[idx + 2] = 1.0
            rel_caller = (self.cabo_caller - player) % NUM_PLAYERS
            obs[idx + 3 + rel_caller] = 1.0
            obs[idx + 8] = self.cabo_turns_left / 4.0
        idx += 9  # 48

        if player == self.current_player:
            obs[idx : idx + MAX_HAND_SIZE] = self.multi_selected.astype(np.float32)
            if self.swap_own_slot >= 0:
                obs[idx + MAX_HAND_SIZE + self.swap_own_slot] = 1.0
        idx += 12  # 60

        # Match global context (4 dims)
        max_cum = float(self.cum_scores.max())
        min_cum = float(self.cum_scores.min())
        obs[idx] = min(self.round_num / 15.0, 1.0)
        obs[idx + 1] = min(max_cum / 100.0, 1.5)
        obs[idx + 2] = 1.0 if max_cum >= 80.0 else 0.0
        obs[idx + 3] = float(np.clip((float(self.cum_scores[player]) - min_cum) / 50.0, -1.5, 1.5))
        idx += 4  # 64

        # 2. Card-counting stats (18 dims)
        unseen = self.get_unseen_counts(player).astype(np.float32)
        unseen_total = float(unseen.sum())
        obs[idx : idx + NUM_CARD_VALUES] = unseen / DECK_COUNTS.astype(np.float32)
        idx += NUM_CARD_VALUES
        if unseen_total > 0:
            probs = unseen / unseen_total
            vals = np.arange(NUM_CARD_VALUES, dtype=np.float32)
            e_val = float((probs * vals).sum())
            var_val = float((probs * (vals - e_val) ** 2).sum())
            std_val = float(np.sqrt(max(var_val, 0.0)))
            p_le3 = float(probs[:4].sum())
            p_ge9 = float(probs[9:].sum())
        else:
            e_val, std_val, p_le3, p_ge9 = 6.5, 0.0, 0.0, 0.0
        obs[idx] = e_val / 13.0
        obs[idx + 1] = std_val / 5.0
        obs[idx + 2] = p_le3
        obs[idx + 3] = p_ge9
        idx += 4  # 82

        # 2b. Exact-100 sniping legal features for `player` (4 dims)
        rst_avail_p = not bool(self.reset_used[player])
        p_occ = self.hands[player] >= 0
        p_k = self.known[player, player]
        p_is_k = p_occ & (p_k >= 0)
        p_unk_cnt = int((p_occ & (~p_is_k)).sum())
        p_known_sum = int(np.where(p_is_k, p_k, 0).sum())
        p_est_sum = float(p_known_sum) + float(p_unk_cnt) * e_val
        need_100 = 100.0 - float(self.cum_scores[player])
        if rst_avail_p:
            obs[idx] = float(np.clip(need_100 / 40.0, 0.0, 1.0))
            obs[idx + 1] = float(np.clip((p_est_sum - need_100) / 20.0, -1.0, 1.0))
            obs[idx + 2] = 1.0 if (p_unk_cnt == 0 and int(self.cum_scores[player]) + p_known_sum == 100) else 0.0
            if can_see_drawn and p_unk_cnt == 0:
                can_hit = False
                for s in range(MAX_HAND_SIZE):
                    if p_occ[s] and int(self.cum_scores[player]) + (p_known_sum - int(p_k[s]) + self.drawn_card) == 100:
                        can_hit = True
                        break
                obs[idx + 3] = 1.0 if can_hit else 0.0
        idx += 4  # 86

        # 3. Per-player summary features (5 x 18 = 90 dims)
        est_sums = np.zeros(NUM_PLAYERS, dtype=np.float32)
        known_counts = np.zeros(NUM_PLAYERS, dtype=np.float32)
        known_sums = np.zeros(NUM_PLAYERS, dtype=np.float32)
        hand_sizes = np.zeros(NUM_PLAYERS, dtype=np.float32)
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            occ = self.hands[ap] >= 0
            hs = float(occ.sum())
            k_mask = self.known[player, ap] >= 0
            kc = float(k_mask.sum())
            ks = float(np.where(k_mask, self.known[player, ap], 0).sum())
            hand_sizes[rel] = hs
            known_counts[rel] = kc
            known_sums[rel] = ks
            est_sums[rel] = ks + (hs - kc) * e_val

        my_cum = float(self.cum_scores[player])
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            pub_cnt = float(self.is_public[ap].sum())
            owner_known_cnt = float((self.known[ap, ap] >= 0).sum())
            ap_cum = float(self.cum_scores[ap])
            obs[idx] = hand_sizes[rel] / 6.0
            obs[idx + 1] = known_counts[rel] / 6.0
            obs[idx + 2] = known_sums[rel] / 52.0
            obs[idx + 3] = est_sums[rel] / 52.0
            obs[idx + 4] = known_sums[rel] / 52.0
            obs[idx + 5] = (est_sums[rel] - est_sums[0]) / 26.0
            obs[idx + 6] = pub_cnt / 6.0
            obs[idx + 7] = min(self.discard_draws_count[ap] / 10.0, 1.0)
            obs[idx + 8] = (
                self.last_discard_draw_val[ap] / 13.0
                if self.last_discard_draw_val[ap] >= 0
                else -1.0 / 13.0
            )
            obs[idx + 9] = min(self.peeks_used[ap] / 5.0, 1.0)
            obs[idx + 10] = min(self.spies_used[ap] / 5.0, 1.0)
            obs[idx + 11] = min(self.swaps_used[ap] / 5.0, 1.0)
            obs[idx + 12] = min(self.multi_successes[ap] / 3.0, 1.0)
            obs[idx + 13] = owner_known_cnt / 6.0
            # Match features (4 dims)
            obs[idx + 14] = ap_cum / 100.0
            obs[idx + 15] = (ap_cum - my_cum) / 50.0
            obs[idx + 16] = 0.0 if self.reset_used[ap] else 1.0
            obs[idx + 17] = max(0.0, 100.0 - ap_cum) / 100.0
            # v3: Explicit per-player 100->50 snipe threat & match-ending alerts (4 dims)
            ap_rst = not bool(self.reset_used[ap])
            in_snipe = ap_rst and (60.0 <= ap_cum <= 96.0) and (max_cum >= 72.0)
            ap_need_100 = 100.0 - ap_cum
            obs[idx + 18] = 1.0 if in_snipe else 0.0
            obs[idx + 19] = 1.0 if (in_snipe and self.last_discard_draw_val[ap] >= 5) else 0.0
            obs[idx + 20] = float(np.clip((est_sums[rel] - ap_need_100) / 20.0, -1.0, 1.0)) if ap_rst else 0.0
            obs[idx + 21] = 1.0 if (ap_cum + est_sums[rel] >= 100.0) else 0.0
            # v3: Cross-round in-match opponent modeling (4 dims, 100% legal public history!)
            r_den = float(max(1, self.round_num))
            c_calls = float(self.match_cabo_calls[ap])
            obs[idx + 22] = float(np.clip(c_calls / r_den, 0.0, 1.0))
            obs[idx + 23] = float(self.match_cabo_fails[ap]) / max(1.0, c_calls) if c_calls > 0 else 0.0
            obs[idx + 24] = float(np.clip((float(self.match_score_sum[ap]) / r_den) / 25.0, 0.0, 1.5)) if self.round_num > 0 else 0.0
            obs[idx + 25] = float(np.clip((float(self.match_disc_draws[ap]) / r_den) / 3.0, 0.0, 1.5)) if self.round_num > 0 else 0.0
            idx += PLAYER_SUMMARY_DIM  # 26

        # 4. Per-slot features (30 x 34 = 1020 dims)
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            for s in range(MAX_HAND_SIZE):
                occ = self.hands[ap, s] >= 0
                if occ:
                    obs[idx] = 1.0
                    kv = int(self.known[player, ap, s])
                    if kv >= 0:
                        obs[idx + 1] = 1.0
                        obs[idx + 2 + kv] = 1.0
                        obs[idx + 16] = kv / 13.0
                    else:
                        obs[idx + 16] = e_val / 13.0
                    pub = bool(self.is_public[ap, s])
                    obs[idx + 17] = 1.0 if pub else 0.0
                    obs[idx + 18] = 1.0 if self.known[ap, ap, s] >= 0 else 0.0
                    other_knows = False
                    if not pub:
                        for q in range(NUM_PLAYERS):
                            if q != ap and self.known[q, ap, s] >= 0:
                                other_knows = True
                                break
                    obs[idx + 19] = 1.0 if other_knows else 0.0
                    age = max(0, self.turn_count - int(self.slot_last_changed[ap, s]))
                    obs[idx + 20] = min(age / 30.0, 1.0)
                    obs[idx + 21] = 1.0 if rel == 0 else 0.0
                    # v5 Card Passport (12 dims: 5 public_known_by_rel + 6 card_origin_oh + 1 swap_count)
                    for rel_v in range(NUM_PLAYERS):
                        v_abs = (player + rel_v) % NUM_PLAYERS
                        if self.public_known_by[ap, s, v_abs]:
                            obs[idx + 22 + rel_v] = 1.0
                    orig = int(self.card_origin[ap, s])
                    if 0 <= orig < NUM_CARD_ORIGINS:
                        obs[idx + 27 + orig] = 1.0
                    obs[idx + 33] = min(float(self.card_swap_count[ap, s]) / 3.0, 1.0)
                idx += SLOT_FEAT_DIM  # 34

        # 5. Recent public action history (24 x 17 = 408 dims)
        for h in range(HISTORY_LEN):
            actor, ev, cval, ncards, tgt_p, tgt_s, act_s = self.history[h]
            if ev != EVT_NONE:
                rel_a = (int(actor) - player) % NUM_PLAYERS
                obs[idx + rel_a] = 1.0
                obs[idx + 5 + (int(ev) - 1)] = 1.0
                obs[idx + 12] = float(cval) / 13.0 if cval >= 0 else -1.0 / 13.0
                obs[idx + 13] = float(ncards) / 4.0
                if tgt_p >= 0:
                    obs[idx + 14] = float((int(tgt_p) - player) % NUM_PLAYERS) / 4.0
                else:
                    obs[idx + 14] = -1.0
                obs[idx + 15] = float(tgt_s) / 5.0 if tgt_s >= 0 else -1.0
                obs[idx + 16] = float(act_s) / 5.0 if act_s >= 0 else -1.0
            idx += HIST_FEAT_DIM  # 17

        assert idx == OBS_DIM
        return obs

    def get_oracle(self, player: Optional[int] = None) -> np.ndarray:
        if player is None:
            player = self.current_player
        oracle = np.zeros(ORACLE_DIM, dtype=np.float32)
        idx = 0

        true_sums = np.zeros(NUM_PLAYERS, dtype=np.float32)
        kamikaze_prog = np.zeros(NUM_PLAYERS, dtype=np.float32)
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            s_sum = 0.0
            cnt12, cnt13, hs = 0, 0, 0
            for s in range(MAX_HAND_SIZE):
                v = int(self.hands[ap, s])
                if v >= 0:
                    oracle[idx + v] = 1.0
                    oracle[idx + 14] = v / 13.0
                    s_sum += v
                    hs += 1
                    if v == 12:
                        cnt12 += 1
                    elif v == 13:
                        cnt13 += 1
                idx += 15
            true_sums[rel] = s_sum
            kamikaze_prog[rel] = (
                (min(cnt12, 2) + min(cnt13, 2)) / 4.0 if hs == 4 else 0.0
            )

        min_sum = float(true_sums.min())
        for rel in range(NUM_PLAYERS):
            less = float((true_sums < true_sums[rel]).sum())
            eq = float((true_sums == true_sums[rel]).sum()) - 1.0
            rank = less + 0.5 * eq
            is_low = 1.0 if true_sums[rel] == min_sum else 0.0
            oracle[idx] = true_sums[rel] / 52.0
            oracle[idx + 1] = (true_sums[rel] - true_sums[0]) / 26.0
            oracle[idx + 2] = is_low
            oracle[idx + 3] = rank / 4.0
            oracle[idx + 4] = is_low
            oracle[idx + 5] = kamikaze_prog[rel]
            idx += 6

        rem_counts = np.zeros(NUM_CARD_VALUES, dtype=np.float32)
        if self.deck_ptr < DECK_SIZE:
            vals, c = np.unique(self.deck[self.deck_ptr :], return_counts=True)
            rem_counts[vals] = c
        oracle[idx : idx + NUM_CARD_VALUES] = rem_counts / DECK_COUNTS.astype(np.float32)
        idx += NUM_CARD_VALUES

        assert idx == ORACLE_DIM
        return oracle

    def get_belief_targets(self, player: Optional[int] = None) -> np.ndarray:
        if player is None:
            player = self.current_player
        targets = np.full(NUM_SLOTS_TOTAL, -100, dtype=np.int64)
        for rel in range(NUM_PLAYERS):
            ap = (player + rel) % NUM_PLAYERS
            for s in range(MAX_HAND_SIZE):
                if self.hands[ap, s] >= 0 and self.known[player, ap, s] < 0:
                    targets[rel * MAX_HAND_SIZE + s] = self.hands[ap, s]
        return targets

    def get_state_dict(self) -> dict:
        return {
            "current_player": self.current_player,
            "phase": self.phase,
            "done": self.done,
            "match_done": self.match_done,
            "round_num": self.round_num,
            "cum_scores": self.cum_scores.copy(),
            "reset_used": self.reset_used.copy(),
            "turn_count": self.turn_count,
            "legal_mask": self.legal_action_mask(),
            "obs": self.get_obs(),
            "oracle": self.get_oracle(),
            "belief_targets": self.get_belief_targets(),
            "final_scores": self.final_scores,
            "win_shares": self.win_shares,
            "ranks": self.ranks,
            "match_win_shares": self.match_win_shares,
            "match_ranks": self.match_ranks,
        }
