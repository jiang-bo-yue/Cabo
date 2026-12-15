"""PyTorch GPU-vectorized 5-player 100-Point Multi-Round Cabo (2nd Edition) environment.

Runs thousands of 5-player Cabo matches concurrently on CUDA (or CPU) with
bit-for-bit rule, match-scoring (exact 100 -> 50 once per player), and observation parity
against `cabo/ref_env.py`.
"""

from __future__ import annotations

from typing import Optional

import torch

from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_CABO,
    ACT_DISCARD_OR_SKIP,
    ACT_DRAW_DECK,
    ACT_DRAW_DISCARD,
    ACT_MULTI_MATCH,
    ACT_OPP_SLOT_BASE,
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
    HIST_FEAT_DIM,
    HISTORY_LEN,
    INIT_HAND_SIZE,
    MATCH_RESET_SCORE,
    MATCH_STATE_DIM,
    MATCH_TARGET_SCORE,
    MAX_HAND_SIZE,
    MAX_ROUNDS_PER_MATCH,
    MAX_TURNS,
    NUM_ACTIONS,
    NUM_CARD_ORIGINS,
    NUM_CARD_VALUES,
    NUM_EVENT_TYPES,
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
    PHASE_MULTI_SELECT,
    PHASE_PEEK,
    PHASE_RESOLVE_DRAWN,
    PHASE_SPY,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
    SLOT_FEAT_DIM,
    UNKNOWN_CARD,
)


class CaboVecEnv:
    """Vectorized 5-player 100-point multi-round Cabo environment on PyTorch tensors."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str = "cuda",
        seed: int = 42,
        allow_blind_multi: bool = False,
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.allow_blind_multi = bool(allow_blind_multi)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

        # Static constant tensors
        self.full_deck_t = torch.tensor(FULL_DECK, dtype=torch.long, device=self.device)
        self.deck_counts_t = torch.tensor(DECK_COUNTS, dtype=torch.long, device=self.device)
        self.deck_counts_f = self.deck_counts_t.float()
        self.card_vals_f = torch.arange(NUM_CARD_VALUES, dtype=torch.float32, device=self.device)
        self.arange_B = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.arange_52 = torch.arange(DECK_SIZE, dtype=torch.long, device=self.device)
        self.player_arange = torch.arange(NUM_PLAYERS, dtype=torch.long, device=self.device)
        self.slot_arange = torch.arange(MAX_HAND_SIZE, dtype=torch.long, device=self.device)
        self.slot_rev_weights = torch.arange(MAX_HAND_SIZE, 0, -1, dtype=torch.long, device=self.device)
        self.opp_rel_offsets = torch.arange(1, NUM_PLAYERS, dtype=torch.long, device=self.device)
        self.non_diag_mask = (
            self.player_arange.view(1, NUM_PLAYERS, 1, 1)
            != self.player_arange.view(1, 1, NUM_PLAYERS, 1)
        )
        self.slot_strict_lower = torch.tril(
            torch.ones((MAX_HAND_SIZE, MAX_HAND_SIZE), dtype=torch.bool, device=self.device),
            diagonal=-1,
        ).unsqueeze(0)  # [1, 6, 6]

        B = self.num_envs
        # Match-level persistent state
        self.cum_scores = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.reset_used = torch.zeros((B, NUM_PLAYERS), dtype=torch.bool, device=self.device)
        self.round_num = torch.zeros(B, dtype=torch.long, device=self.device)
        self.round_starter = torch.zeros(B, dtype=torch.long, device=self.device)
        self.next_round_starter = torch.zeros(B, dtype=torch.long, device=self.device)
        self.match_done = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.match_win_shares = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=self.device)
        self.match_ranks = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=self.device)
        self.last_hit_100 = torch.zeros((B, NUM_PLAYERS), dtype=torch.bool, device=self.device)
        self.last_effective_deltas = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        # v3: Cross-round legal public opponent-modeling accumulators (reset each 100-pt match)
        self.match_cabo_calls = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.match_cabo_fails = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.match_score_sum = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.match_disc_draws = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)

        # Round-level state buffers
        self.decks = torch.zeros((B, DECK_SIZE), dtype=torch.long, device=self.device)
        self.deck_ptr = torch.zeros(B, dtype=torch.long, device=self.device)
        self.hands = torch.full((B, NUM_PLAYERS, MAX_HAND_SIZE), EMPTY_SLOT, dtype=torch.long, device=self.device)
        self.discard_stack = torch.full((B, DECK_SIZE), EMPTY_SLOT, dtype=torch.long, device=self.device)
        self.discard_len = torch.zeros(B, dtype=torch.long, device=self.device)

        self.known = torch.full(
            (B, NUM_PLAYERS, NUM_PLAYERS, MAX_HAND_SIZE),
            UNKNOWN_CARD,
            dtype=torch.long,
            device=self.device,
        )
        self.is_public = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE), dtype=torch.bool, device=self.device)
        self.slot_last_changed = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE), dtype=torch.long, device=self.device)

        # v5: 100% legal public Card Passport (moves with physical cards on Swap!)
        self.public_known_by = torch.zeros(
            (B, NUM_PLAYERS, MAX_HAND_SIZE, NUM_PLAYERS), dtype=torch.bool, device=self.device
        )
        self.card_origin = torch.full((B, NUM_PLAYERS, MAX_HAND_SIZE), -1, dtype=torch.long, device=self.device)
        self.card_swap_count = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE), dtype=torch.long, device=self.device)

        self.discard_draws_count = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.last_discard_draw_val = torch.full((B, NUM_PLAYERS), -1, dtype=torch.long, device=self.device)
        self.peeks_used = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.spies_used = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.swaps_used = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.multi_successes = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)

        self.history = torch.zeros((B, HISTORY_LEN, 7), dtype=torch.long, device=self.device)

        self.current_player = torch.zeros(B, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(B, dtype=torch.long, device=self.device)
        self.turn_count = torch.zeros(B, dtype=torch.long, device=self.device)
        self.cabo_caller = torch.full((B,), -1, dtype=torch.long, device=self.device)
        self.cabo_turns_left = torch.zeros(B, dtype=torch.long, device=self.device)

        self.has_drawn = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.drawn_card = torch.full((B,), -1, dtype=torch.long, device=self.device)
        self.drawn_from_discard = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.multi_selected = torch.zeros((B, MAX_HAND_SIZE), dtype=torch.bool, device=self.device)
        self.swap_own_slot = torch.full((B,), -1, dtype=torch.long, device=self.device)

        self.done = torch.zeros(B, dtype=torch.bool, device=self.device)  # round_done
        self.final_scores = torch.zeros((B, NUM_PLAYERS), dtype=torch.long, device=self.device)
        self.win_shares = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=self.device)
        self.ranks = torch.zeros((B, NUM_PLAYERS), dtype=torch.float32, device=self.device)

        self.reset_match()

    def reset_match(
        self,
        env_mask: Optional[torch.Tensor] = None,
        decks: Optional[torch.Tensor] = None,
        start_players: Optional[torch.Tensor] = None,
        random_start_player: bool = False,
        cum_scores: Optional[torch.Tensor] = None,
        reset_used: Optional[torch.Tensor] = None,
        round_num: Optional[torch.Tensor] = None,
        late_game_prob: float = 0.0,
        desperate_snipe_prob: float = 0.0,
    ) -> None:
        """Reset full 100-point matches for selected envs (optionally sampling late-game / desperate 100->50 states)."""
        if env_mask is None:
            idx = self.arange_B
        else:
            idx = torch.nonzero(env_mask, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                return
        n = idx.numel()

        used_late = False
        used_desp = False
        l_idx = None
        d_idx = None
        if cum_scores is not None:
            self.cum_scores[idx] = cum_scores.to(device=self.device, dtype=torch.long)
            self.reset_used[idx] = (
                reset_used.to(device=self.device, dtype=torch.bool)
                if reset_used is not None
                else False
            )
            self.round_num[idx] = (
                round_num.to(device=self.device, dtype=torch.long)
                if round_num is not None
                else 0
            )
        else:
            self.cum_scores[idx] = 0
            self.reset_used[idx] = False
            self.round_num[idx] = 0

            # Training curriculum:
            # (a) desperate_snipe_prob: wide-spread 100->50 endgames (e.g. me=50..78, leader=32..54, danger=90..99!)
            # (b) late_game_prob: balanced close late-game matches (50..99 pts)
            u_cur = torch.rand((n,), generator=self.gen, device=self.device)
            use_desp = u_cur < desperate_snipe_prob
            use_late = (u_cur >= desperate_snipe_prob) & (u_cur < desperate_snipe_prob + late_game_prob)

            if use_desp.any():
                d_idx = idx[use_desp]
                nd = d_idx.numel()
                sim_cum = torch.randint(50, 80, (nd, NUM_PLAYERS), generator=self.gen, device=self.device)
                perm = torch.argsort(torch.rand((nd, NUM_PLAYERS), generator=self.gen, device=self.device), dim=-1)
                danger_p = perm[:, 0]
                leader_p = perm[:, 1]
                ar_d = torch.arange(nd, device=self.device)
                sim_cum[ar_d, danger_p] = torch.randint(90, 100, (nd,), generator=self.gen, device=self.device)
                sim_cum[ar_d, leader_p] = torch.randint(32, 55, (nd,), generator=self.gen, device=self.device)
                force_s0 = torch.rand((nd,), generator=self.gen, device=self.device) < 0.65
                if force_s0.any():
                    fd = torch.nonzero(force_s0, as_tuple=False).squeeze(-1)
                    swap_s = perm[fd, 2]
                    c0 = sim_cum[fd, 0].clone()
                    sim_cum[fd, 0] = sim_cum[fd, swap_s]
                    sim_cum[fd, swap_s] = c0
                self.cum_scores[d_idx] = sim_cum
                self.reset_used[d_idx] = torch.rand((nd, NUM_PLAYERS), generator=self.gen, device=self.device) < 0.10
                self.reset_used[d_idx, 0] = False
                self.round_num[d_idx] = torch.randint(5, 10, (nd,), generator=self.gen, device=self.device)
                used_desp = True

            if use_late.any():
                l_idx = idx[use_late]
                nl = l_idx.numel()
                base = torch.randint(50, 82, (nl, 1), generator=self.gen, device=self.device)
                spread = torch.randint(-12, 18, (nl, NUM_PLAYERS), generator=self.gen, device=self.device)
                sim_cum = (base + spread).clamp(min=20, max=99)
                self.cum_scores[l_idx] = sim_cum
                self.reset_used[l_idx] = torch.rand((nl, NUM_PLAYERS), generator=self.gen, device=self.device) < 0.15
                self.round_num[l_idx] = torch.randint(4, 9, (nl,), generator=self.gen, device=self.device)
                used_late = True

        self.match_done[idx] = False
        self.match_win_shares[idx] = 0.0
        self.match_ranks[idx] = 0.0
        self.last_hit_100[idx] = False
        self.last_effective_deltas[idx] = 0
        self.match_cabo_calls[idx] = 0
        self.match_cabo_fails[idx] = 0
        self.match_score_sum[idx] = 0
        self.match_disc_draws[idx] = 0
        if cum_scores is None:
            if used_desp and d_idx is not None:
                self.match_score_sum[d_idx] = self.cum_scores[d_idx]
            if used_late and l_idx is not None:
                self.match_score_sum[l_idx] = self.cum_scores[l_idx]

        if start_players is not None:
            sp = start_players.to(device=self.device, dtype=torch.long)
        elif random_start_player:
            sp = torch.randint(0, NUM_PLAYERS, (n,), generator=self.gen, device=self.device)
        else:
            sp = torch.zeros(n, dtype=torch.long, device=self.device)
        self.next_round_starter[idx] = sp

        self.start_round(env_mask=env_mask, decks=decks, start_players=sp)

    def reset(
        self,
        env_mask: Optional[torch.Tensor] = None,
        decks: Optional[torch.Tensor] = None,
        start_players: Optional[torch.Tensor] = None,
        random_start_player: bool = False,
    ) -> None:
        """Backward-compatible alias for reset_match."""
        self.reset_match(
            env_mask=env_mask,
            decks=decks,
            start_players=start_players,
            random_start_player=random_start_player,
        )

    def start_round(
        self,
        env_mask: Optional[torch.Tensor] = None,
        decks: Optional[torch.Tensor] = None,
        start_players: Optional[torch.Tensor] = None,
    ) -> None:
        """Deal a fresh round for selected envs while preserving cumulative match scores."""
        if env_mask is None:
            idx = self.arange_B
        else:
            idx = torch.nonzero(env_mask, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                return

        n = idx.numel()
        if decks is None:
            rand = torch.rand((n, DECK_SIZE), generator=self.gen, device=self.device)
            perm = rand.argsort(dim=-1)
            new_decks = self.full_deck_t[perm]
        else:
            new_decks = decks.to(device=self.device, dtype=torch.long)
            assert new_decks.shape == (n, DECK_SIZE)

        self.decks[idx] = new_decks
        self.deck_ptr[idx] = NUM_PLAYERS * INIT_HAND_SIZE + 1  # 21

        self.hands[idx] = EMPTY_SLOT
        dealt = new_decks[:, : NUM_PLAYERS * INIT_HAND_SIZE].view(n, NUM_PLAYERS, INIT_HAND_SIZE)
        self.hands[idx, :, :INIT_HAND_SIZE] = dealt

        self.discard_stack[idx] = EMPTY_SLOT
        self.discard_stack[idx, 0] = new_decks[:, NUM_PLAYERS * INIT_HAND_SIZE]
        self.discard_len[idx] = 1

        self.known[idx] = UNKNOWN_CARD
        for p in range(NUM_PLAYERS):
            self.known[idx, p, p, 0] = dealt[:, p, 0]
            self.known[idx, p, p, 1] = dealt[:, p, 1]

        self.is_public[idx] = False
        self.slot_last_changed[idx] = 0

        self.public_known_by[idx] = False
        self.card_origin[idx] = -1
        self.card_swap_count[idx] = 0
        for p in range(NUM_PLAYERS):
            self.public_known_by[idx, p, 0, p] = True
            self.public_known_by[idx, p, 1, p] = True
        self.card_origin[idx, :, 0] = ORIGIN_INIT_PEEKED
        self.card_origin[idx, :, 1] = ORIGIN_INIT_PEEKED
        self.card_origin[idx, :, 2] = ORIGIN_INIT_BLIND
        self.card_origin[idx, :, 3] = ORIGIN_INIT_BLIND

        self.discard_draws_count[idx] = 0
        self.last_discard_draw_val[idx] = -1
        self.peeks_used[idx] = 0
        self.spies_used[idx] = 0
        self.swaps_used[idx] = 0
        self.multi_successes[idx] = 0

        self.history[idx] = 0
        self.history[idx, :, 0] = -1
        self.history[idx, :, 2] = -1
        self.history[idx, :, 4] = -1
        self.history[idx, :, 5] = -1
        self.history[idx, :, 6] = -1

        if start_players is not None:
            sp = start_players.to(device=self.device, dtype=torch.long)
        else:
            sp = self.next_round_starter[idx]
        self.round_starter[idx] = sp
        self.current_player[idx] = sp

        self.phase[idx] = PHASE_TURN_START
        self.turn_count[idx] = 0
        self.cabo_caller[idx] = -1
        self.cabo_turns_left[idx] = 0

        self.has_drawn[idx] = False
        self.drawn_card[idx] = -1
        self.drawn_from_discard[idx] = False
        self.multi_selected[idx] = False
        self.swap_own_slot[idx] = -1

        self.done[idx] = False
        self.final_scores[idx] = 0
        self.win_shares[idx] = 0.0
        self.ranks[idx] = 0.0

    def _push_history(
        self,
        idx: torch.Tensor,
        actor: torch.Tensor,
        event_type: int,
        card_val: torch.Tensor | int = -1,
        num_cards: torch.Tensor | int = 0,
        target_player: torch.Tensor | int = -1,
        target_slot: torch.Tensor | int = -1,
        actor_slot: torch.Tensor | int = -1,
    ) -> None:
        if idx.numel() == 0:
            return
        self.history[idx, :-1, :] = self.history[idx, 1:, :]
        self.history[idx, -1, 0] = actor
        self.history[idx, -1, 1] = event_type
        self.history[idx, -1, 2] = card_val
        self.history[idx, -1, 3] = num_cards
        self.history[idx, -1, 4] = target_player
        self.history[idx, -1, 5] = target_slot
        self.history[idx, -1, 6] = actor_slot

    def legal_action_mask(self) -> torch.Tensor:
        B = self.num_envs
        mask = torch.zeros((B, NUM_ACTIONS), dtype=torch.bool, device=self.device)
        active = ~self.done
        if not active.any():
            return mask

        p = self.current_player
        own_hands = self.hands[self.arange_B, p]
        own_occ = own_hands >= 0
        hand_size = own_occ.sum(dim=-1)

        opp_players = (p.unsqueeze(1) + self.opp_rel_offsets.unsqueeze(0)) % NUM_PLAYERS
        opp_occ = (self.hands[self.arange_B.unsqueeze(1), opp_players] >= 0).reshape(B, -1)

        ph = self.phase

        m0 = active & (ph == PHASE_TURN_START)
        mask[:, ACT_CABO] = m0 & (self.cabo_caller == -1)
        mask[:, ACT_DRAW_DECK] = m0 & (self.deck_ptr < DECK_SIZE)
        mask[:, ACT_DRAW_DISCARD] = m0 & (self.discard_len > 0)

        m1 = active & (ph == PHASE_RESOLVE_DRAWN)
        mask[:, ACT_DISCARD_OR_SKIP] |= m1 & (~self.drawn_from_discard)
        mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE] |= m1.unsqueeze(1) & own_occ
        if self.allow_blind_multi:
            mask[:, ACT_MULTI_MATCH] |= m1 & (hand_size >= 2) & (hand_size < MAX_HAND_SIZE)

        # Atomic 1-step stacking of legally known matching slots (deduplicated to lowest slot per value)
        own_k = self.known[self.arange_B, p, p]  # [B, 6]
        own_is_k = own_occ & (own_k >= 0)
        eq_mat = (own_k.unsqueeze(2) == own_k.unsqueeze(1)) & own_is_k.unsqueeze(2) & own_is_k.unsqueeze(1)
        match_cnt = eq_mat.sum(dim=-1)  # [B, 6]
        has_earlier_same = (eq_mat & self.slot_strict_lower).any(dim=-1)
        can_stack = m1.unsqueeze(1) & (match_cnt >= 2) & (~has_earlier_same)
        mask[:, ACT_STACK_SLOT_BASE:ACT_STACK_SLOT_END] |= can_stack

        # Atomic intentional mismatch bloat actions (+1 card via 2-card fail, +2 cards via 3-card fail)
        has_unk = (own_occ & (own_k < 0)).any(dim=-1)
        diff_known = ((own_k.unsqueeze(2) != own_k.unsqueeze(1)) & own_is_k.unsqueeze(2) & own_is_k.unsqueeze(1)).any(
            dim=(-1, -2)
        )
        can_bloat_mismatch = has_unk | diff_known
        mask[:, ACT_BLOAT_2] |= m1 & can_bloat_mismatch & (hand_size >= 2) & (hand_size < MAX_HAND_SIZE)
        mask[:, ACT_BLOAT_3] |= (
            m1 & can_bloat_mismatch & (hand_size >= 3) & (hand_size <= MAX_HAND_SIZE - 2) & (self.deck_ptr < DECK_SIZE)
        )

        m2 = active & (ph == PHASE_MULTI_SELECT)
        sel_count = self.multi_selected.sum(dim=-1)
        can_add_slot = m2 & (sel_count < 4)
        mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE] |= (
            can_add_slot.unsqueeze(1) & own_occ & (~self.multi_selected)
        )
        mask[:, ACT_MULTI_MATCH] |= m2 & (sel_count >= 2)

        m3 = active & (ph == PHASE_PEEK)
        mask[:, ACT_DISCARD_OR_SKIP] |= m3
        mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE] |= m3.unsqueeze(1) & own_occ

        m4 = active & (ph == PHASE_SPY)
        mask[:, ACT_DISCARD_OR_SKIP] |= m4
        mask[:, ACT_OPP_SLOT_BASE:ACT_STACK_SLOT_BASE] |= m4.unsqueeze(1) & opp_occ

        m5 = active & (ph == PHASE_SWAP_OWN)
        mask[:, ACT_DISCARD_OR_SKIP] |= m5
        mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE] |= m5.unsqueeze(1) & own_occ

        m6 = active & (ph == PHASE_SWAP_OPP)
        mask[:, ACT_OPP_SLOT_BASE:ACT_STACK_SLOT_BASE] |= m6.unsqueeze(1) & opp_occ

        return mask

    def _select_bloat_slots_batch(self, idx: torch.Tensor, ep: torch.Tensor, target_k: int) -> torch.Tensor:
        """Deterministically pick 2 or 3 occupied slots using ONLY player ep's legal knowledge (parity with CaboRefEnv)."""
        m = idx.numel()
        ar_m = torch.arange(m, device=self.device)
        own_occ = self.hands[idx, ep] >= 0  # [m, 6]
        own_k = self.known[idx, ep, ep]  # [m, 6]
        own_pub = self.is_public[idx, ep]  # [m, 6]
        tie = (MAX_HAND_SIZE - 1 - self.slot_arange).unsqueeze(0)  # [1, 6]

        sc1 = torch.where(
            own_occ,
            torch.where(own_k >= 0, torch.where(own_pub, 300, 200), 100) + tie,
            torch.full_like(own_k, -1000),
        )
        s1 = sc1.argmax(dim=-1)
        k1 = own_k[ar_m, s1].unsqueeze(1)
        is_s1 = self.slot_arange.unsqueeze(0) == s1.unsqueeze(1)
        avail2 = own_occ & (~is_s1)

        pub_bon = torch.where(own_pub, 20, 0)
        sc2_val = torch.where(
            (k1 >= 0) & (own_k >= 0) & (own_k != k1),
            300 + pub_bon + tie,
            torch.where(
                own_k < 0,
                200 + tie,
                torch.where((k1 < 0) & (own_k >= 0), 200 + pub_bon + tie, 50 + tie),
            ),
        )
        sc2 = torch.where(avail2, sc2_val, torch.full_like(own_k, -1000))
        s2 = sc2.argmax(dim=-1)

        sel = torch.zeros((m, MAX_HAND_SIZE), dtype=torch.bool, device=self.device)
        sel[ar_m, s1] = True
        sel[ar_m, s2] = True
        if target_k == 3:
            avail3 = avail2 & (self.slot_arange.unsqueeze(0) != s2.unsqueeze(1))
            sc3_val = torch.where(own_k < 0, 300 + tie, torch.where(own_pub, 200 + tie, 100 + tie))
            sc3 = torch.where(avail3, sc3_val, torch.full_like(own_k, -1000))
            s3 = sc3.argmax(dim=-1)
            sel[ar_m, s3] = True
        return sel

    def _resolve_multi_batch(self, idx: torch.Tensor, ep: torch.Tensor, sel: torch.Tensor) -> None:
        """Resolve official Cabo 2nd-Edition multi-card match (success stack, or fail +1 / 3+ fail +2)."""
        h = self.hands[idx, ep]
        k = sel.sum(dim=-1)
        first_s = (sel.long() * self.slot_rev_weights.unsqueeze(0)).argmax(dim=-1)
        first_val = h[torch.arange(idx.numel(), device=self.device), first_s]
        matched = ((~sel) | (h == first_val.unsqueeze(-1))).all(dim=-1)

        if matched.any():
            i_ok = idx[matched]
            p_ok = ep[matched]
            sel_ok = sel[matched]
            k_ok = k[matched]
            fs_ok = first_s[matched]
            fv_ok = first_val[matched]
            dc_ok = self.drawn_card[i_ok]
            fd_ok = self.drawn_from_discard[i_ok]

            for offset in range(4):
                push_m = offset < k_ok
                if push_m.any():
                    e_m = i_ok[push_m]
                    self.discard_stack[e_m, self.discard_len[e_m]] = fv_ok[push_m]
                    self.discard_len[e_m] += 1

            self.hands[i_ok, p_ok, fs_ok] = dc_ok
            self.slot_last_changed[i_ok, p_ok, fs_ok] = self.turn_count[i_ok] + 1
            self.card_swap_count[i_ok, p_ok, fs_ok] = 0
            if fd_ok.any():
                self.known[i_ok[fd_ok], :, p_ok[fd_ok], fs_ok[fd_ok]] = dc_ok[fd_ok].unsqueeze(-1)
                self.is_public[i_ok[fd_ok], p_ok[fd_ok], fs_ok[fd_ok]] = True
                self.public_known_by[i_ok[fd_ok], p_ok[fd_ok], fs_ok[fd_ok], :] = True
                self.card_origin[i_ok[fd_ok], p_ok[fd_ok], fs_ok[fd_ok]] = ORIGIN_DISCARD_PICK
            fdk = ~fd_ok
            if fdk.any():
                self.known[i_ok[fdk], :, p_ok[fdk], fs_ok[fdk]] = UNKNOWN_CARD
                self.known[i_ok[fdk], p_ok[fdk], p_ok[fdk], fs_ok[fdk]] = dc_ok[fdk]
                self.is_public[i_ok[fdk], p_ok[fdk], fs_ok[fdk]] = False
                self.public_known_by[i_ok[fdk], p_ok[fdk], fs_ok[fdk], :] = False
                self.public_known_by[i_ok[fdk], p_ok[fdk], fs_ok[fdk], p_ok[fdk]] = True
                self.card_origin[i_ok[fdk], p_ok[fdk], fs_ok[fdk]] = ORIGIN_DECK_REPLACE

            other_sel = sel_ok & (self.slot_arange.unsqueeze(0) != fs_ok.unsqueeze(1))
            r_idx, s_idx = torch.nonzero(other_sel, as_tuple=True)
            if r_idx.numel() > 0:
                e_clr = i_ok[r_idx]
                p_clr = p_ok[r_idx]
                self.hands[e_clr, p_clr, s_idx] = EMPTY_SLOT
                self.known[e_clr, :, p_clr, s_idx] = UNKNOWN_CARD
                self.is_public[e_clr, p_clr, s_idx] = False
                self.public_known_by[e_clr, p_clr, s_idx, :] = False
                self.card_origin[e_clr, p_clr, s_idx] = -1
                self.card_swap_count[e_clr, p_clr, s_idx] = 0
                self.slot_last_changed[e_clr, p_clr, s_idx] = self.turn_count[e_clr] + 1

            self.multi_successes[i_ok, p_ok] += 1
            self._push_history(
                i_ok, p_ok, EVT_MULTI_OK, card_val=fv_ok, num_cards=k_ok, target_slot=fs_ok, actor_slot=fs_ok
            )

        failed = ~matched
        if failed.any():
            i_fl = idx[failed]
            p_fl = ep[failed]
            sel_fl = sel[failed]
            k_fl = k[failed]
            h_fl = h[failed]
            dc_fl = self.drawn_card[i_fl]
            fd_fl = self.drawn_from_discard[i_fl]

            r_idx, s_idx = torch.nonzero(sel_fl, as_tuple=True)
            if r_idx.numel() > 0:
                e_rev = i_fl[r_idx]
                p_rev = p_fl[r_idx]
                self.known[e_rev, :, p_rev, s_idx] = self.hands[e_rev, p_rev, s_idx].unsqueeze(-1)
                self.is_public[e_rev, p_rev, s_idx] = True
                self.public_known_by[e_rev, p_rev, s_idx, :] = True

            empty = h_fl == EMPTY_SLOT
            new_s = (empty.long() * self.slot_rev_weights.unsqueeze(0)).argmax(dim=-1)
            self.hands[i_fl, p_fl, new_s] = dc_fl
            self.slot_last_changed[i_fl, p_fl, new_s] = self.turn_count[i_fl] + 1
            self.card_swap_count[i_fl, p_fl, new_s] = 0
            if fd_fl.any():
                self.known[i_fl[fd_fl], :, p_fl[fd_fl], new_s[fd_fl]] = dc_fl[fd_fl].unsqueeze(-1)
                self.is_public[i_fl[fd_fl], p_fl[fd_fl], new_s[fd_fl]] = True
                self.public_known_by[i_fl[fd_fl], p_fl[fd_fl], new_s[fd_fl], :] = True
                self.card_origin[i_fl[fd_fl], p_fl[fd_fl], new_s[fd_fl]] = ORIGIN_DISCARD_PICK
            fdk = ~fd_fl
            if fdk.any():
                self.known[i_fl[fdk], :, p_fl[fdk], new_s[fdk]] = UNKNOWN_CARD
                self.known[i_fl[fdk], p_fl[fdk], p_fl[fdk], new_s[fdk]] = dc_fl[fdk]
                self.is_public[i_fl[fdk], p_fl[fdk], new_s[fdk]] = False
                self.public_known_by[i_fl[fdk], p_fl[fdk], new_s[fdk], :] = False
                self.public_known_by[i_fl[fdk], p_fl[fdk], new_s[fdk], p_fl[fdk]] = True
                self.card_origin[i_fl[fdk], p_fl[fdk], new_s[fdk]] = ORIGIN_DECK_REPLACE

            # Official Cabo 2nd Edition: failed 3+ card match draws 1 EXTRA blind penalty card from deck!
            has_empty2 = (self.hands[i_fl, p_fl] == EMPTY_SLOT).any(dim=-1)
            extra_pen = (k_fl >= 3) & (self.deck_ptr[i_fl] < DECK_SIZE) & has_empty2
            if extra_pen.any():
                i_pen = i_fl[extra_pen]
                p_pen = p_fl[extra_pen]
                empty2 = self.hands[i_pen, p_pen] == EMPTY_SLOT
                pen_s = (empty2.long() * self.slot_rev_weights.unsqueeze(0)).argmax(dim=-1)
                pen_card = self.decks[i_pen, self.deck_ptr[i_pen]]
                self.deck_ptr[i_pen] += 1
                self.hands[i_pen, p_pen, pen_s] = pen_card
                self.known[i_pen, :, p_pen, pen_s] = UNKNOWN_CARD
                self.is_public[i_pen, p_pen, pen_s] = False
                self.public_known_by[i_pen, p_pen, pen_s, :] = False
                self.card_origin[i_pen, p_pen, pen_s] = ORIGIN_INIT_BLIND
                self.card_swap_count[i_pen, p_pen, pen_s] = 0
                self.slot_last_changed[i_pen, p_pen, pen_s] = self.turn_count[i_pen] + 1

            self._push_history(
                i_fl, p_fl, EVT_MULTI_FAIL, card_val=-1, num_cards=k_fl, target_slot=new_s, actor_slot=new_s
            )

    def _compute_scores_and_match_batch(self, idx: torch.Tensor) -> None:
        """Compute round scores, apply exact 100 -> 50 reset, and check 100-pt match end."""
        h = self.hands[idx]  # [M, 5, 6]
        occ = h >= 0
        hand_sizes = occ.sum(dim=-1)
        raw_sums = torch.where(occ, h, torch.zeros_like(h)).sum(dim=-1)

        cnt12 = (h == 12).sum(dim=-1)
        cnt13 = (h == 13).sum(dim=-1)
        is_kamikaze = (hand_sizes == 4) & (cnt12 == 2) & (cnt13 == 2)
        any_kamikaze = is_kamikaze.any(dim=-1, keepdim=True)

        kamikaze_scores = torch.where(
            is_kamikaze,
            torch.zeros_like(raw_sums),
            torch.full_like(raw_sums, 50),
        )

        std_scores = raw_sums.clone()
        caller = self.cabo_caller[idx]
        has_caller = caller >= 0
        if has_caller.any():
            m_idx = torch.nonzero(has_caller, as_tuple=False).squeeze(-1)
            c_p = caller[m_idx]
            min_raw = raw_sums[m_idx].min(dim=-1).values
            caller_raw = raw_sums[m_idx, c_p]
            caller_final = torch.where(
                caller_raw == min_raw,
                torch.zeros_like(caller_raw),
                caller_raw + 10,
            )
            std_scores[m_idx, c_p] = caller_final

        scores = torch.where(any_kamikaze, kamikaze_scores, std_scores)
        min_score = scores.min(dim=-1, keepdim=True).values
        winners = scores == min_score
        win_shares = winners.float() / winners.float().sum(dim=-1, keepdim=True)

        less = (scores.unsqueeze(1) < scores.unsqueeze(2)).sum(dim=-1).float()
        equal = (scores.unsqueeze(1) == scores.unsqueeze(2)).sum(dim=-1).float() - 1.0
        ranks = less + 0.5 * equal

        self.final_scores[idx] = scores
        self.win_shares[idx] = win_shares
        self.ranks[idx] = ranks

        # --- Apply round scores to cumulative 100-pt match scores ---
        old_cum = self.cum_scores[idx]
        old_reset = self.reset_used[idx]
        added = old_cum + scores
        hit_100 = (added == MATCH_TARGET_SCORE) & (~old_reset)
        new_cum = torch.where(hit_100, torch.full_like(added, MATCH_RESET_SCORE), added)
        new_reset = old_reset | hit_100
        eff_deltas = new_cum - old_cum

        self.cum_scores[idx] = new_cum
        self.reset_used[idx] = new_reset
        self.last_hit_100[idx] = hit_100
        self.last_effective_deltas[idx] = eff_deltas
        # v3: Update cross-round public opponent-modeling accumulators
        caller_i = self.cabo_caller[idx]
        has_c = caller_i >= 0
        if has_c.any():
            hc_idx = idx[has_c]
            hc_p = caller_i[has_c]
            self.match_cabo_calls[hc_idx, hc_p] += 1
            hc_failed = scores[has_c, hc_p] > 0
            if hc_failed.any():
                self.match_cabo_fails[hc_idx[hc_failed], hc_p[hc_failed]] += 1
        self.match_score_sum[idx] += scores
        self.match_disc_draws[idx] += self.discard_draws_count[idx]
        self.round_num[idx] += 1

        # Next round starter: lowest round score, tie-broken clockwise from round_starter
        prev_st = self.round_starter[idx]  # [M]
        cw_order = (prev_st.unsqueeze(1) + self.player_arange.unsqueeze(0)) % NUM_PLAYERS  # [M, 5]
        m_ar = torch.arange(idx.numel(), device=self.device).unsqueeze(1)
        cw_scores = scores[m_ar, cw_order]  # [M, 5]
        cw_is_min = cw_scores == min_score
        cw_weights = torch.arange(NUM_PLAYERS, 0, -1, dtype=torch.long, device=self.device).unsqueeze(0)
        best_cw_offset = (cw_is_min.long() * cw_weights).argmax(dim=-1)
        self.next_round_starter[idx] = (prev_st + best_cw_offset) % NUM_PLAYERS

        # Match termination: ANY player >= 100 after 100->50 reset, or max rounds reached
        m_done = (new_cum >= MATCH_TARGET_SCORE).any(dim=-1) | (self.round_num[idx] >= MAX_ROUNDS_PER_MATCH)
        self.match_done[idx] = m_done
        if m_done.any():
            md_local = torch.nonzero(m_done, as_tuple=False).squeeze(-1)
            md_idx = idx[md_local]
            mc = new_cum[md_local]  # [K, 5]
            mrs = scores[md_local]  # [K, 5]
            # Official Cabo 2nd Ed tie-breaker: lowest cumulative score wins; ties broken by lowest final-round score!
            tie_key = mc * 1000 + mrs
            min_key = tie_key.min(dim=-1, keepdim=True).values
            m_win = tie_key == min_key
            m_ws = m_win.float() / m_win.float().sum(dim=-1, keepdim=True)
            m_less = (tie_key.unsqueeze(1) < tie_key.unsqueeze(2)).sum(dim=-1).float()
            m_eq = (tie_key.unsqueeze(1) == tie_key.unsqueeze(2)).sum(dim=-1).float() - 1.0
            self.match_win_shares[md_idx] = m_ws
            self.match_ranks[md_idx] = m_less + 0.5 * m_eq

    def _finish_turn(self, idx: torch.Tensor, called_cabo: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        self.has_drawn[idx] = False
        self.drawn_card[idx] = -1
        self.drawn_from_discard[idx] = False
        self.multi_selected[idx] = False
        self.swap_own_slot[idx] = -1
        self.phase[idx] = PHASE_TURN_START

        self.turn_count[idx] += 1
        dec_mask = (~called_cabo) & (self.cabo_caller[idx] != -1)
        if dec_mask.any():
            self.cabo_turns_left[idx[dec_mask]] -= 1

        round_over = (
            ((self.cabo_caller[idx] != -1) & (self.cabo_turns_left[idx] <= 0))
            | (self.deck_ptr[idx] >= DECK_SIZE)
            | (self.turn_count[idx] >= MAX_TURNS)
        )
        if round_over.any():
            done_idx = idx[round_over]
            self.done[done_idx] = True
            self._compute_scores_and_match_batch(done_idx)
        cont = ~round_over
        if cont.any():
            cont_idx = idx[cont]
            self.current_player[cont_idx] = (self.current_player[cont_idx] + 1) % NUM_PLAYERS

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        """Advance all non-done environments by one legal action.

        Returns:
            newly_round_done: [B] bool tensor of envs whose current round finished on this step.
            (Check `self.match_done & newly_round_done` for envs whose 100-pt match finished!)
        """
        actions = actions.to(device=self.device, dtype=torch.long)
        was_done = self.done.clone()
        active = ~was_done
        if not active.any():
            return torch.zeros_like(was_done)

        ph = self.phase.clone()
        p = self.current_player.clone()

        finish_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        called_cabo_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # --- PHASE_TURN_START ---
        m0 = active & (ph == PHASE_TURN_START)
        if m0.any():
            cabo_m = m0 & (actions == ACT_CABO)
            if cabo_m.any():
                idx = torch.nonzero(cabo_m, as_tuple=False).squeeze(-1)
                self.cabo_caller[idx] = p[idx]
                self.cabo_turns_left[idx] = NUM_PLAYERS - 1
                finish_mask[idx] = True
                called_cabo_mask[idx] = True

            deck_m = m0 & (actions == ACT_DRAW_DECK)
            if deck_m.any():
                idx = torch.nonzero(deck_m, as_tuple=False).squeeze(-1)
                self.drawn_card[idx] = self.decks[idx, self.deck_ptr[idx]]
                self.deck_ptr[idx] += 1
                self.has_drawn[idx] = True
                self.drawn_from_discard[idx] = False
                self.phase[idx] = PHASE_RESOLVE_DRAWN

            disc_m = m0 & (actions == ACT_DRAW_DISCARD)
            if disc_m.any():
                idx = torch.nonzero(disc_m, as_tuple=False).squeeze(-1)
                self.discard_len[idx] -= 1
                card = self.discard_stack[idx, self.discard_len[idx]]
                self.discard_stack[idx, self.discard_len[idx]] = EMPTY_SLOT
                self.drawn_card[idx] = card
                self.has_drawn[idx] = True
                self.drawn_from_discard[idx] = True
                self.discard_draws_count[idx, p[idx]] += 1
                self.last_discard_draw_val[idx, p[idx]] = card
                self.phase[idx] = PHASE_RESOLVE_DRAWN

        # --- PHASE_RESOLVE_DRAWN ---
        m1 = active & (ph == PHASE_RESOLVE_DRAWN)
        if m1.any():
            disc_drawn_m = m1 & (actions == ACT_DISCARD_OR_SKIP)
            if disc_drawn_m.any():
                idx = torch.nonzero(disc_drawn_m, as_tuple=False).squeeze(-1)
                card = self.drawn_card[idx]
                self.discard_stack[idx, self.discard_len[idx]] = card
                self.discard_len[idx] += 1
                self._push_history(idx, p[idx], EVT_DRAW_DECK_DISCARD, card_val=card, num_cards=1)
                self.has_drawn[idx] = False
                self.drawn_card[idx] = -1

                is_peek = (card == 7) | (card == 8)
                is_spy = (card == 9) | (card == 10)
                is_swap = (card == 11) | (card == 12)
                no_pow = ~(is_peek | is_spy | is_swap)

                if is_peek.any():
                    self.phase[idx[is_peek]] = PHASE_PEEK
                if is_spy.any():
                    self.phase[idx[is_spy]] = PHASE_SPY
                if is_swap.any():
                    self.phase[idx[is_swap]] = PHASE_SWAP_OWN
                if no_pow.any():
                    finish_mask[idx[no_pow]] = True

            single_swap_m = (
                m1
                & (actions >= ACT_OWN_SLOT_BASE)
                & (actions < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE)
            )
            if single_swap_m.any():
                idx = torch.nonzero(single_swap_m, as_tuple=False).squeeze(-1)
                ep = p[idx]
                s = actions[idx] - ACT_OWN_SLOT_BASE
                old_card = self.hands[idx, ep, s].clone()
                dcard = self.drawn_card[idx]
                from_disc = self.drawn_from_discard[idx]

                self.hands[idx, ep, s] = dcard
                self.discard_stack[idx, self.discard_len[idx]] = old_card
                self.discard_len[idx] += 1
                self.slot_last_changed[idx, ep, s] = self.turn_count[idx] + 1

                if from_disc.any():
                    i_d = idx[from_disc]
                    p_d = ep[from_disc]
                    s_d = s[from_disc]
                    self.known[i_d, :, p_d, s_d] = dcard[from_disc].unsqueeze(-1)
                    self.is_public[i_d, p_d, s_d] = True
                    self.public_known_by[i_d, p_d, s_d, :] = True
                    self.card_origin[i_d, p_d, s_d] = ORIGIN_DISCARD_PICK
                    self.card_swap_count[i_d, p_d, s_d] = 0
                    self._push_history(
                        i_d, p_d, EVT_DRAW_DISCARD_SWAP, card_val=old_card[from_disc], num_cards=1, target_slot=s_d, actor_slot=s_d
                    )
                from_deck = ~from_disc
                if from_deck.any():
                    i_k = idx[from_deck]
                    p_k = ep[from_deck]
                    s_k = s[from_deck]
                    self.known[i_k, :, p_k, s_k] = UNKNOWN_CARD
                    self.known[i_k, p_k, p_k, s_k] = dcard[from_deck]
                    self.is_public[i_k, p_k, s_k] = False
                    self.public_known_by[i_k, p_k, s_k, :] = False
                    self.public_known_by[i_k, p_k, s_k, p_k] = True
                    self.card_origin[i_k, p_k, s_k] = ORIGIN_DECK_REPLACE
                    self.card_swap_count[i_k, p_k, s_k] = 0
                    self._push_history(
                        i_k, p_k, EVT_DRAW_DECK_SWAP, card_val=old_card[from_deck], num_cards=1, target_slot=s_k, actor_slot=s_k
                    )
                finish_mask[idx] = True

            start_multi_m = m1 & (actions == ACT_MULTI_MATCH)
            if start_multi_m.any():
                idx = torch.nonzero(start_multi_m, as_tuple=False).squeeze(-1)
                self.multi_selected[idx] = False
                self.phase[idx] = PHASE_MULTI_SELECT

            # Atomic 1-step stacking of legally known matching slots (35..40)
            atomic_stack_m = m1 & (actions >= ACT_STACK_SLOT_BASE) & (actions < ACT_STACK_SLOT_END)
            if atomic_stack_m.any():
                idx = torch.nonzero(atomic_stack_m, as_tuple=False).squeeze(-1)
                ep = p[idx]
                fs = actions[idx] - ACT_STACK_SLOT_BASE
                fv = self.known[idx, ep, ep, fs]  # guaranteed == hands[idx, ep, fs]
                sel = (self.hands[idx, ep] >= 0) & (self.known[idx, ep, ep] == fv.unsqueeze(1))
                self._resolve_multi_batch(idx, ep, sel)
                finish_mask[idx] = True

            # Atomic intentional mismatch bloat (+1 card via 2-card fail, +2 cards via 3-card fail)
            bloat2_m = m1 & (actions == ACT_BLOAT_2)
            if bloat2_m.any():
                idx = torch.nonzero(bloat2_m, as_tuple=False).squeeze(-1)
                ep = p[idx]
                sel = self._select_bloat_slots_batch(idx, ep, target_k=2)
                self._resolve_multi_batch(idx, ep, sel)
                finish_mask[idx] = True

            bloat3_m = m1 & (actions == ACT_BLOAT_3)
            if bloat3_m.any():
                idx = torch.nonzero(bloat3_m, as_tuple=False).squeeze(-1)
                ep = p[idx]
                sel = self._select_bloat_slots_batch(idx, ep, target_k=3)
                self._resolve_multi_batch(idx, ep, sel)
                finish_mask[idx] = True

        # --- PHASE_MULTI_SELECT ---
        m2 = active & (ph == PHASE_MULTI_SELECT)
        if m2.any():
            add_slot_m = (
                m2
                & (actions >= ACT_OWN_SLOT_BASE)
                & (actions < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE)
            )
            if add_slot_m.any():
                idx = torch.nonzero(add_slot_m, as_tuple=False).squeeze(-1)
                s = actions[idx] - ACT_OWN_SLOT_BASE
                self.multi_selected[idx, s] = True

            confirm_m = m2 & (actions == ACT_MULTI_MATCH)
            if confirm_m.any():
                idx = torch.nonzero(confirm_m, as_tuple=False).squeeze(-1)
                ep = p[idx]
                sel = self.multi_selected[idx]
                self._resolve_multi_batch(idx, ep, sel)
                finish_mask[idx] = True

        # --- PHASE_PEEK ---
        m3 = active & (ph == PHASE_PEEK)
        if m3.any():
            do_peek = m3 & (actions != ACT_DISCARD_OR_SKIP)
            if do_peek.any():
                idx = torch.nonzero(do_peek, as_tuple=False).squeeze(-1)
                ep = p[idx]
                s = actions[idx] - ACT_OWN_SLOT_BASE
                self.known[idx, ep, ep, s] = self.hands[idx, ep, s]
                self.public_known_by[idx, ep, s, ep] = True
                self.peeks_used[idx, ep] += 1
                self._push_history(idx, ep, EVT_PEEK_OR_SPY, target_player=ep, target_slot=s)
            finish_mask[m3] = True

        # --- PHASE_SPY ---
        m4 = active & (ph == PHASE_SPY)
        if m4.any():
            do_spy = m4 & (actions != ACT_DISCARD_OR_SKIP)
            if do_spy.any():
                idx = torch.nonzero(do_spy, as_tuple=False).squeeze(-1)
                ep = p[idx]
                a_rel = actions[idx] - ACT_OPP_SLOT_BASE
                rel_opp = a_rel // MAX_HAND_SIZE + 1
                s = a_rel % MAX_HAND_SIZE
                target = (ep + rel_opp) % NUM_PLAYERS
                self.known[idx, ep, target, s] = self.hands[idx, target, s]
                self.public_known_by[idx, target, s, ep] = True
                self.spies_used[idx, ep] += 1
                self._push_history(idx, ep, EVT_PEEK_OR_SPY, target_player=target, target_slot=s)
            finish_mask[m4] = True

        # --- PHASE_SWAP_OWN ---
        m5 = active & (ph == PHASE_SWAP_OWN)
        if m5.any():
            skip_m = m5 & (actions == ACT_DISCARD_OR_SKIP)
            if skip_m.any():
                finish_mask[skip_m] = True
            pick_m = m5 & (actions != ACT_DISCARD_OR_SKIP)
            if pick_m.any():
                idx = torch.nonzero(pick_m, as_tuple=False).squeeze(-1)
                self.swap_own_slot[idx] = actions[idx] - ACT_OWN_SLOT_BASE
                self.phase[idx] = PHASE_SWAP_OPP

        # --- PHASE_SWAP_OPP ---
        m6 = active & (ph == PHASE_SWAP_OPP)
        if m6.any():
            idx = torch.nonzero(m6, as_tuple=False).squeeze(-1)
            ep = p[idx]
            s_own = self.swap_own_slot[idx]
            a_rel = actions[idx] - ACT_OPP_SLOT_BASE
            rel_opp = a_rel // MAX_HAND_SIZE + 1
            s_opp = a_rel % MAX_HAND_SIZE
            target = (ep + rel_opp) % NUM_PLAYERS

            own_card = self.hands[idx, ep, s_own].clone()
            opp_card = self.hands[idx, target, s_opp].clone()
            self.hands[idx, ep, s_own] = opp_card
            self.hands[idx, target, s_opp] = own_card

            own_k = self.known[idx, :, ep, s_own].clone()
            opp_k = self.known[idx, :, target, s_opp].clone()
            self.known[idx, :, ep, s_own] = opp_k
            self.known[idx, :, target, s_opp] = own_k

            own_pub = self.is_public[idx, ep, s_own].clone()
            opp_pub = self.is_public[idx, target, s_opp].clone()
            self.is_public[idx, ep, s_own] = opp_pub
            self.is_public[idx, target, s_opp] = own_pub

            # v5: Card Passport moves with the physical cards on Swap!
            own_pkb = self.public_known_by[idx, ep, s_own].clone()
            opp_pkb = self.public_known_by[idx, target, s_opp].clone()
            self.public_known_by[idx, ep, s_own] = opp_pkb
            self.public_known_by[idx, target, s_opp] = own_pkb

            own_sc = self.card_swap_count[idx, ep, s_own].clone()
            opp_sc = self.card_swap_count[idx, target, s_opp].clone()
            self.card_swap_count[idx, ep, s_own] = opp_sc + 1
            self.card_swap_count[idx, target, s_opp] = own_sc + 1

            self.card_origin[idx, ep, s_own] = ORIGIN_SWAPPED_BY_SELF
            self.card_origin[idx, target, s_opp] = ORIGIN_FORCED_OPP_SWAP

            nxt_turn = self.turn_count[idx] + 1
            self.slot_last_changed[idx, ep, s_own] = nxt_turn
            self.slot_last_changed[idx, target, s_opp] = nxt_turn

            self.swaps_used[idx, ep] += 1
            self._push_history(
                idx, ep, EVT_SWAP_POWER, target_player=target, target_slot=s_opp, actor_slot=s_own
            )
            finish_mask[idx] = True

        if finish_mask.any():
            f_idx = torch.nonzero(finish_mask, as_tuple=False).squeeze(-1)
            self._finish_turn(f_idx, called_cabo_mask[f_idx])

        return self.done & (~was_done)

    def get_unseen_counts(self, players: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = self.num_envs
        if players is None:
            players = self.current_player

        counts = self.deck_counts_t.unsqueeze(0).expand(B, NUM_CARD_VALUES).clone()
        d_valid = self.arange_52.unsqueeze(0) < self.discard_len.unsqueeze(1)
        counts.scatter_add_(1, self.discard_stack.clamp(min=0), -d_valid.long())

        k_flat = self.known[self.arange_B, players].reshape(B, NUM_SLOTS_TOTAL)
        k_valid = k_flat >= 0
        counts.scatter_add_(1, k_flat.clamp(min=0), -k_valid.long())

        can_see = self.has_drawn & ((players == self.current_player) | self.drawn_from_discard)
        counts.scatter_add_(
            1, self.drawn_card.clamp(min=0).unsqueeze(1), -can_see.long().unsqueeze(1)
        )
        return counts

    def get_match_state_feats(self, idx: torch.Tensor) -> torch.Tensor:
        """Build [M, 5, 16] symmetric round-boundary match state features for all 5 seats of envs `idx`."""
        M = idx.numel()
        cum = self.cum_scores[idx].float()  # [M, 5]
        rst_avail = (~self.reset_used[idx]).float()  # [M, 5]
        starter = self.next_round_starter[idx]  # [M]
        max_cum = (cum.max(dim=-1).values / float(MATCH_TARGET_SCORE)).clamp(max=1.5)  # [M]

        out = torch.zeros((M, NUM_PLAYERS, MATCH_STATE_DIM), dtype=torch.float32, device=self.device)
        m_ar = torch.arange(M, device=self.device).unsqueeze(1)
        for p in range(NUM_PLAYERS):
            rel = (p + self.player_arange) % NUM_PLAYERS  # [5]
            rel_exp = rel.unsqueeze(0).expand(M, NUM_PLAYERS)
            out[:, p, 0:5] = cum[m_ar, rel_exp] / float(MATCH_TARGET_SCORE)
            out[:, p, 5:10] = rst_avail[m_ar, rel_exp]
            rel_st = (starter - p) % NUM_PLAYERS
            out[torch.arange(M, device=self.device), p, 10 + rel_st] = 1.0
            out[:, p, 15] = max_cum
        return out

    def get_obs(self, players: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Build [B, 960] float32 strictly legal observation tensor (exact parity with ref_env)."""
        B = self.num_envs
        if players is None:
            players = self.current_player

        obs = torch.zeros((B, OBS_DIM), dtype=torch.float32, device=self.device)
        idx = 0

        # 1. Global & Phase + Match Context (64 dims)
        obs.scatter_(1, (idx + self.phase).unsqueeze(1), 1.0)
        idx += NUM_PHASES  # 7

        can_see_drawn = self.has_drawn & (
            (players == self.current_player) | self.drawn_from_discard
        )
        obs[:, idx] = self.has_drawn.float()
        obs[:, idx + 1] = (self.has_drawn & self.drawn_from_discard).float()
        if can_see_drawn.any():
            c_idx = torch.nonzero(can_see_drawn, as_tuple=False).squeeze(-1)
            dc = self.drawn_card[c_idx]
            obs[c_idx, idx + 2 + dc] = 1.0
            obs[c_idx, idx + 16] = dc.float() / 13.0
        idx += 17  # 24

        has_dtop = self.discard_len > 0
        if has_dtop.any():
            d_idx = torch.nonzero(has_dtop, as_tuple=False).squeeze(-1)
            dtop = self.discard_stack[d_idx, self.discard_len[d_idx] - 1]
            obs[d_idx, idx] = 1.0
            obs[d_idx, idx + 1 + dtop] = 1.0
        idx += 15  # 39

        obs[:, idx] = (DECK_SIZE - self.deck_ptr).float() / 31.0
        obs[:, idx + 1] = (self.turn_count.float() / float(MAX_TURNS)).clamp(max=1.0)
        has_cabo = self.cabo_caller >= 0
        if has_cabo.any():
            cb_idx = torch.nonzero(has_cabo, as_tuple=False).squeeze(-1)
            obs[cb_idx, idx + 2] = 1.0
            rel_caller = (self.cabo_caller[cb_idx] - players[cb_idx]) % NUM_PLAYERS
            obs[cb_idx, idx + 3 + rel_caller] = 1.0
            obs[cb_idx, idx + 8] = self.cabo_turns_left[cb_idx].float() / 4.0
        idx += 9  # 48

        is_cur = players == self.current_player
        obs[:, idx : idx + MAX_HAND_SIZE] = (
            self.multi_selected & is_cur.unsqueeze(1)
        ).float()
        has_swap_own = is_cur & (self.swap_own_slot >= 0)
        if has_swap_own.any():
            sw_idx = torch.nonzero(has_swap_own, as_tuple=False).squeeze(-1)
            obs[sw_idx, idx + MAX_HAND_SIZE + self.swap_own_slot[sw_idx]] = 1.0
        idx += 12  # 60

        # Match global context (4 dims)
        cum_f = self.cum_scores.float()
        max_cum = cum_f.max(dim=-1).values
        min_cum = cum_f.min(dim=-1).values
        my_cum = cum_f[self.arange_B, players]
        obs[:, idx] = (self.round_num.float() / 15.0).clamp(max=1.0)
        obs[:, idx + 1] = (max_cum / 100.0).clamp(max=1.5)
        obs[:, idx + 2] = (max_cum >= 80.0).float()
        obs[:, idx + 3] = ((my_cum - min_cum) / 50.0).clamp(-1.5, 1.5)
        idx += 4  # 64

        # 2. Card-counting stats (18 dims)
        unseen = self.get_unseen_counts(players).float()
        unseen_total = unseen.sum(dim=-1, keepdim=True)
        obs[:, idx : idx + NUM_CARD_VALUES] = unseen / self.deck_counts_f.unsqueeze(0)
        idx += NUM_CARD_VALUES

        has_unseen = unseen_total.squeeze(-1) > 0
        probs = torch.where(
            unseen_total > 0, unseen / unseen_total.clamp(min=1.0), torch.zeros_like(unseen)
        )
        e_val = (probs * self.card_vals_f.unsqueeze(0)).sum(dim=-1)
        e_val = torch.where(has_unseen, e_val, torch.full_like(e_val, 6.5))
        var_val = (probs * (self.card_vals_f.unsqueeze(0) - e_val.unsqueeze(1)) ** 2).sum(dim=-1)
        std_val = torch.where(has_unseen, var_val.clamp(min=0.0).sqrt(), torch.zeros_like(e_val))
        p_le3 = torch.where(has_unseen, probs[:, :4].sum(dim=-1), torch.zeros_like(e_val))
        p_ge9 = torch.where(has_unseen, probs[:, 9:].sum(dim=-1), torch.zeros_like(e_val))

        obs[:, idx] = e_val / 13.0
        obs[:, idx + 1] = std_val / 5.0
        obs[:, idx + 2] = p_le3
        obs[:, idx + 3] = p_ge9
        idx += 4  # 82

        # 2b. Exact-100 sniping legal features for `players` (4 dims)
        rst_avail_p = ~self.reset_used[self.arange_B, players]  # [B]
        p_hands_own = self.hands[self.arange_B, players]  # [B, 6]
        p_occ_own = p_hands_own >= 0
        p_k_own = self.known[self.arange_B, players, players]  # [B, 6]
        p_is_k_own = p_occ_own & (p_k_own >= 0)
        p_unk_cnt = (p_occ_own & (~p_is_k_own)).sum(dim=-1)  # [B]
        p_known_sum = torch.where(p_is_k_own, p_k_own, torch.zeros_like(p_k_own)).sum(dim=-1)  # [B]
        p_est_sum = p_known_sum.float() + p_unk_cnt.float() * e_val
        p_cum_long = self.cum_scores[self.arange_B, players]
        need_100 = 100.0 - p_cum_long.float()

        obs[:, idx] = torch.where(rst_avail_p, (need_100 / 40.0).clamp(0.0, 1.0), torch.zeros_like(e_val))
        obs[:, idx + 1] = torch.where(rst_avail_p, ((p_est_sum - need_100) / 20.0).clamp(-1.0, 1.0), torch.zeros_like(e_val))
        obs[:, idx + 2] = (rst_avail_p & (p_unk_cnt == 0) & ((p_cum_long + p_known_sum) == 100)).float()
        new_sums_if_swap = p_cum_long.unsqueeze(1) + p_known_sum.unsqueeze(1) - p_k_own + self.drawn_card.unsqueeze(1)
        any_slot_hits_100 = (p_occ_own & (new_sums_if_swap == 100)).any(dim=-1)
        obs[:, idx + 3] = (rst_avail_p & (p_unk_cnt == 0) & can_see_drawn & any_slot_hits_100).float()
        idx += 4  # 86

        # Relative player ordering [B, 5]
        rel_players = (players.unsqueeze(1) + self.player_arange.unsqueeze(0)) % NUM_PLAYERS
        b_exp = self.arange_B.unsqueeze(1)

        rel_hands = self.hands[b_exp, rel_players]
        rel_occ = rel_hands >= 0
        known_p = self.known[self.arange_B, players]
        rel_known = known_p[b_exp, rel_players]
        rel_k_mask = rel_known >= 0

        rel_is_public = self.is_public[b_exp, rel_players]
        diag_owner_knows = self.known[:, self.player_arange, self.player_arange, :] >= 0
        rel_owner_knows = diag_owner_knows[b_exp, rel_players]

        # 3. Per-player summary features (5 x 18 = 90 dims)
        hand_sizes = rel_occ.sum(dim=-1).float()
        known_counts = rel_k_mask.sum(dim=-1).float()
        known_sums = torch.where(rel_k_mask, rel_known, torch.zeros_like(rel_known)).sum(dim=-1).float()
        est_sums = known_sums + (hand_sizes - known_counts) * e_val.unsqueeze(1)

        pub_cnt = rel_is_public.sum(dim=-1).float()
        owner_known_cnt = rel_owner_knows.sum(dim=-1).float()
        disc_draws = self.discard_draws_count[b_exp, rel_players].float()
        last_disc = self.last_discard_draw_val[b_exp, rel_players].float()
        last_disc_norm = torch.where(last_disc >= 0, last_disc / 13.0, torch.full_like(last_disc, -1.0 / 13.0))
        peeks = self.peeks_used[b_exp, rel_players].float()
        spies = self.spies_used[b_exp, rel_players].float()
        swaps = self.swaps_used[b_exp, rel_players].float()
        multis = self.multi_successes[b_exp, rel_players].float()

        rel_cum = cum_f[b_exp, rel_players]
        rel_reset_avail = (~self.reset_used[b_exp, rel_players]).float()
        rel_dist_100 = (100.0 - rel_cum).clamp(min=0.0) / 100.0

        # v3: Explicit per-player 100->50 snipe threat & match-ending alerts (4 dims)
        rel_rst_b = ~self.reset_used[b_exp, rel_players]
        in_snipe = rel_rst_b & (rel_cum >= 60.0) & (rel_cum <= 96.0) & (max_cum.unsqueeze(1) >= 72.0)
        snipe_tell = in_snipe & (last_disc >= 5.0)
        rel_need_100 = 100.0 - rel_cum
        est_minus_need = torch.where(
            rel_rst_b,
            ((est_sums - rel_need_100) / 20.0).clamp(-1.0, 1.0),
            torch.zeros_like(rel_cum),
        )
        can_end_soon = (rel_cum + est_sums >= 100.0).float()

        # v3: Cross-round in-match opponent modeling (4 dims, 100% legal public history!)
        has_rounds = self.round_num.unsqueeze(1) > 0
        r_den = self.round_num.clamp(min=1).float().unsqueeze(1)
        rel_c_calls = self.match_cabo_calls[b_exp, rel_players].float()
        rel_c_fails = self.match_cabo_fails[b_exp, rel_players].float()
        rel_m_score = self.match_score_sum[b_exp, rel_players].float()
        rel_m_disc = self.match_disc_draws[b_exp, rel_players].float()

        m_cabo_rate = (rel_c_calls / r_den).clamp(0.0, 1.0)
        m_cabo_fail_rate = torch.where(rel_c_calls > 0.0, rel_c_fails / rel_c_calls.clamp(min=1.0), torch.zeros_like(rel_c_calls))
        m_avg_score = torch.where(has_rounds, ((rel_m_score / r_den) / 25.0).clamp(0.0, 1.5), torch.zeros_like(rel_m_score))
        m_disc_rate = torch.where(has_rounds, ((rel_m_disc / r_den) / 3.0).clamp(0.0, 1.5), torch.zeros_like(rel_m_disc))

        psumm = torch.stack(
            [
                hand_sizes / 6.0,
                known_counts / 6.0,
                known_sums / 52.0,
                est_sums / 52.0,
                known_sums / 52.0,
                (est_sums - est_sums[:, :1]) / 26.0,
                pub_cnt / 6.0,
                (disc_draws / 10.0).clamp(max=1.0),
                last_disc_norm,
                (peeks / 5.0).clamp(max=1.0),
                (spies / 5.0).clamp(max=1.0),
                (swaps / 5.0).clamp(max=1.0),
                (multis / 3.0).clamp(max=1.0),
                owner_known_cnt / 6.0,
                rel_cum / 100.0,
                (rel_cum - rel_cum[:, :1]) / 50.0,
                rel_reset_avail,
                rel_dist_100,
                in_snipe.float(),
                snipe_tell.float(),
                est_minus_need,
                can_end_soon,
                m_cabo_rate,
                m_cabo_fail_rate,
                m_avg_score,
                m_disc_rate,
            ],
            dim=-1,
        )  # [B, 5, 26]
        obs[:, idx : idx + NUM_PLAYERS * 26] = psumm.reshape(B, -1)
        idx += NUM_PLAYERS * 26  # 216

        # 4. Per-slot features (30 x 34 = 1020 dims)
        other_knows_abs = ((self.known >= 0) & self.non_diag_mask).any(dim=1) & (~self.is_public)
        rel_other_knows = other_knows_abs[b_exp, rel_players]
        rel_last_changed = self.slot_last_changed[b_exp, rel_players]
        rel_age = (self.turn_count.view(B, 1, 1) - rel_last_changed).clamp(min=0).float() / 30.0
        rel_age = rel_age.clamp(max=1.0)

        slot_feats = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, SLOT_FEAT_DIM), dtype=torch.float32, device=self.device)
        slot_feats[..., 0] = rel_occ.float()
        slot_feats[..., 1] = (rel_occ & rel_k_mask).float()

        k_oh = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, NUM_CARD_VALUES), dtype=torch.float32, device=self.device)
        k_oh.scatter_(-1, rel_known.clamp(min=0).unsqueeze(-1), (rel_occ & rel_k_mask).float().unsqueeze(-1))
        slot_feats[..., 2:16] = k_oh

        val_or_exp = torch.where(
            rel_k_mask, rel_known.float() / 13.0, e_val.view(B, 1, 1).expand(B, NUM_PLAYERS, MAX_HAND_SIZE) / 13.0
        )
        slot_feats[..., 16] = torch.where(rel_occ, val_or_exp, torch.zeros_like(val_or_exp))
        slot_feats[..., 17] = (rel_occ & rel_is_public).float()
        slot_feats[..., 18] = (rel_occ & rel_owner_knows).float()
        slot_feats[..., 19] = (rel_occ & rel_other_knows).float()
        slot_feats[..., 20] = torch.where(rel_occ, rel_age, torch.zeros_like(rel_age))
        is_self = torch.zeros((1, NUM_PLAYERS, MAX_HAND_SIZE), dtype=torch.bool, device=self.device)
        is_self[:, 0, :] = True
        slot_feats[..., 21] = (rel_occ & is_self).float()

        # v5 Card Passport (12 dims: 5 public_known_by_rel + 6 card_origin_oh + 1 swap_count)
        pkb_owner = self.public_known_by[b_exp, rel_players]  # [B, 5, 6, 5]
        pkb_rel = pkb_owner.gather(
            -1, rel_players.view(B, 1, 1, NUM_PLAYERS).expand(B, NUM_PLAYERS, MAX_HAND_SIZE, NUM_PLAYERS)
        )
        slot_feats[..., 22:27] = (rel_occ.unsqueeze(-1) & pkb_rel).float()

        rel_orig = self.card_origin[b_exp, rel_players]  # [B, 5, 6]
        orig_valid = rel_occ & (rel_orig >= 0) & (rel_orig < NUM_CARD_ORIGINS)
        orig_oh = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, NUM_CARD_ORIGINS), dtype=torch.float32, device=self.device)
        orig_oh.scatter_(-1, rel_orig.clamp(0, NUM_CARD_ORIGINS - 1).unsqueeze(-1), orig_valid.float().unsqueeze(-1))
        slot_feats[..., 27:33] = orig_oh

        rel_sc = (self.card_swap_count[b_exp, rel_players].float() / 3.0).clamp(max=1.0)
        slot_feats[..., 33] = torch.where(rel_occ, rel_sc, torch.zeros_like(rel_sc))

        obs[:, idx : idx + NUM_SLOTS_TOTAL * SLOT_FEAT_DIM] = slot_feats.reshape(B, -1)
        idx += NUM_SLOTS_TOTAL * SLOT_FEAT_DIM

        # 5. Recent public action history (24 x 17 = 408 dims)
        hist = self.history
        h_ev = hist[..., 1]
        h_valid = h_ev != EVT_NONE
        h_feats = torch.zeros((B, HISTORY_LEN, HIST_FEAT_DIM), dtype=torch.float32, device=self.device)
        if h_valid.any():
            h_actor_rel = (hist[..., 0] - players.unsqueeze(1)) % NUM_PLAYERS
            a_oh = torch.zeros((B, HISTORY_LEN, NUM_PLAYERS), dtype=torch.float32, device=self.device)
            a_oh.scatter_(-1, h_actor_rel.clamp(min=0).unsqueeze(-1), h_valid.float().unsqueeze(-1))
            h_feats[..., 0:5] = a_oh

            ev_oh = torch.zeros((B, HISTORY_LEN, NUM_EVENT_TYPES), dtype=torch.float32, device=self.device)
            ev_oh.scatter_(-1, (h_ev - 1).clamp(min=0).unsqueeze(-1), h_valid.float().unsqueeze(-1))
            h_feats[..., 5:12] = ev_oh

            cval = hist[..., 2].float()
            cval_n = torch.where(cval >= 0, cval / 13.0, torch.full_like(cval, -1.0 / 13.0))
            h_feats[..., 12] = torch.where(h_valid, cval_n, torch.zeros_like(cval_n))
            h_feats[..., 13] = torch.where(h_valid, hist[..., 3].float() / 4.0, torch.zeros_like(cval_n))

            tgt_p = hist[..., 4]
            has_tp = h_valid & (tgt_p >= 0)
            tgt_rel = ((tgt_p - players.unsqueeze(1)) % NUM_PLAYERS).float() / 4.0
            h_feats[..., 14] = torch.where(
                h_valid,
                torch.where(has_tp, tgt_rel, torch.full_like(tgt_rel, -1.0)),
                torch.zeros_like(tgt_rel),
            )

            tgt_s = hist[..., 5].float()
            tgt_s_n = torch.where(tgt_s >= 0, tgt_s / 5.0, torch.full_like(tgt_s, -1.0))
            h_feats[..., 15] = torch.where(h_valid, tgt_s_n, torch.zeros_like(tgt_s_n))

            act_s = hist[..., 6].float()
            act_s_n = torch.where(act_s >= 0, act_s / 5.0, torch.full_like(act_s, -1.0))
            h_feats[..., 16] = torch.where(h_valid, act_s_n, torch.zeros_like(act_s_n))

        obs[:, idx : idx + HISTORY_LEN * HIST_FEAT_DIM] = h_feats.reshape(B, -1)
        idx += HISTORY_LEN * HIST_FEAT_DIM
        return obs

    def get_oracle(self, players: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = self.num_envs
        if players is None:
            players = self.current_player

        oracle = torch.zeros((B, ORACLE_DIM), dtype=torch.float32, device=self.device)
        rel_players = (players.unsqueeze(1) + self.player_arange.unsqueeze(0)) % NUM_PLAYERS
        rel_hands = self.hands[self.arange_B.unsqueeze(1), rel_players]
        rel_occ = rel_hands >= 0

        slot_o = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, 15), dtype=torch.float32, device=self.device)
        oh = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, NUM_CARD_VALUES), dtype=torch.float32, device=self.device)
        oh.scatter_(-1, rel_hands.clamp(min=0).unsqueeze(-1), rel_occ.float().unsqueeze(-1))
        slot_o[..., :14] = oh
        slot_o[..., 14] = torch.where(rel_occ, rel_hands.float() / 13.0, torch.zeros_like(rel_hands, dtype=torch.float32))
        oracle[:, :450] = slot_o.reshape(B, 450)

        true_sums = torch.where(rel_occ, rel_hands, torch.zeros_like(rel_hands)).sum(dim=-1).float()
        hs = rel_occ.sum(dim=-1)
        cnt12 = (rel_hands == 12).sum(dim=-1).clamp(max=2)
        cnt13 = (rel_hands == 13).sum(dim=-1).clamp(max=2)
        kamikaze_prog = torch.where(hs == 4, (cnt12 + cnt13).float() / 4.0, torch.zeros_like(true_sums))

        min_sum = true_sums.min(dim=-1, keepdim=True).values
        is_low = (true_sums == min_sum).float()
        less = (true_sums.unsqueeze(1) < true_sums.unsqueeze(2)).sum(dim=-1).float()
        eq = (true_sums.unsqueeze(1) == true_sums.unsqueeze(2)).sum(dim=-1).float() - 1.0
        rank = (less + 0.5 * eq) / 4.0

        ps = torch.stack(
            [
                true_sums / 52.0,
                (true_sums - true_sums[:, :1]) / 26.0,
                is_low,
                rank,
                is_low,
                kamikaze_prog,
            ],
            dim=-1,
        )
        oracle[:, 450:480] = ps.reshape(B, 30)

        rem_valid = self.arange_52.unsqueeze(0) >= self.deck_ptr.unsqueeze(1)
        rem_counts = torch.zeros((B, NUM_CARD_VALUES), dtype=torch.float32, device=self.device)
        rem_counts.scatter_add_(1, self.decks, rem_valid.float())
        oracle[:, 480:494] = rem_counts / self.deck_counts_f.unsqueeze(0)
        return oracle

    def get_belief_targets(self, players: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = self.num_envs
        if players is None:
            players = self.current_player

        rel_players = (players.unsqueeze(1) + self.player_arange.unsqueeze(0)) % NUM_PLAYERS
        rel_hands = self.hands[self.arange_B.unsqueeze(1), rel_players]
        known_p = self.known[self.arange_B, players]
        rel_known = known_p[self.arange_B.unsqueeze(1), rel_players]

        unknown_occ = (rel_hands >= 0) & (rel_known < 0)
        targets = torch.where(unknown_occ, rel_hands, torch.full_like(rel_hands, -100))
        return targets.reshape(B, NUM_SLOTS_TOTAL)
