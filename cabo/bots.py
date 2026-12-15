"""Vectorized baseline bots for 5-player Cabo (strictly legal partial observability).

All bots operate directly on `CaboVecEnv` GPU/CPU tensors for ultra-fast
training (curriculum / PFSP anchors) and evaluation.
"""

from __future__ import annotations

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
    MAX_HAND_SIZE,
    NUM_ACTIONS,
    NUM_CARD_VALUES,
    NUM_PLAYERS,
    PHASE_MULTI_SELECT,
    PHASE_PEEK,
    PHASE_RESOLVE_DRAWN,
    PHASE_SPY,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
)
from cabo.vec_env import CaboVecEnv


class BaseBot:
    name: str = "base"

    def act(self, env: CaboVecEnv, mask: torch.Tensor, env_mask: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


class RandomBot(BaseBot):
    """Uniform random legal action bot."""

    name = "random"

    def __init__(self, seed: int = 123):
        self.seed = seed
        self._gen: torch.Generator | None = None

    def _get_gen(self, device: torch.device) -> torch.Generator:
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(self.seed)
        return self._gen

    @torch.no_grad()
    def act(self, env: CaboVecEnv, mask: torch.Tensor, env_mask: torch.Tensor | None = None) -> torch.Tensor:
        gen = self._get_gen(mask.device)
        scores = torch.rand(mask.shape, generator=gen, device=mask.device)
        scores = scores.masked_fill(~mask, -1.0)
        return scores.argmax(dim=-1)


class GreedyBot(BaseBot):
    """Simple greedy rule-based bot (replaces higher known cards, basic Cabo threshold)."""

    name = "greedy"

    @torch.no_grad()
    def act(self, env: CaboVecEnv, mask: torch.Tensor, env_mask: torch.Tensor | None = None) -> torch.Tensor:
        B = env.num_envs
        device = env.device
        p = env.current_player
        ph = env.phase
        ar = env.arange_B

        # Fallback: first legal action
        actions = mask.long().argmax(dim=-1)

        own_occ = env.hands[ar, p] >= 0  # [B, 6]
        own_known = env.known[ar, p, p]  # [B, 6]
        own_is_known = own_known >= 0
        own_unknown = own_occ & (~own_is_known)
        hand_size = own_occ.sum(dim=-1)
        unk_cnt = own_unknown.sum(dim=-1)

        known_sum = torch.where(own_is_known, own_known, torch.zeros_like(own_known)).sum(dim=-1).float()
        est_sum = known_sum + unk_cnt.float() * 6.5

        # Estimated value of each own slot (-100 if empty)
        slot_est = torch.where(
            own_is_known, own_known.float(), torch.full_like(own_known, 6.5, dtype=torch.float32)
        )
        slot_est = torch.where(own_occ, slot_est, torch.full_like(slot_est, -100.0))
        best_replace_val, best_replace_slot = slot_est.max(dim=-1)

        # PHASE_TURN_START
        m0 = ph == PHASE_TURN_START
        if m0.any():
            has_dtop = env.discard_len > 0
            dtop = torch.where(
                has_dtop,
                env.discard_stack[ar, (env.discard_len - 1).clamp(min=0)],
                torch.full((B,), 99, device=device, dtype=torch.long),
            )
            want_cabo = mask[:, ACT_CABO] & (unk_cnt == 0) & (est_sum <= 7.0)
            want_disc = mask[:, ACT_DRAW_DISCARD] & (dtop <= 3) & (dtop.float() < best_replace_val - 2.0)
            a0 = torch.where(
                want_cabo,
                torch.full((B,), ACT_CABO, device=device, dtype=torch.long),
                torch.where(
                    want_disc,
                    torch.full((B,), ACT_DRAW_DISCARD, device=device, dtype=torch.long),
                    torch.full((B,), ACT_DRAW_DECK, device=device, dtype=torch.long),
                ),
            )
            actions = torch.where(m0, a0, actions)

        # PHASE_RESOLVE_DRAWN
        m1 = ph == PHASE_RESOLVE_DRAWN
        if m1.any():
            dc = env.drawn_card.float()
            can_discard = mask[:, ACT_DISCARD_OR_SKIP]
            should_swap = (~can_discard) | (dc < best_replace_val - 0.5)
            a1 = torch.where(
                should_swap,
                ACT_OWN_SLOT_BASE + best_replace_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m1, a1, actions)

        # PHASE_PEEK
        m3 = ph == PHASE_PEEK
        if m3.any():
            has_unk = own_unknown.any(dim=-1)
            unk_slot = own_unknown.long().argmax(dim=-1)
            a3 = torch.where(
                has_unk,
                ACT_OWN_SLOT_BASE + unk_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m3, a3, actions)

        # PHASE_SPY
        m4 = ph == PHASE_SPY
        if m4.any():
            opp_players = (p.unsqueeze(1) + env.opp_rel_offsets.unsqueeze(0)) % NUM_PLAYERS
            opp_occ = (env.hands[ar.unsqueeze(1), opp_players] >= 0).reshape(B, 24)
            known_p = env.known[ar, p]  # [B, 5, 6]
            opp_unk = opp_occ & ((known_p[ar.unsqueeze(1), opp_players] < 0).reshape(B, 24))
            has_opp_unk = opp_unk.any(dim=-1)
            spy_idx = opp_unk.long().argmax(dim=-1)
            a4 = torch.where(
                has_opp_unk,
                ACT_OPP_SLOT_BASE + spy_idx,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m4, a4, actions)

        # PHASE_SWAP_OWN: swap only if holding a known card >= 10
        m5 = ph == PHASE_SWAP_OWN
        if m5.any():
            known_only_val = torch.where(own_is_known, own_known.float(), torch.full_like(slot_est, -100.0))
            max_kv, max_ks = known_only_val.max(dim=-1)
            do_swap = max_kv >= 10.0
            a5 = torch.where(
                do_swap,
                ACT_OWN_SLOT_BASE + max_ks,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m5, a5, actions)

        # PHASE_SWAP_OPP: pick lowest known opponent card, else first occupied
        m6 = ph == PHASE_SWAP_OPP
        if m6.any():
            opp_players = (p.unsqueeze(1) + env.opp_rel_offsets.unsqueeze(0)) % NUM_PLAYERS
            opp_occ = (env.hands[ar.unsqueeze(1), opp_players] >= 0).reshape(B, 24)
            known_p = env.known[ar, p]
            opp_k = known_p[ar.unsqueeze(1), opp_players].reshape(B, 24)
            opp_val = torch.where(opp_k >= 0, opp_k.float(), torch.full_like(opp_k, 6.5, dtype=torch.float32))
            opp_val = torch.where(opp_occ, opp_val, torch.full_like(opp_val, 100.0))
            best_opp = opp_val.argmin(dim=-1)
            actions = torch.where(m6, ACT_OPP_SLOT_BASE + best_opp, actions)

        # Safety: enforce legality
        illegal = ~mask[ar, actions]
        if illegal.any():
            actions = torch.where(illegal, mask.long().argmax(dim=-1), actions)
        return actions


class HeuristicBot(BaseBot):
    """Strong rule-based 5-player Cabo bot using exact card counting, zero-error
    multi-card stacking, power-value estimation, targeted Spy/Swap, and dynamic Cabo calls.
    """

    name = "heuristic"

    @torch.no_grad()
    def act(self, env: CaboVecEnv, mask: torch.Tensor, env_mask: torch.Tensor | None = None) -> torch.Tensor:
        B = env.num_envs
        device = env.device
        p = env.current_player
        ph = env.phase
        ar = env.arange_B

        actions = mask.long().argmax(dim=-1)

        # Exact legal card counting -> expected unseen card value
        unseen = env.get_unseen_counts(p).float()
        u_tot = unseen.sum(dim=-1, keepdim=True)
        probs = torch.where(u_tot > 0, unseen / u_tot.clamp(min=1.0), torch.zeros_like(unseen))
        e_val = (probs * env.card_vals_f.unsqueeze(0)).sum(dim=-1)
        e_val = torch.where(u_tot.squeeze(-1) > 0, e_val, torch.full_like(e_val, 6.5))  # [B]

        # Own hand info
        own_occ = env.hands[ar, p] >= 0  # [B, 6]
        own_known = env.known[ar, p, p]  # [B, 6]
        own_is_known = own_occ & (own_known >= 0)
        own_unknown = own_occ & (~own_is_known)
        hand_size = own_occ.sum(dim=-1)
        unk_cnt = own_unknown.sum(dim=-1)

        # Known duplicate counts per rank 0..13 -> [B, 14]
        own_rank_counts = torch.zeros((B, NUM_CARD_VALUES), dtype=torch.long, device=device)
        own_rank_counts.scatter_add_(1, own_known.clamp(min=0), own_is_known.long())

        # Best guaranteed multi-card match rank (count >= 2) maximizing k * v
        vals_t = env.card_vals_f.unsqueeze(0)  # [1, 14]
        dup_mask = own_rank_counts >= 2
        dup_total_val = torch.where(
            dup_mask, own_rank_counts.float() * vals_t, torch.full_like(own_rank_counts, -100.0, dtype=torch.float32)
        )
        best_dup_sum, best_dup_rank = dup_total_val.max(dim=-1)  # [B]
        has_dup = best_dup_sum > -50.0

        # Own slot value estimates (-100 if empty)
        slot_est = torch.where(own_is_known, own_known.float(), e_val.unsqueeze(1).expand(B, MAX_HAND_SIZE))
        slot_est = torch.where(own_occ, slot_est, torch.full_like(slot_est, -100.0))
        best_single_val, best_single_slot = slot_est.max(dim=-1)

        # Relative player estimates [B, 5]
        rel_players = (p.unsqueeze(1) + env.player_arange.unsqueeze(0)) % NUM_PLAYERS
        b_exp = ar.unsqueeze(1)
        rel_occ = env.hands[b_exp, rel_players] >= 0  # [B, 5, 6]
        known_p = env.known[ar, p]  # [B, 5, 6]
        rel_known = known_p[b_exp, rel_players]
        rel_k_mask = rel_occ & (rel_known >= 0)
        rel_hs = rel_occ.sum(dim=-1).float()
        rel_kc = rel_k_mask.sum(dim=-1).float()
        rel_ks = torch.where(rel_k_mask, rel_known, torch.zeros_like(rel_known)).sum(dim=-1).float()
        # Opponents who draw from discard pile are typically lower than raw e_val
        rel_disc_draws = env.discard_draws_count[b_exp, rel_players].float()
        opp_est_sums = rel_ks + (rel_hs - rel_kc) * e_val.unsqueeze(1) - 1.2 * rel_disc_draws
        my_est_sum = rel_ks[:, 0] + (rel_hs[:, 0] - rel_kc[:, 0]) * e_val
        min_opp_est = opp_est_sums[:, 1:].min(dim=-1).values

        # Opponent per-slot estimates [B, 24]
        opp_occ_24 = rel_occ[:, 1:, :].reshape(B, 24)
        opp_k_24 = rel_known[:, 1:, :].reshape(B, 24)
        opp_k_mask_24 = opp_occ_24 & (opp_k_24 >= 0)
        opp_slot_est = torch.where(
            opp_k_mask_24, opp_k_24.float(), e_val.unsqueeze(1).expand(B, 24)
        )
        # Prefer targeting opponents with lower estimated total when unknown
        opp_threat_bonus = (
            (opp_est_sums[:, 1:].mean(dim=-1, keepdim=True) - opp_est_sums[:, 1:])
            .clamp(-10.0, 10.0)
            .unsqueeze(-1)
            .expand(B, 4, MAX_HAND_SIZE)
            .reshape(B, 24)
            * 0.08
        )
        opp_swap_cost = torch.where(opp_occ_24, opp_slot_est - opp_threat_bonus, torch.full_like(opp_slot_est, 100.0))
        min_opp_swap_val, best_opp_swap_idx = opp_swap_cost.min(dim=-1)
        # True expected swap gain for own best slot vs best opp slot
        best_opp_raw_est = opp_slot_est[ar, best_opp_swap_idx]
        best_swap_gain = best_single_val - best_opp_raw_est

        # --- PHASE_TURN_START ---
        m0 = ph == PHASE_TURN_START
        if m0.any():
            has_dtop = env.discard_len > 0
            dtop = torch.where(
                has_dtop,
                env.discard_stack[ar, (env.discard_len - 1).clamp(min=0)],
                torch.full((B,), 99, device=device, dtype=torch.long),
            ).float()

            # Dynamic Cabo condition:
            # 1) All own cards known & very low (<= 5) OR clearly beating opponents
            # 2) Late game (few deck cards left) with strong lead
            cabo_risk_est = my_est_sum + 1.5 * unk_cnt.float()
            deck_rem = (52 - env.deck_ptr).float()
            can_cabo = mask[:, ACT_CABO]
            want_cabo = can_cabo & (
                ((unk_cnt == 0) & (my_est_sum <= 5.0))
                | ((unk_cnt == 0) & (my_est_sum <= 8.0) & (my_est_sum <= min_opp_est - 5.0))
                | ((unk_cnt <= 1) & (cabo_risk_est <= 6.5) & (cabo_risk_est <= min_opp_est - 6.0))
                | ((deck_rem <= 8.0) & (unk_cnt == 0) & (my_est_sum <= min_opp_est - 4.0) & (my_est_sum <= 11.0))
            )

            # Evaluate taking discard_top (single swap or guaranteed multi-match)
            can_multi = (hand_size >= 2) & (hand_size < MAX_HAND_SIZE) & has_dup
            multi_gain = torch.where(can_multi, best_dup_sum - dtop, torch.full_like(dtop, -100.0))
            single_gain = best_single_val - dtop
            best_disc_gain = torch.maximum(single_gain, multi_gain)

            # Threshold: drawing from deck gives ~2.5-3.5 expected value (low cards + powers),
            # lowered slightly when Cabo is already called (final turn!).
            disc_thresh = torch.where(
                env.cabo_caller >= 0,
                torch.full_like(dtop, 2.0),
                torch.full_like(dtop, 3.8),
            )
            want_disc = mask[:, ACT_DRAW_DISCARD] & (
                (best_disc_gain >= disc_thresh)
                | (can_multi & (multi_gain >= 2.5) & (dtop <= 6.0))
                | ((dtop <= 1.0) & (best_disc_gain >= 2.0))
            )

            a0 = torch.where(
                want_cabo,
                torch.full((B,), ACT_CABO, device=device, dtype=torch.long),
                torch.where(
                    want_disc,
                    torch.full((B,), ACT_DRAW_DISCARD, device=device, dtype=torch.long),
                    torch.full((B,), ACT_DRAW_DECK, device=device, dtype=torch.long),
                ),
            )
            actions = torch.where(m0, a0, actions)

        # --- PHASE_RESOLVE_DRAWN ---
        m1 = ph == PHASE_RESOLVE_DRAWN
        if m1.any():
            dc = env.drawn_card.float()
            can_discard = mask[:, ACT_DISCARD_OR_SKIP]

            # Find lowest-indexed slot matching `best_dup_rank` for 1-step atomic stack
            is_best_dup_slot = own_is_known & (own_known == best_dup_rank.unsqueeze(1))
            best_dup_first_slot = (is_best_dup_slot.long() * env.slot_rev_weights.unsqueeze(0)).argmax(dim=-1)
            atomic_stack_act = ACT_STACK_SLOT_BASE + best_dup_first_slot
            can_atomic_stack = mask[ar, atomic_stack_act] & has_dup
            can_multi = can_atomic_stack | (mask[:, ACT_MULTI_MATCH] & has_dup)

            # Expected value of discarding (0 normally, positive if useful power!)
            is_peek = (env.drawn_card == 7) | (env.drawn_card == 8)
            is_spy = (env.drawn_card == 9) | (env.drawn_card == 10)
            is_swap = (env.drawn_card == 11) | (env.drawn_card == 12)
            # Power bonus in points-equivalent
            power_val = torch.zeros((B,), dtype=torch.float32, device=device)
            power_val = torch.where(is_peek & (unk_cnt > 0), torch.full_like(power_val, 2.2), power_val)
            power_val = torch.where(is_spy, torch.full_like(power_val, 1.2), power_val)
            power_val = torch.where(is_swap, best_swap_gain.clamp(min=0.0) * 0.95, power_val)
            discard_val = torch.where(can_discard, power_val, torch.full_like(power_val, -1e6))

            single_gain = best_single_val - dc
            # Slight bonus for reducing hand size via multi-match (+1.0)
            multi_gain = torch.where(can_multi, best_dup_sum - dc + 1.0, torch.full_like(dc, -1e6))

            # Pick best of {discard, single_swap, atomic_stack/multi_match}
            use_multi = (multi_gain >= single_gain) & (multi_gain >= discard_val) & can_multi
            use_single = (~use_multi) & ((single_gain >= discard_val) | (~can_discard))
            multi_act = torch.where(
                can_atomic_stack,
                atomic_stack_act,
                torch.full((B,), ACT_MULTI_MATCH, device=device, dtype=torch.long),
            )

            a1 = torch.where(
                use_multi,
                multi_act,
                torch.where(
                    use_single,
                    ACT_OWN_SLOT_BASE + best_single_slot,
                    torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
                ),
            )
            actions = torch.where(m1, a1, actions)

        # --- PHASE_MULTI_SELECT ---
        m2 = ph == PHASE_MULTI_SELECT
        if m2.any():
            # Select all known slots matching `best_dup_rank`, then confirm!
            target_slots = own_is_known & (own_known == best_dup_rank.unsqueeze(1)) & (~env.multi_selected)
            can_add = target_slots & mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE]
            has_more = can_add.any(dim=-1)
            next_slot = can_add.long().argmax(dim=-1)
            a2 = torch.where(
                has_more,
                ACT_OWN_SLOT_BASE + next_slot,
                torch.where(
                    mask[:, ACT_MULTI_MATCH],
                    torch.full((B,), ACT_MULTI_MATCH, device=device, dtype=torch.long),
                    mask.long().argmax(dim=-1),
                ),
            )
            actions = torch.where(m2, a2, actions)

        # --- PHASE_PEEK ---
        m3 = ph == PHASE_PEEK
        if m3.any():
            has_unk = own_unknown.any(dim=-1)
            unk_slot = own_unknown.long().argmax(dim=-1)
            a3 = torch.where(
                has_unk,
                ACT_OWN_SLOT_BASE + unk_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m3, a3, actions)

        # --- PHASE_SPY ---
        m4 = ph == PHASE_SPY
        if m4.any():
            # Spy on an unknown slot of the most threatening opponent (lowest estimated sum)
            opp_unk_24 = opp_occ_24 & (opp_k_24 < 0)
            # Score: higher for lower estimated opp sum, -1e6 if empty or already known
            spy_priority = (
                -opp_est_sums[:, 1:].unsqueeze(-1).expand(B, 4, MAX_HAND_SIZE).reshape(B, 24)
            )
            spy_priority = torch.where(opp_unk_24, spy_priority, torch.full_like(spy_priority, -1e6))
            has_opp_unk = opp_unk_24.any(dim=-1)
            best_spy = spy_priority.argmax(dim=-1)
            a4 = torch.where(
                has_opp_unk,
                ACT_OPP_SLOT_BASE + best_spy,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m4, a4, actions)

        # --- PHASE_SWAP_OWN ---
        m5 = ph == PHASE_SWAP_OWN
        if m5.any():
            # Swap if net expected gain >= 2.0 (or >= 1.0 if Cabo already called!)
            swap_thresh = torch.where(
                env.cabo_caller >= 0,
                torch.full_like(best_swap_gain, 0.8),
                torch.full_like(best_swap_gain, 2.0),
            )
            do_swap = best_swap_gain >= swap_thresh
            a5 = torch.where(
                do_swap,
                ACT_OWN_SLOT_BASE + best_single_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m5, a5, actions)

        # --- PHASE_SWAP_OPP ---
        m6 = ph == PHASE_SWAP_OPP
        if m6.any():
            actions = torch.where(m6, ACT_OPP_SLOT_BASE + best_opp_swap_idx, actions)

        # Final legality safeguard
        illegal = ~mask[ar, actions]
        if illegal.any():
            actions = torch.where(illegal, mask.long().argmax(dim=-1), actions)
        return actions


class PairInfoBot(BaseBot):
    """User-designed 5-rule Cabo strategy (v5 upgraded, GPU-vectorized, strictly legal partial info):

    1. Info-first: Prioritize Peeking (7-8) and clearing dark cards while dumping guaranteed high cards first.
    2. Smart Pair-hunter: Form pairs via deck/safe-discard draws without inflating risk, and cash them in
       via 1-step atomic stacking (only when non-worsening: best_dup_sum >= incoming) to shrink hand size.
    3. Bayesian Score-Minimizer & Match-Aware Cabo: Uses 100% legal public slot signals (slot_last_changed,
       kept slots 0/1, public/spied cards) for accurate Swap/Spy targeting and 100-pt match-aware Cabo calls.
    4. Anti-Cabo disruption: When another player calls Cabo, prioritize Swap (11-12) giving our worst card
       to the Cabo caller without hurting ourselves.
    5. Desperation 100->50 sniping: When someone is likely to reach >=100 this round and we trail the
       match leader with reset still available, steer round_score to exact (100 - my_cum) -> 50!
    """

    name = "pair_info"

    def __init__(
        self,
        unk_info_bonus: float = 0.4,
        peek_bonus: float = 6.2,
        spy_bonus: float = 2.8,
        pair_min_val: float = 2.0,
        pair_max_val_deck: float = 10.0,
        pair_max_val_disc: float = 7.0,
        pair_form_bonus_deck: float = 3.2,
        pair_form_bonus_disc: float = 2.2,
        pair_min_raw_gain_disc: float = 1.5,
        pair_protect_penalty: float = 3.0,
        endgame_deck: float = 11.0,
        stack_shrink_bonus: float = 3.4,
        disc_min_gain: float = 5.5,
        disc_max_val: float = 3.0,
        feed_penalty: float = 0.8,
        cabo_sure_sum: float = 5.0,
        cabo_mid_sum: float = 7.5,
        cabo_lead_margin: float = 4.0,
        swap_min_gain: float = 0.0,
        blind_swap_info_cost: float = 1.0,
        swap_opp_mult: float = 1.55,
        opp_changed_est: float = 3.4,
        opp_kept01_est: float = 3.5,
        anti_cabo_bonus: float = 5.5,
        anti_cabo_caller_est: float = 1.8,
        snipe_trigger_max_cum: float = 82.0,
        snipe_trail_gap: float = 6.0,
        snipe_max_need: float = 36.0,
        match_aware_cabo: bool = True,
        enable_anti_cabo: bool = True,
        enable_snipe_100: bool = True,
        enable_bloat_snipe: bool = False,
    ):
        self.unk_info_bonus = unk_info_bonus
        self.peek_bonus = peek_bonus
        self.spy_bonus = spy_bonus
        self.pair_min_val = pair_min_val
        self.pair_max_val_deck = pair_max_val_deck
        self.pair_max_val_disc = pair_max_val_disc
        self.pair_form_bonus_deck = pair_form_bonus_deck
        self.pair_form_bonus_disc = pair_form_bonus_disc
        self.pair_min_raw_gain_disc = pair_min_raw_gain_disc
        self.pair_protect_penalty = pair_protect_penalty
        self.endgame_deck = endgame_deck
        self.stack_shrink_bonus = stack_shrink_bonus
        self.disc_min_gain = disc_min_gain
        self.disc_max_val = disc_max_val
        self.feed_penalty = feed_penalty
        self.cabo_sure_sum = cabo_sure_sum
        self.cabo_mid_sum = cabo_mid_sum
        self.cabo_lead_margin = cabo_lead_margin
        self.swap_min_gain = swap_min_gain
        self.blind_swap_info_cost = blind_swap_info_cost
        self.swap_opp_mult = swap_opp_mult
        self.opp_changed_est = opp_changed_est
        self.opp_kept01_est = opp_kept01_est
        self.anti_cabo_bonus = anti_cabo_bonus
        self.anti_cabo_caller_est = anti_cabo_caller_est
        self.snipe_trigger_max_cum = snipe_trigger_max_cum
        self.snipe_trail_gap = snipe_trail_gap
        self.snipe_max_need = snipe_max_need
        self.match_aware_cabo = match_aware_cabo
        self.enable_anti_cabo = enable_anti_cabo
        self.enable_snipe_100 = enable_snipe_100
        self.enable_bloat_snipe = enable_bloat_snipe
        self.enable_high_pair_snatch = False
        self.high_pair_min_val = 6.0
        self.high_pair_min_deck = 6.0

    @torch.no_grad()
    def act(self, env: CaboVecEnv, mask: torch.Tensor, env_mask: torch.Tensor | None = None) -> torch.Tensor:
        B = env.num_envs
        device = env.device
        p = env.current_player
        ph = env.phase
        ar = env.arange_B

        actions = mask.long().argmax(dim=-1)

        # Exact legal card counting -> expected unseen card value
        unseen = env.get_unseen_counts(p).float()
        u_tot = unseen.sum(dim=-1, keepdim=True)
        probs = torch.where(u_tot > 0, unseen / u_tot.clamp(min=1.0), torch.zeros_like(unseen))
        e_val = (probs * env.card_vals_f.unsqueeze(0)).sum(dim=-1)
        e_val = torch.where(u_tot.squeeze(-1) > 0, e_val, torch.full_like(e_val, 6.5))  # [B]

        # Own hand info
        own_occ = env.hands[ar, p] >= 0  # [B, 6]
        own_known = env.known[ar, p, p]  # [B, 6]
        own_is_known = own_occ & (own_known >= 0)
        own_unknown = own_occ & (~own_is_known)
        hand_size = own_occ.sum(dim=-1)
        unk_cnt = own_unknown.sum(dim=-1)

        deck_rem = (52 - env.deck_ptr).float()
        cabo_active = env.cabo_caller >= 0
        in_endgame = cabo_active | (deck_rem <= self.endgame_deck) | (hand_size <= 2)

        # Known counts per rank 0..13 -> [B, 14]
        own_rank_counts = torch.zeros((B, NUM_CARD_VALUES), dtype=torch.long, device=device)
        own_rank_counts.scatter_add_(1, own_known.clamp(min=0), own_is_known.long())

        # Best existing known duplicate (count >= 2) maximizing k * v
        vals_t = env.card_vals_f.unsqueeze(0)
        dup_mask = own_rank_counts >= 2
        dup_total_val = torch.where(
            dup_mask, own_rank_counts.float() * vals_t, torch.full_like(own_rank_counts, -100.0, dtype=torch.float32)
        )
        best_dup_sum, best_dup_rank = dup_total_val.max(dim=-1)
        has_dup = best_dup_sum > -50.0
        has_useful_dup = has_dup & (best_dup_sum >= 6.0)

        # Protect existing pair members (value >= pair_min_val) outside endgame
        slot_rank_cnt = own_rank_counts.gather(1, own_known.clamp(min=0))
        slot_in_pair = own_is_known & (slot_rank_cnt >= 2) & (own_known.float() >= self.pair_min_val)

        info_bonus_eff = torch.where(in_endgame, torch.zeros_like(e_val), torch.full_like(e_val, self.unk_info_bonus))
        prot_pen_eff = torch.where(in_endgame, torch.zeros_like(e_val), torch.full_like(e_val, self.pair_protect_penalty))

        # Dynamic hand-shrink bonus for atomic stacking: 0 in endgame/Cabo, scales with remaining turns
        shrink_eff = torch.where(
            cabo_active | (deck_rem <= 6.0),
            torch.zeros_like(e_val),
            torch.full_like(e_val, self.stack_shrink_bonus) * (deck_rem / 28.0).clamp(0.25, 1.0),
        )

        # Raw score value of each own slot
        raw_slot_val = torch.where(own_is_known, own_known.float(), e_val.unsqueeze(1).expand(B, MAX_HAND_SIZE))
        raw_slot_val = torch.where(own_occ, raw_slot_val, torch.full_like(raw_slot_val, -100.0))

        # Replacement priority per slot
        feed_pen_slot = torch.where(
            own_is_known & (own_known <= 3),
            (4.0 - own_known.float()) * (self.feed_penalty * 0.35),
            torch.zeros_like(raw_slot_val),
        )
        rep_val = torch.where(
            own_is_known,
            own_known.float()
            - feed_pen_slot
            - torch.where(slot_in_pair, prot_pen_eff.unsqueeze(1), torch.zeros_like(raw_slot_val)),
            e_val.unsqueeze(1).expand(B, MAX_HAND_SIZE) + info_bonus_eff.unsqueeze(1),
        )
        rep_val = torch.where(own_occ, rep_val, torch.full_like(rep_val, -100.0))

        def best_replace_for_card(
            inc_card_long: torch.Tensor, from_discard: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            inc_f = inc_card_long.float()
            inc_valid = (inc_card_long >= 0) & (inc_card_long < NUM_CARD_VALUES)
            inc_cnt = own_rank_counts.gather(1, inc_card_long.clamp(0, NUM_CARD_VALUES - 1).unsqueeze(1)).squeeze(1)
            p_max = self.pair_max_val_disc if from_discard else self.pair_max_val_deck
            p_bonus = self.pair_form_bonus_disc if from_discard else self.pair_form_bonus_deck
            can_form_pair = (
                (~in_endgame)
                & inc_valid
                & (inc_cnt >= 1)
                & (inc_f >= self.pair_min_val)
                & (inc_f <= p_max)
                & (hand_size >= 3 if from_discard else hand_size >= 2)
            )
            same_as_inc = own_is_known & (own_known == inc_card_long.unsqueeze(1))
            non_same_occ = own_occ & (~same_as_inc)
            pair_rep_val = torch.where(non_same_occ, rep_val, torch.full_like(rep_val, -100.0))
            best_pr_val, best_pr_slot = pair_rep_val.max(dim=-1)
            best_pr_raw = raw_slot_val[ar, best_pr_slot]
            min_raw = self.pair_min_raw_gain_disc if from_discard else -0.5
            can_form_pair = can_form_pair & (best_pr_val > -50.0) & ((best_pr_raw - inc_f) >= min_raw)

            norm_val, norm_slot = rep_val.max(dim=-1)
            pair_ev_gain = (best_pr_val - inc_f) + p_bonus
            norm_ev_gain = norm_val - inc_f

            # High-Card Pair-Snatch (for ComboSharkBot): forming [X, X] with X >= 6 deletes 2*X next turn!
            if self.enable_high_pair_snatch:
                high_pair_ok = (
                    (~cabo_active)
                    & (deck_rem >= self.high_pair_min_deck)
                    & inc_valid
                    & (inc_cnt >= 1)
                    & (inc_f >= self.high_pair_min_val)
                    & (hand_size >= 3)
                    & (best_pr_val > -50.0)
                    & (~has_useful_dup)
                )
                # True 2-turn net score reduction: (inc_f + best_pr_raw) - e_val + shrink, discounted for 1-turn delay
                hp_gain = 0.72 * (inc_f + best_pr_raw - e_val) + shrink_eff * 0.5 - (1.8 if from_discard else 0.0)
                can_form_pair = can_form_pair | (high_pair_ok & (hp_gain >= 5.0))
                pair_ev_gain = torch.where(high_pair_ok, torch.maximum(pair_ev_gain, hp_gain), pair_ev_gain)

            use_pair_slot = can_form_pair & (pair_ev_gain >= norm_ev_gain)
            chosen_slot = torch.where(use_pair_slot, best_pr_slot, norm_slot)
            chosen_gain = torch.where(use_pair_slot, pair_ev_gain, norm_ev_gain)
            return chosen_gain, chosen_slot, use_pair_slot

        # === BAYESIAN LEGAL OPPONENT SLOT ESTIMATION ===
        # Uses ONLY 100% legal public observations: known/spied/public slots, slot_last_changed > 0,
        # and untouched initial peeked slots 0 & 1!
        rel_players = (p.unsqueeze(1) + env.player_arange.unsqueeze(0)) % NUM_PLAYERS
        b_exp = ar.unsqueeze(1)
        rel_occ = env.hands[b_exp, rel_players] >= 0
        known_p = env.known[ar, p]
        rel_known = known_p[b_exp, rel_players]
        rel_k_mask = rel_occ & (rel_known >= 0)
        rel_chg = env.slot_last_changed[b_exp, rel_players] > 0

        turn_frac = (env.turn_count.float() / 10.0).clamp(0.0, 1.0).view(B, 1, 1)
        is_slot_01 = torch.zeros((1, 1, MAX_HAND_SIZE), dtype=torch.bool, device=device)
        is_slot_01[:, :, :2] = True
        e_exp = e_val.view(B, 1, 1).expand(B, NUM_PLAYERS, MAX_HAND_SIZE)
        kept01_est = e_exp * (1.0 - turn_frac) + self.opp_kept01_est * turn_frac

        bayesian_unk = torch.where(
            rel_chg,
            torch.full_like(e_exp, self.opp_changed_est),
            torch.where(is_slot_01, kept01_est, e_exp),
        )
        rel_slot_est = torch.where(rel_k_mask, rel_known.float(), bayesian_unk)
        rel_slot_est = torch.where(rel_occ, rel_slot_est, torch.zeros_like(rel_slot_est))

        late_tight = ((env.turn_count.float() - 12.0).clamp(min=0.0) * 0.12).unsqueeze(1)
        opp_est_sums = (rel_slot_est.sum(dim=-1) - late_tight).clamp(min=2.0)
        my_est_sum = torch.where(own_occ, raw_slot_val, torch.zeros_like(raw_slot_val)).sum(dim=-1)
        min_opp_est = opp_est_sums[:, 1:].min(dim=-1).values

        # Opponent 24 slots
        opp_occ_24 = rel_occ[:, 1:, :].reshape(B, 24)
        opp_k_24 = rel_known[:, 1:, :].reshape(B, 24)
        opp_k_mask_24 = opp_occ_24 & (opp_k_24 >= 0)

        # Rule 4 (Anti-Cabo Disruption)
        opp_is_caller_4 = (env.cabo_caller.unsqueeze(1) == rel_players[:, 1:]) & cabo_active.unsqueeze(1)
        opp_is_caller_24 = opp_is_caller_4.unsqueeze(-1).expand(B, 4, MAX_HAND_SIZE).reshape(B, 24)
        any_opp_caller = opp_is_caller_4.any(dim=-1) & self.enable_anti_cabo

        base_opp_est_24 = rel_slot_est[:, 1:, :].reshape(B, 24)
        opp_slot_est = torch.where(
            (~opp_k_mask_24) & opp_is_caller_24 & self.enable_anti_cabo,
            torch.full_like(base_opp_est_24, self.anti_cabo_caller_est),
            base_opp_est_24,
        )

        # Match-score & round-leader threat targeting
        rel_cum = env.cum_scores[b_exp, rel_players].float()  # [B, 5]
        my_cum = rel_cum[:, 0]
        min_opp_cum = rel_cum[:, 1:].min(dim=-1).values
        min_cum = rel_cum.min(dim=-1).values
        max_cum = rel_cum.max(dim=-1).values

        match_urgency = ((max_cum - 50.0) / 50.0).clamp(0.0, 1.0).unsqueeze(1)
        opp_threat_bonus = (
            (opp_est_sums[:, 1:].mean(dim=-1, keepdim=True) - opp_est_sums[:, 1:]).clamp(-10.0, 10.0) * 0.14
            + (rel_cum[:, 1:].mean(dim=-1, keepdim=True) - rel_cum[:, 1:]).clamp(-35.0, 35.0)
            * (0.025 + 0.05 * match_urgency)
        ).unsqueeze(-1).expand(B, 4, MAX_HAND_SIZE).reshape(B, 24)

        caller_target_bonus = torch.where(
            opp_is_caller_24 & self.enable_anti_cabo,
            torch.full_like(opp_slot_est, self.anti_cabo_bonus),
            torch.zeros_like(opp_slot_est),
        )
        known_target_bonus = torch.where(
            opp_k_mask_24, torch.full_like(opp_slot_est, 0.5), torch.zeros_like(opp_slot_est)
        )
        opp_swap_cost = torch.where(
            opp_occ_24,
            opp_slot_est - opp_threat_bonus - caller_target_bonus - known_target_bonus,
            torch.full_like(opp_slot_est, 100.0),
        )
        _, best_opp_swap_idx = opp_swap_cost.min(dim=-1)
        best_opp_raw_est = opp_slot_est[ar, best_opp_swap_idx]
        target_is_caller = opp_is_caller_24[ar, best_opp_swap_idx]
        target_is_known = opp_k_mask_24[ar, best_opp_swap_idx]

        # Swap own card selection: prefer sending unknown card when swapping into unknown opp slot (no info loss!)
        own_swap_info_adj = torch.where(
            own_unknown & (~target_is_known.unsqueeze(1)),
            torch.full_like(raw_slot_val, self.blind_swap_info_cost),
            torch.zeros_like(raw_slot_val),
        )
        swap_own_cand_val = torch.where(
            (in_endgame | any_opp_caller).unsqueeze(1),
            raw_slot_val + own_swap_info_adj * 0.5,
            torch.where(
                own_occ,
                raw_slot_val
                + own_swap_info_adj
                - torch.where(slot_in_pair, prot_pen_eff.unsqueeze(1) * 0.4, torch.zeros_like(raw_slot_val)),
                torch.full_like(raw_slot_val, -100.0),
            ),
        )
        _, best_swap_own_slot = swap_own_cand_val.max(dim=-1)
        best_swap_own_raw = raw_slot_val[ar, best_swap_own_slot]
        best_swap_own_is_known = own_is_known[ar, best_swap_own_slot]
        best_swap_gain = best_swap_own_raw - best_opp_raw_est
        info_loss = torch.where(
            best_swap_own_is_known & (~target_is_known) & (unk_cnt == 0),
            torch.full_like(best_swap_gain, self.blind_swap_info_cost),
            torch.zeros_like(best_swap_gain),
        )
        eff_swap_gain = best_swap_gain - info_loss
        swap_disrupt_val = torch.where(
            target_is_caller & (best_swap_gain >= -0.5) & self.enable_anti_cabo,
            best_swap_gain.clamp(min=0.0) * self.swap_opp_mult + self.anti_cabo_bonus,
            eff_swap_gain.clamp(min=0.0) * self.swap_opp_mult,
        )

        # Rule 5 (Desperation Exact 100->50 Sniping)
        rst_avail_me = ~env.reset_used[ar, p]
        need_100 = 100.0 - my_cum
        snipe_mode = (
            self.enable_snipe_100
            & rst_avail_me
            & (max_cum >= self.snipe_trigger_max_cum)
            & (my_cum >= min_cum + self.snipe_trail_gap)
            & (need_100 >= 4.0)
            & (need_100 <= self.snipe_max_need)
        )
        snipe_dist_now = (my_est_sum - need_100).abs()
        snipe_exact_now = snipe_mode & (unk_cnt == 0) & (snipe_dist_now < 0.5)

        # --- PHASE_TURN_START ---
        m0 = ph == PHASE_TURN_START
        if m0.any():
            has_dtop = env.discard_len > 0
            dtop_long = torch.where(
                has_dtop,
                env.discard_stack[ar, (env.discard_len - 1).clamp(min=0)],
                torch.full((B,), -1, device=device, dtype=torch.long),
            )
            dtop = torch.where(has_dtop, dtop_long.float(), torch.full((B,), 99.0, device=device))

            # Match-aware calibrated Cabo call
            can_cabo = mask[:, ACT_CABO]
            early_bonus = torch.where(env.turn_count.float() <= 15.0, torch.full_like(e_val, 2.0), torch.zeros_like(e_val))
            match_cabo_shift = torch.zeros_like(e_val)
            if self.match_aware_cabo:
                likely_final = max_cum >= 84.0
                safe_lead = likely_final & (my_cum <= min_opp_cum - 5.0)
                desp_trail = likely_final & (my_cum >= min_opp_cum + 3.0) & (my_cum <= min_opp_cum + 16.0)
                match_cabo_shift = torch.where(safe_lead, torch.full_like(e_val, -2.0), match_cabo_shift)
                match_cabo_shift = torch.where(desp_trail, torch.full_like(e_val, 1.8), match_cabo_shift)

            sure_thr = (self.cabo_sure_sum + match_cabo_shift).clamp(min=2.0)
            mid_thr = (self.cabo_mid_sum + early_bonus + match_cabo_shift).clamp(min=4.0)
            lead_m = (self.cabo_lead_margin - 0.5 * match_cabo_shift).clamp(min=2.0)

            want_cabo = can_cabo & (unk_cnt == 0) & (~has_useful_dup) & (~snipe_mode) & (
                (my_est_sum <= sure_thr)
                | ((my_est_sum <= mid_thr) & (my_est_sum <= min_opp_est - lead_m))
                | ((deck_rem <= 7.0) & (my_est_sum <= mid_thr + 1.5) & (my_est_sum <= min_opp_est - 2.0))
            )

            # Disciplined discard draw (immediate stack cash-in, elite low card, or non-risky pair form)
            can_stack_now = has_dup & (best_dup_sum >= dtop)
            stack_gain = torch.where(
                can_stack_now, best_dup_sum - dtop + shrink_eff, torch.full_like(dtop, -100.0)
            )
            swap_gain_d, _, forms_pair_d = best_replace_for_card(dtop_long, from_discard=True)

            want_disc = mask[:, ACT_DRAW_DISCARD] & (
                (can_stack_now & ((best_dup_sum - dtop) >= 5.0))
                | (can_stack_now & (stack_gain >= 6.5) & (dtop <= 5.0))
                | ((dtop <= self.disc_max_val) & (swap_gain_d >= self.disc_min_gain))
                | (forms_pair_d & (swap_gain_d >= self.disc_min_gain) & (dtop <= self.pair_max_val_disc))
                | (
                    self.enable_high_pair_snatch
                    & forms_pair_d
                    & (dtop >= self.high_pair_min_val)
                    & (swap_gain_d >= 5.0)
                    & (~cabo_active)
                    & (deck_rem >= self.high_pair_min_deck)
                )
                | (cabo_active & (torch.maximum(stack_gain, swap_gain_d) >= 2.5))
            )

            # Rule 5 override in PHASE_TURN_START
            if snipe_mode.any():
                new_sum_d_slots = my_est_sum.unsqueeze(1) - raw_slot_val + dtop.unsqueeze(1)
                dist_d_slots = torch.where(
                    own_occ, (new_sum_d_slots - need_100.unsqueeze(1)).abs(), torch.full_like(raw_slot_val, 1e6)
                )
                best_d_snipe_dist = dist_d_slots.min(dim=-1).values
                stack_d_dist = torch.where(
                    has_dup,
                    ((my_est_sum - best_dup_sum + dtop) - need_100).abs(),
                    torch.full_like(dtop, 1e6),
                )
                best_d_snipe_dist = torch.minimum(best_d_snipe_dist, stack_d_dist)
                if self.enable_bloat_snipe:
                    can_bloat2_later = (hand_size >= 2) & (hand_size < MAX_HAND_SIZE)
                    bloat2_d_dist = torch.where(
                        can_bloat2_later,
                        ((my_est_sum + dtop) - need_100).abs() + 0.5,
                        torch.full_like(dtop, 1e6),
                    )
                    best_d_snipe_dist = torch.minimum(best_d_snipe_dist, bloat2_d_dist)
                snipe_wants_disc = (
                    mask[:, ACT_DRAW_DISCARD]
                    & (~snipe_exact_now)
                    & (
                        ((unk_cnt == 0) & (best_d_snipe_dist < 0.6))
                        | (best_d_snipe_dist <= snipe_dist_now - 3.0)
                    )
                )
                want_disc = torch.where(snipe_mode, snipe_wants_disc, want_disc)
                # Intentional Failed-Cabo (+10 penalty!) to land on exact 100->50!
                if self.enable_bloat_snipe:
                    want_fail_cabo = (
                        snipe_mode
                        & can_cabo
                        & (unk_cnt == 0)
                        & ((my_est_sum + 10.0 - need_100).abs() < 0.5)
                        & (my_est_sum >= min_opp_est + 2.0)
                    )
                    want_cabo = want_cabo | want_fail_cabo

            a0 = torch.where(
                want_cabo,
                torch.full((B,), ACT_CABO, device=device, dtype=torch.long),
                torch.where(
                    want_disc,
                    torch.full((B,), ACT_DRAW_DISCARD, device=device, dtype=torch.long),
                    torch.full((B,), ACT_DRAW_DECK, device=device, dtype=torch.long),
                ),
            )
            actions = torch.where(m0, a0, actions)

        # --- PHASE_RESOLVE_DRAWN ---
        m1 = ph == PHASE_RESOLVE_DRAWN
        if m1.any():
            dc_long = env.drawn_card
            dc = dc_long.float()
            can_discard = mask[:, ACT_DISCARD_OR_SKIP]

            # 1) Atomic 1-step stack of existing known pair (only when non-worsening: best_dup_sum >= dc!)
            is_best_dup_slot = own_is_known & (own_known == best_dup_rank.unsqueeze(1))
            best_dup_first_slot = (is_best_dup_slot.long() * env.slot_rev_weights.unsqueeze(0)).argmax(dim=-1)
            atomic_stack_act = ACT_STACK_SLOT_BASE + best_dup_first_slot
            can_atomic_stack = mask[ar, atomic_stack_act] & has_dup
            can_multi_raw = can_atomic_stack | (mask[:, ACT_MULTI_MATCH] & has_dup)
            can_multi = can_multi_raw & (best_dup_sum >= dc)
            stack_gain = torch.where(
                can_multi, best_dup_sum - dc + shrink_eff, torch.full_like(dc, -1e6)
            )

            # 2) Single swap (secret pair formation from deck or discard pair-snatch + score minimization)
            single_gain_dk, single_slot_dk, _ = best_replace_for_card(dc_long, from_discard=False)
            single_gain_dc, single_slot_dc, _ = best_replace_for_card(dc_long, from_discard=True)
            single_gain = torch.where(env.drawn_from_discard, single_gain_dc, single_gain_dk)
            single_slot = torch.where(env.drawn_from_discard, single_slot_dc, single_slot_dk)

            # 3) Discard drawn card (+ Peek/Spy + Bayesian Swap / Anti-Cabo disruption)
            is_peek = (dc_long == 7) | (dc_long == 8)
            is_spy = (dc_long == 9) | (dc_long == 10)
            is_swap = (dc_long == 11) | (dc_long == 12)
            power_val = torch.zeros((B,), dtype=torch.float32, device=device)
            power_val = torch.where(is_peek & (unk_cnt > 0), torch.full_like(power_val, self.peek_bonus), power_val)
            power_val = torch.where(is_spy & (~cabo_active), torch.full_like(power_val, self.spy_bonus), power_val)
            power_val = torch.where(is_swap, swap_disrupt_val, power_val)
            discard_val = torch.where(can_discard, power_val, torch.full_like(power_val, -1e6))

            use_multi = can_multi & (stack_gain >= single_gain) & (stack_gain >= discard_val)
            use_single = (~use_multi) & ((single_gain >= discard_val) | (~can_discard))
            multi_act = torch.where(
                can_atomic_stack,
                atomic_stack_act,
                torch.full((B,), ACT_MULTI_MATCH, device=device, dtype=torch.long),
            )

            a1 = torch.where(
                use_multi,
                multi_act,
                torch.where(
                    use_single,
                    ACT_OWN_SLOT_BASE + single_slot,
                    torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
                ),
            )

            # Rule 5 override in PHASE_RESOLVE_DRAWN
            if snipe_mode.any():
                new_sum_slots = my_est_sum.unsqueeze(1) - raw_slot_val + dc.unsqueeze(1)
                slot_snipe_score = -(new_sum_slots - need_100.unsqueeze(1)).abs()
                slot_snipe_score = slot_snipe_score + torch.where(
                    own_unknown, torch.full_like(slot_snipe_score, 1.5), torch.zeros_like(slot_snipe_score)
                )
                slot_snipe_score = torch.where(own_occ, slot_snipe_score, torch.full_like(slot_snipe_score, -1e6))
                best_snipe_s_val, best_snipe_s_idx = slot_snipe_score.max(dim=-1)

                stack_snipe_score = torch.where(
                    can_multi_raw,
                    -((my_est_sum - best_dup_sum + dc) - need_100).abs(),
                    torch.full_like(dc, -1e6),
                )
                disc_snipe_score = torch.where(
                    can_discard,
                    -snipe_dist_now + torch.where(is_peek & (unk_cnt > 0), torch.full_like(dc, 3.0), torch.zeros_like(dc)),
                    torch.full_like(dc, -1e6),
                )
                disc_snipe_score = torch.where(
                    snipe_exact_now & can_discard, torch.full_like(dc, 100.0), disc_snipe_score
                )

                snipe_use_multi = can_multi_raw & (stack_snipe_score >= best_snipe_s_val) & (stack_snipe_score >= disc_snipe_score)
                snipe_use_single = (~snipe_use_multi) & ((best_snipe_s_val >= disc_snipe_score) | (~can_discard))
                a1_snipe = torch.where(
                    snipe_use_multi,
                    multi_act,
                    torch.where(
                        snipe_use_single,
                        ACT_OWN_SLOT_BASE + best_snipe_s_idx,
                        torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
                    ),
                )
                if self.enable_bloat_snipe:
                    best_base_snipe = torch.maximum(
                        torch.maximum(best_snipe_s_val, stack_snipe_score),
                        disc_snipe_score,
                    )
                    b2_score = torch.where(
                        mask[:, ACT_BLOAT_2],
                        -((my_est_sum + dc) - need_100).abs() - 0.6,
                        torch.full_like(dc, -1e6),
                    )
                    b3_score = torch.where(
                        mask[:, ACT_BLOAT_3],
                        -((my_est_sum + dc + e_val) - need_100).abs() - 1.2 + torch.where(unk_cnt > 0, torch.full_like(dc, 1.0), torch.zeros_like(dc)),
                        torch.full_like(dc, -1e6),
                    )
                    use_b3 = mask[:, ACT_BLOAT_3] & (b3_score > best_base_snipe) & (b3_score >= b2_score)
                    use_b2 = mask[:, ACT_BLOAT_2] & (~use_b3) & (b2_score > best_base_snipe)
                    a1_snipe = torch.where(
                        use_b3,
                        torch.full((B,), ACT_BLOAT_3, device=device, dtype=torch.long),
                        torch.where(
                            use_b2,
                            torch.full((B,), ACT_BLOAT_2, device=device, dtype=torch.long),
                            a1_snipe,
                        ),
                    )
                a1 = torch.where(snipe_mode, a1_snipe, a1)

            actions = torch.where(m1, a1, actions)

        # --- PHASE_MULTI_SELECT (fallback if blind multi-select enabled) ---
        m2 = ph == PHASE_MULTI_SELECT
        if m2.any():
            target_slots = own_is_known & (own_known == best_dup_rank.unsqueeze(1)) & (~env.multi_selected)
            can_add = target_slots & mask[:, ACT_OWN_SLOT_BASE : ACT_OWN_SLOT_BASE + MAX_HAND_SIZE]
            has_more = can_add.any(dim=-1)
            next_slot = can_add.long().argmax(dim=-1)
            a2 = torch.where(
                has_more,
                ACT_OWN_SLOT_BASE + next_slot,
                torch.where(
                    mask[:, ACT_MULTI_MATCH],
                    torch.full((B,), ACT_MULTI_MATCH, device=device, dtype=torch.long),
                    mask.long().argmax(dim=-1),
                ),
            )
            actions = torch.where(m2, a2, actions)

        # --- PHASE_PEEK ---
        m3 = ph == PHASE_PEEK
        if m3.any():
            has_unk = own_unknown.any(dim=-1)
            unk_slot = own_unknown.long().argmax(dim=-1)
            a3 = torch.where(
                has_unk,
                ACT_OWN_SLOT_BASE + unk_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m3, a3, actions)

        # --- PHASE_SPY ---
        m4 = ph == PHASE_SPY
        if m4.any():
            opp_unk_24 = opp_occ_24 & (opp_k_24 < 0)
            spy_priority = -opp_slot_est + opp_threat_bonus
            spy_priority = torch.where(opp_unk_24, spy_priority, torch.full_like(spy_priority, -1e6))
            has_opp_unk = opp_unk_24.any(dim=-1)
            best_spy = spy_priority.argmax(dim=-1)
            a4 = torch.where(
                has_opp_unk,
                ACT_OPP_SLOT_BASE + best_spy,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m4, a4, actions)

        # --- PHASE_SWAP_OWN ---
        m5 = ph == PHASE_SWAP_OWN
        if m5.any():
            swap_thresh = torch.where(
                target_is_caller & self.enable_anti_cabo,
                torch.full_like(eff_swap_gain, -0.5),
                torch.where(
                    cabo_active,
                    torch.full_like(eff_swap_gain, -0.2),
                    torch.full_like(eff_swap_gain, self.swap_min_gain),
                ),
            )
            base_do_swap = torch.where(
                target_is_caller & self.enable_anti_cabo,
                best_swap_gain >= -0.5,
                eff_swap_gain >= swap_thresh,
            )
            do_swap = base_do_swap & (~snipe_exact_now) & (~(snipe_mode & (snipe_dist_now <= 4.0)))
            a5 = torch.where(
                do_swap,
                ACT_OWN_SLOT_BASE + best_swap_own_slot,
                torch.full((B,), ACT_DISCARD_OR_SKIP, device=device, dtype=torch.long),
            )
            actions = torch.where(m5, a5, actions)

        # --- PHASE_SWAP_OPP ---
        m6 = ph == PHASE_SWAP_OPP
        if m6.any():
            actions = torch.where(m6, ACT_OPP_SLOT_BASE + best_opp_swap_idx, actions)

        illegal = ~mask[ar, actions]
        if illegal.any():
            actions = torch.where(illegal, mask.long().argmax(dim=-1), actions)
        return actions


# --- Derived Diverse Strong Benchmark Archetypes (all built on v5 strong base engine!) ---


class PureCardBot(PairInfoBot):
    """Pure low-penalty card-play grandmaster (NO 100->50 sniping): beats 4x RL_AI(v1) & 4x Heuristic purely on card skill!"""

    name = "pure_card"

    def __init__(self):
        super().__init__(enable_snipe_100=False)


class SnipeHunterBot(PairInfoBot):
    """Aggressive 100->50 reset hunter: uses intentional bloat (+1/+2 cards) & failed-Cabo (+10) to hit exact 100!"""

    name = "snipe_hunter"

    def __init__(self):
        super().__init__(
            cabo_sure_sum=4.5,
            cabo_mid_sum=7.0,
            snipe_trigger_max_cum=76.0,
            snipe_trail_gap=2.0,
            snipe_max_need=48.0,
            enable_bloat_snipe=True,
        )


class RushCaboBot(PairInfoBot):
    """Fast tempo & aggressive early Cabo rusher: punishes pair-hoarders & snipers by closing rounds early."""

    name = "rush_cabo"

    def __init__(self):
        super().__init__(
            unk_info_bonus=0.8,
            peek_bonus=6.8,
            pair_max_val_disc=5.0,
            pair_form_bonus_deck=2.0,
            endgame_deck=14.0,
            cabo_sure_sum=6.0,
            cabo_mid_sum=8.5,
            cabo_lead_margin=3.0,
            snipe_trigger_max_cum=85.0,
            snipe_trail_gap=8.0,
        )


class PairSharkBot(PairInfoBot):
    """Deep pair/triple hunter: aggressively builds & stacks pairs up to 11 to shrink hand to 1-2 cards."""

    name = "pair_shark"

    def __init__(self):
        super().__init__(
            pair_max_val_deck=11.0,
            pair_max_val_disc=8.0,
            pair_form_bonus_deck=4.5,
            pair_form_bonus_disc=3.2,
            pair_min_raw_gain_disc=0.5,
            pair_protect_penalty=4.2,
            stack_shrink_bonus=4.5,
            endgame_deck=9.0,
            cabo_sure_sum=4.5,
            cabo_mid_sum=7.0,
        )


class DisruptorBot(PairInfoBot):
    """Swap/Spy & anti-Cabo specialist: aggressively hammers match leaders & Cabo callers."""

    name = "disruptor"

    def __init__(self):
        super().__init__(
            spy_bonus=3.6,
            feed_penalty=2.0,
            swap_min_gain=-0.3,
            blind_swap_info_cost=0.6,
            swap_opp_mult=1.8,
            anti_cabo_bonus=7.5,
            anti_cabo_caller_est=1.5,
            cabo_sure_sum=4.8,
            cabo_mid_sum=7.2,
            snipe_trigger_max_cum=80.0,
            snipe_trail_gap=5.0,
        )


class SafeCaboBot(PairInfoBot):
    """Ultra-safe low-penalty grinder: minimal +10 Cabo risk + sharp 100->50 endgame defense."""

    name = "safe_cabo"

    def __init__(self):
        super().__init__(
            disc_min_gain=5.0,
            feed_penalty=1.4,
            cabo_sure_sum=3.5,
            cabo_mid_sum=6.2,
            cabo_lead_margin=5.0,
            anti_cabo_bonus=5.5,
            snipe_trigger_max_cum=84.0,
            snipe_trail_gap=6.0,
        )


class ComboSharkBot(PairInfoBot):
    """Apex pair-snatch bot: actively snatches high matching cards (6..13) from discard/deck into a
    non-matching slot to form [X, X] and atomically delete 2*X + shrink hand on the very next turn!"""

    name = "combo_shark"

    def __init__(self):
        super().__init__(
            pair_max_val_deck=13.0,
            pair_max_val_disc=13.0,
            pair_protect_penalty=4.8,
            stack_shrink_bonus=4.0,
            endgame_deck=8.0,
            cabo_sure_sum=4.8,
            cabo_mid_sum=7.5,
            snipe_trigger_max_cum=80.0,
            snipe_trail_gap=4.0,
        )
        self.enable_high_pair_snatch = True
        self.high_pair_min_val = 6.0
        self.high_pair_min_deck = 6.0


def make_benchmark_suite() -> dict[str, BaseBot]:
    """Return the complete diverse 9-bot benchmark suite for 100-pt 5-player Cabo."""
    return {
        "pair_info": PairInfoBot(),
        "combo_shark": ComboSharkBot(),
        "pure_card": PureCardBot(),
        "snipe_hunter": SnipeHunterBot(),
        "rush_cabo": RushCaboBot(),
        "pair_shark": PairSharkBot(),
        "disruptor": DisruptorBot(),
        "safe_cabo": SafeCaboBot(),
        "heuristic": HeuristicBot(),
    }
