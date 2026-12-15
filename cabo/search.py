"""Inference-time Multi-Step Belief-Sampled Rollout / ISMCTS for 5-Player 100-Point Cabo.

Key design (strictly legal partial information, zero opponent-knowledge leakage):
1. GPU-vectorized consistent world sampling (`K=64..128` worlds in < 1 ms) using the Actor's
   Auxiliary Belief Head constrained by exact 52-card remaining deck counts.
2. Strictly legal opponent knowledge reconstruction (public cards + own initial slots 0/1 +
   publicly observed changed slots; NEVER touches true opponent private `env.known[q]`).
3. Single-stage batched GPU rollout across ALL `M * K` candidate-world branches simultaneously
   (exploiting GPU batch parallelism: `K=96` costs nearly the same latency as `K=16`!).
4. Exact Orbit-Aligned Rollout (`rollout_orbits=1..2`, or full round on Cabo calls):
   - Every branch advances until EITHER the round ends (`vec.done`) OR player `p` completes
     `rollout_orbits` full 5-player orbits and arrives back at `p`'s OWN `PHASE_TURN_START`!
   - This guarantees:
     (a) Every Cabo call plays out ALL 4 opponents' final turns to exact showdown / 100->50!
     (b) Unfinished worlds are evaluated by `CaboOracleCritic` STRICTLY ON-TURN (100% in-distribution)!
5. Stochastic low-temperature opponent modeling (`opponent_temp`) inside rollouts to handle
   unpredictable human & mixed-archetype opponents robustly.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cabo.model import CaboActorBeliefNet, CaboMatchBoundaryCritic, CaboOracleCritic
from cabo.ref_env import CaboRefEnv
from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_CABO,
    ACT_DRAW_DISCARD,
    ACT_MULTI_MATCH,
    ACT_OWN_SLOT_BASE,
    ACT_STACK_SLOT_BASE,
    ACT_STACK_SLOT_END,
    DECK_SIZE,
    EMPTY_SLOT,
    MAX_HAND_SIZE,
    NUM_CARD_VALUES,
    NUM_PLAYERS,
    ORIGIN_DECK_REPLACE,
    ORIGIN_FORCED_OPP_SWAP,
    ORIGIN_INIT_PEEKED,
    PHASE_RESOLVE_DRAWN,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
    UNKNOWN_CARD,
)
from cabo.train import compute_match_rewards, compute_round_rewards
from cabo.vec_env import CaboVecEnv


@torch.inference_mode()
def sample_consistent_worlds_gpu(
    env: CaboRefEnv,
    player: int,
    belief_probs_t: torch.Tensor,
    num_worlds: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-vectorized sampling of `num_worlds` (hands, decks) strictly consistent with `player`'s info set."""
    K = int(num_worlds)
    unseen_base = env.get_unseen_counts(player).astype(np.int64)
    rem_deck_len = DECK_SIZE - env.deck_ptr

    bp_np = belief_probs_t.detach().cpu().numpy()
    unknown_slots: list[tuple[int, int, int, float]] = []
    for rel in range(NUM_PLAYERS):
        ap = (player + rel) % NUM_PLAYERS
        for s in range(MAX_HAND_SIZE):
            if env.hands[ap, s] >= 0 and env.known[player, ap, s] < 0:
                slot_idx = rel * MAX_HAND_SIZE + s
                p_vec = bp_np[slot_idx]
                ent = float(-(p_vec * np.log(np.clip(p_vec, 1e-8, 1.0))).sum())
                unknown_slots.append((slot_idx, ap, s, ent))
    unknown_slots.sort(key=lambda x: x[3])

    sampled_hands = torch.full((K, NUM_PLAYERS, MAX_HAND_SIZE), EMPTY_SLOT, dtype=torch.long, device=device)
    for ap in range(NUM_PLAYERS):
        for s in range(MAX_HAND_SIZE):
            if env.hands[ap, s] >= 0 and env.known[player, ap, s] >= 0:
                sampled_hands[:, ap, s] = int(env.known[player, ap, s])

    rem = torch.from_numpy(unseen_base).to(device=device, dtype=torch.long).unsqueeze(0).expand(K, -1).clone()
    neg_one = torch.full((K, 1), -1, dtype=torch.long, device=device)

    for slot_idx, ap, s, _ in unknown_slots:
        avail = rem > 0
        w = belief_probs_t[slot_idx].unsqueeze(0) * avail.float()
        w_sum = w.sum(dim=-1, keepdim=True)
        w = torch.where(w_sum > 1e-9, w, rem.float().clamp(min=0.0))
        c = torch.multinomial(w, num_samples=1).squeeze(-1)
        sampled_hands[:, ap, s] = c
        rem.scatter_add_(1, c.unsqueeze(1), neg_one)

    sampled_decks = torch.zeros((K, DECK_SIZE), dtype=torch.long, device=device)
    if rem_deck_len > 0:
        rem_cpu = rem.cpu().numpy()
        decks_rem = np.empty((K, rem_deck_len), dtype=np.int64)
        card_ids = np.arange(NUM_CARD_VALUES, dtype=np.int64)
        for k in range(K):
            decks_rem[k] = np.repeat(card_ids, rem_cpu[k])
        decks_rem_t = torch.from_numpy(decks_rem).to(device)
        perm = torch.rand((K, rem_deck_len), device=device).argsort(dim=-1)
        sampled_decks[:, env.deck_ptr :] = decks_rem_t.gather(1, perm)

    return sampled_hands, sampled_decks


@torch.inference_mode()
def sample_consistent_worlds(
    env: CaboRefEnv,
    player: int,
    belief_probs: np.ndarray,
    num_worlds: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible NumPy wrapper for consistent world sampling."""
    h, d = sample_consistent_worlds_gpu(env, player, torch.from_numpy(belief_probs).float(), num_worlds, torch.device("cpu"))
    return h.numpy(), d.numpy()


class BeliefLookaheadAgent:
    """Multi-Step Orbit-Aligned Belief-Sampled Rollout / ISMCTS agent for 5-Player 100-Pt Cabo."""

    def __init__(
        self,
        actor: CaboActorBeliefNet,
        critic: CaboOracleCritic,
        match_critic: CaboMatchBoundaryCritic | None = None,
        device: torch.device | str = "cuda",
        num_worlds: int = 96,
        top_k_actions: int = 6,
        rollout_orbits: int = 1,
        max_plies: int = 24,
        gamma: float = 0.995,
        gamma_round: float = 0.92,
        prior_weight: float = 0.04,
        opponent_temp: float = 0.25,
        self_temp: float = 0.0,
        skip_conf_thresh: float = 0.985,
        use_terminal_endgame: bool = True,
        use_particle_filter: bool = False,
        use_two_step_expansion: bool = True,
        seed: int = 2026,
    ):
        self.actor = actor.eval()
        self.critic = critic.eval()
        self.match_critic = match_critic.eval() if match_critic is not None else None
        self.device = torch.device(device)
        self.num_worlds = int(num_worlds)
        self.top_k_actions = int(top_k_actions)
        self.rollout_orbits = int(rollout_orbits)
        self.max_plies = int(max_plies)
        self.gamma = float(gamma)
        self.gamma_round = float(gamma_round)
        self.prior_weight = float(prior_weight)
        self.opponent_temp = float(opponent_temp)
        self.self_temp = float(self_temp)
        self.skip_conf_thresh = float(skip_conf_thresh)
        self.use_terminal_endgame = bool(use_terminal_endgame)
        self.use_particle_filter = bool(use_particle_filter)
        self.use_two_step_expansion = bool(use_two_step_expansion)
        self.rng = np.random.default_rng(seed)
        self._vec_cache: dict[int, CaboVecEnv] = {}
        self._amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    def _build_candidates(
        self,
        env: CaboRefEnv,
        p: int,
        mask_np: np.ndarray,
        probs: torch.Tensor,
    ) -> tuple[list[int], bool]:
        legal_actions = np.flatnonzero(mask_np)
        sorted_probs, sorted_acts = probs.sort(descending=True)
        top1_prob = float(sorted_probs[0].item())

        cand_set: list[int] = []
        combo_cands: set[int] = set()
        for idx in range(min(self.top_k_actions, len(legal_actions))):
            a = int(sorted_acts[idx].item())
            pr = float(sorted_probs[idx].item())
            if idx < 2 or pr >= 0.012:
                cand_set.append(a)

        force_verify = False
        own_occ = env.hands[p] >= 0
        own_k = env.known[p, p]
        own_is_k = own_occ & (own_k >= 0)
        hand_size = int(own_occ.sum())
        deck_rem = DECK_SIZE - env.deck_ptr

        if env.phase == PHASE_TURN_START:
            unk_cnt = int((own_occ & (~own_is_k)).sum())
            known_sum = int(own_k[own_is_k].sum())
            est_sum = known_sum + unk_cnt * 6.3
            max_cum = int(env.cum_scores.max())
            dtop = env._discard_top()

            # Always verify plausible Cabo decisions (including intentional Failed-Cabo +10 for exact 100->50!)
            my_cum = int(env.cum_scores[p])
            need_100 = 100 - my_cum
            exact_fail_cabo_100 = (
                (not bool(env.reset_used[p]))
                and max_cum >= 78
                and unk_cnt == 0
                and abs((known_sum + 10) - need_100) <= 0
            )
            if mask_np[ACT_CABO] and (
                (unk_cnt <= 1 and (est_sum <= 10.5 or deck_rem <= 8 or max_cum >= 82))
                or exact_fail_cabo_100
            ):
                if ACT_CABO not in cand_set:
                    cand_set.append(ACT_CABO)
                force_verify = True

            # Verify discard draw when low, in 100-pt endgame, OR when dtop forms a high-card pair!
            dtop_matches_own = (dtop >= 5) and bool((own_is_k & (own_k == dtop)).any())
            desp_snipe_disc = (
                self.actor.enable_bloat_actions
                and (not bool(env.reset_used[p]))
                and max_cum >= 78
                and 12 <= need_100 <= 52
                and dtop >= 5
            )
            if mask_np[ACT_DRAW_DISCARD] and (
                dtop <= 4
                or max_cum >= 80
                or desp_snipe_disc
                or (dtop_matches_own and deck_rem >= 6 and env.cabo_caller < 0 and hand_size >= 3)
            ):
                if ACT_DRAW_DISCARD not in cand_set:
                    cand_set.append(ACT_DRAW_DISCARD)
                if dtop_matches_own and deck_rem >= 6 and env.cabo_caller < 0 and hand_size >= 3:
                    combo_cands.add(ACT_DRAW_DISCARD)
                    force_verify = True
                elif desp_snipe_disc or top1_prob < 0.992:
                    force_verify = True

        elif env.phase == PHASE_RESOLVE_DRAWN:
            for a in legal_actions:
                if ACT_STACK_SLOT_BASE <= a < ACT_STACK_SLOT_END and int(a) not in cand_set:
                    cand_set.append(int(a))
                    force_verify = True
            # In critical 100->50 endgame, force-verify atomic bloat (+1 / +2 cards) candidates!
            if self.actor.enable_bloat_actions and (not bool(env.reset_used[p])):
                max_cum = int(env.cum_scores.max())
                my_cum = int(env.cum_scores[p])
                need_100 = 100 - my_cum
                if max_cum >= 80 and 12 <= need_100 <= 52:
                    for ba in (ACT_BLOAT_2, ACT_BLOAT_3):
                        if mask_np[ba]:
                            if ba not in cand_set:
                                cand_set.append(ba)
                            force_verify = True
            # If drawn card matches an own known high card (>=5), ensure best NON-matching slot is verified!
            dc = int(env.drawn_card)
            if dc >= 5 and hand_size >= 3 and env.cabo_caller < 0 and deck_rem >= 5 and bool((own_is_k & (own_k == dc)).any()):
                best_s = -1
                best_v = -1.0
                for s in range(MAX_HAND_SIZE):
                    if not own_occ[s]:
                        continue
                    if own_is_k[s] and int(own_k[s]) == dc:
                        continue
                    sv = float(own_k[s]) if own_is_k[s] else 6.5
                    if sv > best_v:
                        best_v = sv
                        best_s = s
                if best_s >= 0:
                    a_pair = 4 + best_s  # ACT_OWN_SLOT_BASE + best_s
                    if mask_np[a_pair]:
                        if a_pair not in cand_set:
                            cand_set.append(a_pair)
                        combo_cands.add(a_pair)
                        force_verify = True

        can_skip = (len(cand_set) <= 1) or ((not force_verify) and top1_prob > self.skip_conf_thresh)
        return cand_set, can_skip, combo_cands

    def _compute_world_weights(
        self, env: CaboRefEnv, p: int, sampled_hands: torch.Tensor
    ) -> torch.Tensor:
        """Strictly legal public-signal Bayesian particle filtering weights over K sampled worlds."""
        K = sampled_hands.shape[0]
        if not self.use_particle_filter:
            return torch.full((K,), 1.0 / float(K), dtype=torch.float32, device=self.device)

        log_w = torch.zeros(K, dtype=torch.float32, device=self.device)
        max_cum = int(env.cum_scores.max())
        turn = int(env.turn_count)

        for q in range(NUM_PLAYERS):
            if q == p:
                continue
            q_cum = int(env.cum_scores[q])
            q_sniping = (not bool(env.reset_used[q])) and (max_cum >= 82) and (56 <= q_cum <= 92)

            # 1) Cabo-caller hand-sum constraint (non-sniping Cabo caller almost certainly holds low sum!)
            if env.cabo_caller == q and (not q_sniping):
                q_h = sampled_hands[:, q]
                q_sum = torch.where(q_h >= 0, q_h, torch.zeros_like(q_h)).sum(dim=-1).float()
                log_w -= 0.20 * F.relu(q_sum - 7.5)

            # 2) Card-Passport provenance likelihood on opponent slots hidden from player p
            for s in range(MAX_HAND_SIZE):
                if env.hands[q, s] < 0 or env.known[p, q, s] >= 0 or env.is_public[q, s]:
                    continue
                val = sampled_hands[:, q, s].float()
                orig = int(env.card_origin[q, s])
                if orig == ORIGIN_DECK_REPLACE and (not q_sniping):
                    # Actively replaced from deck -> strongly favors low cards (0..5)
                    log_w -= 0.18 * F.relu(val - 4.5)
                elif orig == ORIGIN_FORCED_OPP_SWAP:
                    # Forced into q's hand by another player's Swap -> strongly favors high cards (8..13)
                    log_w -= 0.16 * F.relu(7.5 - val)
                elif orig == ORIGIN_INIT_PEEKED and turn >= 8 and (not q_sniping):
                    # Seen on Turn 0 and still kept past Turn 8 -> unlikely to be 11..13
                    log_w -= 0.12 * F.relu(val - 7.5)

        if float((log_w.max() - log_w.min()).item()) < 1e-6:
            return torch.full((K,), 1.0 / float(K), dtype=torch.float32, device=self.device)

        log_w = log_w - log_w.max()
        # Auto-temper so Effective Sample Size (ESS) stays >= 0.35 * K (zero particle collapse!)
        w = F.softmax(log_w, dim=0)
        min_ess = 0.35 * float(K)
        if float((1.0 / w.pow(2).sum()).item()) < min_ess:
            lo, hi = 0.0, 1.0
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                w_m = F.softmax(log_w * mid, dim=0)
                if float((1.0 / w_m.pow(2).sum()).item()) >= min_ess:
                    lo = mid
                else:
                    hi = mid
            w = F.softmax(log_w * lo, dim=0)
        return w

    def _build_two_step_branches(
        self,
        env: CaboRefEnv,
        p: int,
        cand_list: list[int],
        combo_cands: set[int],
        use_amp: bool,
    ) -> tuple[list[tuple[int, int | None]], list[int]]:
        """Expand high-leverage 1st-step actions (DRAW_DISCARD, PHASE_SWAP_OWN) into joint (a1, a2) sub-branches."""
        branches: list[tuple[int, int | None]] = []
        parents: list[int] = []

        if not self.use_two_step_expansion:
            for ci, a1 in enumerate(cand_list):
                branches.append((a1, None))
                parents.append(ci)
            return branches, parents

        own_occ = env.hands[p] >= 0
        own_k = env.known[p, p]
        own_is_k = own_occ & (own_k >= 0)
        hand_size = int(own_occ.sum())
        max_cum = int(env.cum_scores.max())
        my_cum = int(env.cum_scores[p])
        need_100 = 100 - my_cum
        desp_snipe = (not bool(env.reset_used[p])) and (max_cum >= 78) and (12 <= need_100 <= 52)

        for ci, a1 in enumerate(cand_list):
            if env.phase == PHASE_TURN_START and a1 == ACT_DRAW_DISCARD:
                # Winner's-Curse-Free 2-step expansion:
                # Keep 1 clean default branch, and ONLY add a surgical 2nd branch `(DRAW_DISCARD, BLOAT_2)`
                # when picking `dtop` + bloating lands within ±1 of EXACT 100->50 (zero speculative max-bias!).
                branches.append((a1, None))
                parents.append(ci)
                dtop = env._discard_top()
                unk_cnt = int((own_occ & (~own_is_k)).sum())
                known_sum = int(own_k[own_is_k].sum())
                est_sum = known_sum + unk_cnt * 6.3
                if (
                    desp_snipe
                    and self.actor.enable_bloat_actions
                    and 2 <= hand_size < MAX_HAND_SIZE
                    and abs((est_sum + dtop) - need_100) <= 1.5
                ):
                    branches.append((a1, ACT_BLOAT_2))
                    parents.append(ci)
            else:
                branches.append((a1, None))
                parents.append(ci)

        return branches, parents

    def _sync_vec_env(
        self,
        vec: CaboVecEnv,
        env: CaboRefEnv,
        p: int,
        sampled_hands: torch.Tensor,
        sampled_decks: torch.Tensor,
        M: int,
    ) -> None:
        """Load `M * K` consistent simulated worlds into `vec` with ZERO opponent-knowledge leakage."""
        K = sampled_hands.shape[0]
        B = K * M
        hands_t = sampled_hands.repeat(M, 1, 1)
        decks_t = sampled_decks.repeat(M, 1)

        vec.cum_scores.copy_(torch.from_numpy(env.cum_scores).to(self.device).unsqueeze(0).expand(B, -1))
        vec.reset_used.copy_(torch.from_numpy(env.reset_used).to(self.device).unsqueeze(0).expand(B, -1))
        vec.round_num.fill_(env.round_num)
        vec.round_starter.fill_(env.round_starter)
        vec.next_round_starter.fill_(env.next_round_starter)
        vec.match_done.fill_(False)
        vec.match_cabo_calls.copy_(torch.from_numpy(env.match_cabo_calls).to(self.device).unsqueeze(0).expand(B, -1))
        vec.match_cabo_fails.copy_(torch.from_numpy(env.match_cabo_fails).to(self.device).unsqueeze(0).expand(B, -1))
        vec.match_score_sum.copy_(torch.from_numpy(env.match_score_sum).to(self.device).unsqueeze(0).expand(B, -1))
        vec.match_disc_draws.copy_(torch.from_numpy(env.match_disc_draws).to(self.device).unsqueeze(0).expand(B, -1))

        vec.hands.copy_(hands_t)
        vec.decks.copy_(decks_t)
        vec.deck_ptr.fill_(env.deck_ptr)
        vec.discard_stack.copy_(torch.from_numpy(env.discard_stack).to(self.device).unsqueeze(0).expand(B, -1))
        vec.discard_len.fill_(env.discard_len)

        # Strictly legal knowledge reconstruction via public Card Passport (NEVER reads env.known[q] for q != p!)
        known_t = torch.full((B, NUM_PLAYERS, NUM_PLAYERS, MAX_HAND_SIZE), UNKNOWN_CARD, dtype=torch.long, device=self.device)
        known_t[:, p, :, :] = torch.from_numpy(env.known[p]).to(self.device).unsqueeze(0).expand(B, -1, -1)

        pub_t = torch.from_numpy(env.is_public).to(self.device).unsqueeze(0).expand(B, -1, -1)
        pkb_t = torch.from_numpy(env.public_known_by).to(self.device).unsqueeze(0).expand(B, -1, -1, -1)
        occ_t = hands_t >= 0
        for q in range(NUM_PLAYERS):
            if q == p:
                continue
            q_knows = occ_t & (pub_t | pkb_t[:, :, :, q])
            known_t[:, q, :, :] = torch.where(q_knows, hands_t, known_t[:, q, :, :])

        vec.known.copy_(known_t)
        vec.is_public.copy_(pub_t)
        vec.public_known_by.copy_(pkb_t)
        vec.card_origin.copy_(
            torch.from_numpy(env.card_origin).to(self.device).unsqueeze(0).expand(B, -1, -1)
        )
        vec.card_swap_count.copy_(
            torch.from_numpy(env.card_swap_count).to(self.device).unsqueeze(0).expand(B, -1, -1)
        )
        vec.slot_last_changed.copy_(
            torch.from_numpy(env.slot_last_changed).to(self.device).unsqueeze(0).expand(B, -1, -1)
        )
        vec.discard_draws_count.copy_(
            torch.from_numpy(env.discard_draws_count).to(self.device).unsqueeze(0).expand(B, -1)
        )
        vec.last_discard_draw_val.copy_(
            torch.from_numpy(env.last_discard_draw_val).to(self.device).unsqueeze(0).expand(B, -1)
        )
        vec.peeks_used.copy_(torch.from_numpy(env.peeks_used).to(self.device).unsqueeze(0).expand(B, -1))
        vec.spies_used.copy_(torch.from_numpy(env.spies_used).to(self.device).unsqueeze(0).expand(B, -1))
        vec.swaps_used.copy_(torch.from_numpy(env.swaps_used).to(self.device).unsqueeze(0).expand(B, -1))
        vec.multi_successes.copy_(
            torch.from_numpy(env.multi_successes).to(self.device).unsqueeze(0).expand(B, -1)
        )
        vec.history.copy_(torch.from_numpy(env.history).to(self.device).unsqueeze(0).expand(B, -1, -1))
        vec.current_player.fill_(p)
        vec.phase.fill_(env.phase)
        vec.turn_count.fill_(env.turn_count)
        vec.cabo_caller.fill_(env.cabo_caller)
        vec.cabo_turns_left.fill_(env.cabo_turns_left)
        vec.has_drawn.fill_(env.has_drawn)
        vec.drawn_card.fill_(env.drawn_card)
        vec.drawn_from_discard.fill_(env.drawn_from_discard)
        vec.multi_selected.copy_(
            torch.from_numpy(env.multi_selected).to(self.device).unsqueeze(0).expand(B, -1)
        )
        vec.swap_own_slot.fill_(env.swap_own_slot)
        vec.done.fill_(False)

    @torch.inference_mode()
    def select_action(self, env: CaboRefEnv) -> tuple[int, dict[str, Any]]:
        t0 = time.perf_counter()
        p = env.current_player
        mask_np = env.legal_action_mask().copy()
        if self.actor.enable_atomic_stack and env.phase == PHASE_RESOLVE_DRAWN:
            mask_np[ACT_MULTI_MATCH] = False
        if (not self.actor.enable_bloat_actions) and env.phase == PHASE_RESOLVE_DRAWN:
            mask_np[ACT_BLOAT_2] = False
            mask_np[ACT_BLOAT_3] = False
        legal_actions = np.flatnonzero(mask_np)
        if len(legal_actions) == 1:
            return int(legal_actions[0]), {"method": "forced", "ms": 0.0}

        obs_t = torch.from_numpy(env.get_obs(p)).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)

        logits, _, belief_logits = self.actor(obs_t, return_belief=True)
        m_logits = self.actor.masked_logits(logits, mask_t)
        log_probs = F.log_softmax(m_logits, dim=-1).squeeze(0)
        probs = log_probs.exp()

        cand_list, can_skip, combo_cands = self._build_candidates(env, p, mask_np, probs)
        if can_skip:
            return cand_list[0], {
                "method": "confident_prior",
                "prior_prob": round(float(probs[cand_list[0]].item()), 4),
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        belief_probs_t = F.softmax(belief_logits.squeeze(0), dim=-1)
        K = self.num_worlds
        M = len(cand_list)
        use_amp = self.device.type == "cuda"

        branch_list, branch_parents = self._build_two_step_branches(env, p, cand_list, combo_cands, use_amp)
        M_br = len(branch_list)
        B = K * M_br

        sampled_hands, sampled_decks = sample_consistent_worlds_gpu(env, p, belief_probs_t, K, self.device)
        world_weights = self._compute_world_weights(env, p, sampled_hands)  # [K], sum=1.0

        vec = self._vec_cache.get(B)
        if vec is None:
            vec = CaboVecEnv(num_envs=B, device=self.device, seed=int(self.rng.integers(0, 1_000_000)))
            self._vec_cache[B] = vec

        self._sync_vec_env(vec, env, p, sampled_hands, sampled_decks, M_br)

        first_actions = torch.tensor([b[0] for b in branch_list], dtype=torch.long, device=self.device).repeat_interleave(K)
        vec.step(first_actions)

        # Execute deterministic 2nd-step branch actions (e.g., DRAW_DISCARD -> slot/stack/bloat, SWAP_OWN -> opp_slot)
        has_a2_list = [b[1] is not None for b in branch_list]
        if any(has_a2_list):
            has_a2_mask = torch.tensor(has_a2_list, dtype=torch.bool, device=self.device).repeat_interleave(K)
            second_actions = torch.tensor(
                [b[1] if b[1] is not None else 0 for b in branch_list], dtype=torch.long, device=self.device
            ).repeat_interleave(K)
            saved_done0 = vec.done.clone()
            vec.done |= ~has_a2_mask
            vec.step(second_actions)
            vec.done = saved_done0 | (vec.done & has_a2_mask)

        # Dynamic horizon:
        # 1) Exact terminal rollout ONLY when Cabo already called or deck_rem <= 5 (<= 5 turns, ZERO variance blowup!)
        # 2) 2-orbit horizon whenever probing Pair-Combo OR ACT_DRAW_DISCARD
        deck_rem = DECK_SIZE - env.deck_ptr
        exact_terminal = self.use_terminal_endgame and (
            env.cabo_caller >= 0 or deck_rem <= 5
        )
        has_combo_probe = len(combo_cands) > 0
        has_disc_probe = ACT_DRAW_DISCARD in cand_list
        use_two_orbits = has_combo_probe or has_disc_probe
        if exact_terminal:
            target_orbits = 99
            eff_max_plies = max(self.max_plies + 10, 32)
        else:
            target_orbits = self.rollout_orbits + (1 if use_two_orbits else 0)
            eff_max_plies = self.max_plies + (16 if use_two_orbits else 0)

        is_disc_combo_branch = torch.tensor(
            [1 if (b[0] == ACT_DRAW_DISCARD and b[1] is None and b[0] in combo_cands) else 0 for b in branch_list],
            dtype=torch.bool,
            device=self.device,
        ).repeat_interleave(K)

        # Track orbits completed by player p: a branch freezes once EITHER:
        #   (a) vec.done == True (exact round end!), OR
        #   (b) player p has left their turn and returned to PHASE_TURN_START `target_orbits` times!
        left_p_turn = vec.current_player != p
        orbits_done = torch.zeros(B, dtype=torch.long, device=self.device)
        frozen_leaf = torch.zeros(B, dtype=torch.bool, device=self.device)
        p_steps = torch.ones(B, dtype=torch.float32, device=self.device)
        if any(has_a2_list):
            p_steps += has_a2_mask.float()

        for step_i in range(eff_max_plies):
            # Detect arrival back at player p's PHASE_TURN_START after having left p's turn
            back_at_p = (~vec.done) & (~frozen_leaf) & left_p_turn & (vec.current_player == p) & (vec.phase == PHASE_TURN_START)
            if back_at_p.any():
                orbits_done += back_at_p.long()
                left_p_turn &= ~back_at_p
                newly_frozen = back_at_p & (orbits_done >= target_orbits)
                frozen_leaf |= newly_frozen

            still_running = (~vec.done) & (~frozen_leaf)
            if (step_i % 3 == 0) and not bool(still_running.any().item()):
                break

            cp_all = vec.current_player
            p_steps += (still_running & (cp_all == p)).float()

            m_all = vec.legal_action_mask()
            # On step_i == 0 of a forced discard-pair-pickup branch, forbid overwriting the matching card itself!
            if step_i == 0 and is_disc_combo_branch.any():
                dc_b = vec.drawn_card.unsqueeze(1)
                own_k_b = vec.known[vec.arange_B, p, p]
                same_slot = (own_k_b == dc_b) & (vec.hands[vec.arange_B, p] >= 0)
                non_same_exists = ((~same_slot) & (vec.hands[vec.arange_B, p] >= 0)).any(dim=-1)
                fix_m = is_disc_combo_branch & (cp_all == p) & (vec.phase == PHASE_RESOLVE_DRAWN) & non_same_exists
                if fix_m.any():
                    m_all = m_all.clone()
                    m_all[fix_m, 4:10] &= ~same_slot[fix_m]
                    m_all[fix_m, 3] = False  # don't discard-or-skip (illegal from discard anyway)
            obs_all = vec.get_obs()
            with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=use_amp):
                logits_all, _, _ = self.actor(obs_all, return_belief=False)
            m_logits = self.actor.masked_logits(logits_all.float(), m_all)

            a_det = m_logits.argmax(dim=-1)
            if self.opponent_temp > 0.0:
                probs_opp = F.softmax(m_logits / self.opponent_temp, dim=-1)
                a_sto = torch.multinomial(probs_opp, 1).squeeze(-1)
                a_chosen = torch.where(cp_all == p, a_det, a_sto)
            else:
                a_chosen = a_det
            if self.self_temp > 0.0:
                probs_self = F.softmax(m_logits / self.self_temp, dim=-1)
                a_self = torch.multinomial(probs_self, 1).squeeze(-1)
                a_chosen = torch.where(cp_all == p, a_self, a_chosen)

            # Temporarily mask frozen_leaf as done so vec.step leaves them untouched at p's PHASE_TURN_START!
            saved_done = vec.done.clone()
            vec.done |= frozen_leaf
            vec.step(a_chosen)
            vec.done = saved_done | (vec.done & (~frozen_leaf))

            left_p_turn |= (~vec.done) & (~frozen_leaf) & (vec.current_player != p)

        # Evaluate all B worlds:
        # - Finished rounds (`vec.done`): EXACT round reward + match reward (or gamma_round * match_critic)
        # - Orbit-aligned leaf states (`~vec.done`): IN-DISTRIBUTION on-turn OracleCritic!
        vals = torch.zeros(B, dtype=torch.float32, device=self.device)
        rd_scores = torch.full((B,), float("nan"), dtype=torch.float32, device=self.device)
        hit_100 = torch.zeros(B, dtype=torch.float32, device=self.device)

        if vec.done.any():
            d_idx = torch.nonzero(vec.done, as_tuple=False).squeeze(-1)
            vals[d_idx] = compute_round_rewards(vec, d_idx)[:, p]
            rd_scores[d_idx] = vec.final_scores[d_idx, p].float()
            hit_100[d_idx] = vec.last_hit_100[d_idx, p].float()

            md = vec.done & vec.match_done
            if md.any():
                md_idx = torch.nonzero(md, as_tuple=False).squeeze(-1)
                vals[md_idx] += compute_match_rewards(vec, md_idx)[:, p]

            cont = vec.done & (~vec.match_done)
            if cont.any() and self.match_critic is not None:
                c_idx = torch.nonzero(cont, as_tuple=False).squeeze(-1)
                bf = vec.get_match_state_feats(c_idx)[:, p, :]
                vals[c_idx] += self.gamma_round * self.match_critic(bf)

        not_done = ~vec.done
        if not_done.any():
            nd_idx = torch.nonzero(not_done, as_tuple=False).squeeze(-1)
            p_vec = torch.full((B,), p, dtype=torch.long, device=self.device)
            obs_p = vec.get_obs(p_vec)[nd_idx]
            ora_p = vec.get_oracle(p_vec)[nd_idx]
            with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=use_amp):
                vals[nd_idx] = self.critic(obs_p, ora_p).float()

        vals = vals * (self.gamma ** (p_steps - 1.0))

        # Bayesian particle-filtered expectations per branch, then max-backup across 2-step sub-branches!
        w_row = world_weights.unsqueeze(0)  # [1, K]
        q_br = (vals.view(M_br, K) * w_row).sum(dim=1)
        rs_view = rd_scores.view(M_br, K)
        rs_valid = ~torch.isnan(rs_view)
        rs_w = torch.where(rs_valid, w_row.expand(M_br, K), torch.zeros_like(rs_view))
        rs_br = torch.where(
            rs_valid.any(dim=1),
            (torch.where(rs_valid, rs_view, torch.zeros_like(rs_view)) * rs_w).sum(dim=1) / rs_w.sum(dim=1).clamp(min=1e-9),
            torch.full((M_br,), -1.0, device=self.device),
        )
        rst_br = (hit_100.view(M_br, K) * w_row).sum(dim=1)

        q_means = torch.empty(M, dtype=torch.float32, device=self.device)
        rs_means = torch.empty(M, dtype=torch.float32, device=self.device)
        rst_rates = torch.empty(M, dtype=torch.float32, device=self.device)
        for ci in range(M):
            sub_idx = [bi for bi, par in enumerate(branch_parents) if par == ci]
            if len(sub_idx) == 1:
                bi = sub_idx[0]
            else:
                bi = max(sub_idx, key=lambda idx_b: float(q_br[idx_b].item()))
            q_means[ci] = q_br[bi]
            rs_means[ci] = rs_br[bi]
            rst_rates[ci] = rst_br[bi]

        cand_t = torch.tensor(cand_list, dtype=torch.long, device=self.device)
        # Clamp prior log-prob floor (-2.8 ~ 6%) so raw-policy blind spots never veto huge simulated Q wins!
        prior_lp = log_probs[cand_t].clamp(min=-2.8)
        scores = q_means + self.prior_weight * prior_lp
        best_i = int(scores.argmax().item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return cand_list[best_i], {
            "method": "belief_ismcts",
            "worlds": K,
            "branches": M_br,
            "orbits": target_orbits,
            "terminal": exact_terminal,
            "ess": round(float((1.0 / world_weights.pow(2).sum()).item()), 1),
            "ms": round(elapsed_ms, 1),
            "candidates": cand_list,
            "q_means": [round(float(x), 4) for x in q_means.cpu().tolist()],
            "sim_scores": [round(float(x), 2) for x in rs_means.cpu().tolist()],
            "sim_reset100": [round(float(x), 3) for x in rst_rates.cpu().tolist()],
            "prior_probs": [round(float(probs[a].item()), 4) for a in cand_list],
        }
