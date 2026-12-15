"""Neural network architectures for 5-player 100-Point Cabo RL (v3 + full v1/v2 backward compat):

1. `CaboActorBeliefNet`:
   - Structured Slot-Attention encoder over all 30 table slots (5 players x 6 slots)
   - v3: 24-step Public History Transformer (`SlotAttentionBlock` over 24 events) + attention pooling
   - Slot-aligned policy heads (own slots 0..5, opp slots 0..23, atomic stacking 35..40)
   - Auxiliary Belief Head predicting 0..13 distribution for every hidden slot (Bayesian card reading)
   - Local partial-info value head
   - Seamless auto-slicing for legacy v1 (960-dim) and v2 (964-dim) checkpoints in 1260-dim v3 envs!

2. `CaboOracleCritic` (PerfectDou-style Asymmetric Critic):
   - Uses true hidden-state oracle features + obs during training and inference-time Belief ISMCTS.

3. `CaboMatchBoundaryCritic`:
   - Symmetric 16-dim round-boundary critic for exact multi-round 100-pt match GAE bootstrapping.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cabo.rules import (
    ACT_BLOAT_2,
    ACT_BLOAT_3,
    ACT_MULTI_MATCH,
    CARD_COUNT_DIM,
    GLOBAL_DIM,
    HIST_FEAT_DIM,
    HISTORY_LEN,
    MATCH_STATE_DIM,
    MAX_HAND_SIZE,
    NUM_CARD_VALUES,
    NUM_PLAYERS,
    NUM_SLOTS_TOTAL,
    OBS_DIM,
    ORACLE_DIM,
    PLAYER_SUMMARY_DIM,
    SLOT_FEAT_DIM,
)


def slice_obs_to_legacy(obs: torch.Tensor, obs_version: str) -> torch.Tensor:
    """Slice 1644-dim v5 observation tensor down to legacy v3/v4 (1260), v2 (964), or v1 (960) layout."""
    if obs_version == "v5_1644" or obs.shape[1] != OBS_DIM:
        return obs
    B = obs.shape[0]
    g_86 = obs[:, :86]
    p_130 = obs[:, 86:216]  # 5 x 26
    # v5 slot feats are [216..1236] = 30 x 34 -> keep base 22 dims per slot
    s_660 = obs[:, 216 : 216 + NUM_SLOTS_TOTAL * SLOT_FEAT_DIM].view(B, NUM_SLOTS_TOTAL, SLOT_FEAT_DIM)[:, :, :22].reshape(B, NUM_SLOTS_TOTAL * 22)
    # v5 history is [1236..1644] = 24 x 17 -> keep base 16 dims per step
    h_full = obs[:, 216 + NUM_SLOTS_TOTAL * SLOT_FEAT_DIM :].view(B, HISTORY_LEN, HIST_FEAT_DIM)
    if obs_version == "v3_1260":
        h_384 = h_full[:, :, :16].reshape(B, HISTORY_LEN * 16)
        return torch.cat([g_86, p_130, s_660, h_384], dim=-1)
    g = obs[:, :82] if obs_version == "v1_960" else g_86
    p_90 = p_130.view(B, NUM_PLAYERS, PLAYER_SUMMARY_DIM)[:, :, :18].reshape(B, NUM_PLAYERS * 18)
    h_128 = h_full[:, -8:, :16].reshape(B, 8 * 16)
    return torch.cat([g, p_90, s_660, h_128], dim=-1)


slice_v3_obs_to_legacy = slice_obs_to_legacy


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class SlotAttentionBlock(nn.Module):
    """Lightweight pre-norm multi-head self-attention block using fused SDPA."""

    def __init__(self, d_slot: int, nhead: int = 4):
        super().__init__()
        assert d_slot % nhead == 0
        self.d_slot = d_slot
        self.nhead = nhead
        self.head_dim = d_slot // nhead
        self.norm1 = nn.LayerNorm(d_slot)
        self.qkv = nn.Linear(d_slot, d_slot * 3, bias=False)
        self.proj = nn.Linear(d_slot, d_slot)
        self.norm2 = nn.LayerNorm(d_slot)
        self.ffn = nn.Sequential(
            nn.Linear(d_slot, d_slot * 2),
            nn.SiLU(),
            nn.Linear(d_slot * 2, d_slot),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, D)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class CaboActorBeliefNet(nn.Module):
    """Imperfect-information Actor + Auxiliary Belief Head + Local Value Head (v3 + v1/v2 compat)."""

    def __init__(
        self,
        d_slot: int = 96,
        d_model: int = 384,
        n_slot_layers: int = 3,
        n_heads: int = 4,
        d_hist: int = 96,
        n_hist_layers: int = 1,
        n_trunk_blocks: int = 3,
        head_hidden: int = 192,
        enable_atomic_stack: bool = True,
        enable_bloat_actions: bool = False,
        enable_pair_features: bool = False,
        obs_version: str = "v5_1644",
        legacy_obs_960: bool = False,
    ):
        super().__init__()
        if legacy_obs_960 and obs_version in ("v3_1260", "v5_1644"):
            obs_version = "v1_960"
        self.d_slot = d_slot
        self.d_model = d_model
        self.d_hist = d_hist
        self.n_hist_layers = n_hist_layers
        self.n_trunk_blocks = n_trunk_blocks
        self.head_hidden = head_hidden
        self.enable_atomic_stack = bool(enable_atomic_stack)
        self.enable_bloat_actions = bool(enable_bloat_actions)
        self.enable_pair_features = bool(enable_pair_features)
        self.obs_version = obs_version
        self.register_buffer("rank_vals", torch.arange(NUM_CARD_VALUES, dtype=torch.float32), persistent=False)

        if obs_version == "v1_960":
            card_count_dim = 18
            self.p_summary_dim = 18
            self.slot_feat_dim = 22
            self.hist_len = 8
            self.hist_feat_dim = 16
        elif obs_version == "v2_964":
            card_count_dim = 22
            self.p_summary_dim = 18
            self.slot_feat_dim = 22
            self.hist_len = 8
            self.hist_feat_dim = 16
        elif obs_version == "v3_1260":
            card_count_dim = CARD_COUNT_DIM
            self.p_summary_dim = PLAYER_SUMMARY_DIM
            self.slot_feat_dim = 22
            self.hist_len = HISTORY_LEN
            self.hist_feat_dim = 16
        else:
            card_count_dim = CARD_COUNT_DIM
            self.p_summary_dim = PLAYER_SUMMARY_DIM
            self.slot_feat_dim = SLOT_FEAT_DIM
            self.hist_len = HISTORY_LEN
            self.hist_feat_dim = HIST_FEAT_DIM

        # Obs slice boundaries
        self.g_end = GLOBAL_DIM + card_count_dim
        self.p_end = self.g_end + NUM_PLAYERS * self.p_summary_dim
        self.s_end = self.p_end + NUM_SLOTS_TOTAL * self.slot_feat_dim
        self.h_end = self.s_end + self.hist_len * self.hist_feat_dim
        if obs_version == "v5_1644":
            assert self.h_end == OBS_DIM

        # 1. Slot encoder (slot_feat_dim + owner summary p_summary_dim [+ 3 analytical pair-combo dims] -> d_slot)
        pair_slot_extra = 3 if self.enable_pair_features else 0
        self.slot_in = nn.Linear(self.slot_feat_dim + self.p_summary_dim + pair_slot_extra, d_slot)
        self.slot_pos_emb = nn.Parameter(torch.randn(1, NUM_SLOTS_TOTAL, d_slot) * 0.02)
        self.slot_layers = nn.ModuleList(
            [SlotAttentionBlock(d_slot, nhead=n_heads) for _ in range(n_slot_layers)]
        )
        self.slot_out_norm = nn.LayerNorm(d_slot)

        # 2. History encoder (hist_len x hist_feat_dim -> d_hist, with optional Transformer layer!)
        self.hist_in = nn.Linear(self.hist_feat_dim, d_hist)
        self.hist_pos_emb = nn.Parameter(torch.randn(1, self.hist_len, d_hist) * 0.02)
        if n_hist_layers > 0:
            self.hist_layers = nn.ModuleList(
                [SlotAttentionBlock(d_hist, nhead=4) for _ in range(n_hist_layers)]
            )
            self.hist_out_norm = nn.LayerNorm(d_hist)
        else:
            self.hist_layers = None
            self.hist_out_norm = None
        self.hist_attn_score = nn.Linear(d_hist, 1)

        # 3. Global trunk
        pair_global_extra = 3 if self.enable_pair_features else 0
        trunk_in_dim = (
            self.g_end
            + NUM_PLAYERS * self.p_summary_dim
            + d_slot * 4
            + d_hist
            + pair_global_extra
        )
        self.trunk_in = nn.Linear(trunk_in_dim, d_model)
        self.trunk_blocks = nn.Sequential(*[ResBlock(d_model) for _ in range(n_trunk_blocks)])
        self.trunk_norm = nn.LayerNorm(d_model)

        # 4. Structured Policy Heads (41 actions)
        self.global_act_head = nn.Linear(d_model, 5)
        self.own_slot_head = nn.Sequential(
            nn.Linear(d_slot + d_model, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 1),
        )
        self.opp_slot_head = nn.Sequential(
            nn.Linear(d_slot + d_model, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 1),
        )
        if self.enable_atomic_stack:
            self.own_stack_head = nn.Sequential(
                nn.Linear(d_slot + d_model, head_hidden),
                nn.SiLU(),
                nn.Linear(head_hidden, 1),
            )
        else:
            self.own_stack_head = None

        if self.enable_bloat_actions:
            self.bloat_head = nn.Sequential(
                nn.Linear(d_model, head_hidden),
                nn.SiLU(),
                nn.Linear(head_hidden, 2),
            )
        else:
            self.bloat_head = None

        # 5. Auxiliary Belief Head: predicts 0..13 distribution for each of 30 slots
        self.belief_head = nn.Sequential(
            nn.Linear(d_slot + d_model, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, NUM_CARD_VALUES),
        )

        # 6. Local partial-info value head
        self.local_value_head = nn.Linear(d_model, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.global_act_head.weight, gain=0.01)
        nn.init.zeros_(self.global_act_head.bias)
        nn.init.orthogonal_(self.own_slot_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.own_slot_head[-1].bias)
        nn.init.orthogonal_(self.opp_slot_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.opp_slot_head[-1].bias)
        if self.own_stack_head is not None:
            nn.init.orthogonal_(self.own_stack_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.own_stack_head[-1].bias)
        if self.bloat_head is not None:
            nn.init.orthogonal_(self.bloat_head[-1].weight, gain=0.01)
            nn.init.constant_(self.bloat_head[-1].bias, -3.0)
        nn.init.orthogonal_(self.local_value_head.weight, gain=1.0)
        nn.init.zeros_(self.local_value_head.bias)

    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: torch.device | str) -> "CaboActorBeliefNet":
        sd = ckpt["actor"]
        cfg = dict(ckpt.get("model_cfg", {}))
        if "enable_atomic_stack" not in cfg:
            cfg["enable_atomic_stack"] = "own_stack_head.0.weight" in sd
        if "enable_bloat_actions" not in cfg:
            cfg["enable_bloat_actions"] = "bloat_head.0.weight" in sd

        # Auto-detect architecture & obs_version from checkpoint weights for seamless v1/v2/v3/v4/v5 loading!
        slot_in_dim = int(sd["slot_in.weight"].shape[1])
        hist_in_dim = int(sd["hist_in.weight"].shape[1])
        d_slot = int(sd["slot_in.weight"].shape[0])
        d_hist = int(sd["hist_in.weight"].shape[0])
        head_hidden = int(sd["own_slot_head.0.weight"].shape[0])
        trunk_in_dim = int(sd["trunk_in.weight"].shape[1])

        cfg.setdefault("d_slot", d_slot)
        cfg.setdefault("d_model", int(sd["trunk_in.weight"].shape[0]))
        cfg.setdefault("d_hist", d_hist)
        cfg.setdefault("head_hidden", head_hidden)

        if "n_hist_layers" not in cfg:
            n_hl = 0
            while f"hist_layers.{n_hl}.norm1.weight" in sd:
                n_hl += 1
            cfg["n_hist_layers"] = n_hl

        if "n_trunk_blocks" not in cfg:
            n_tb = 0
            while f"trunk_blocks.{n_tb}.norm1.weight" in sd:
                n_tb += 1
            cfg["n_trunk_blocks"] = n_tb

        if "obs_version" not in cfg:
            if hist_in_dim == HIST_FEAT_DIM or slot_in_dim >= SLOT_FEAT_DIM + PLAYER_SUMMARY_DIM:
                cfg["obs_version"] = "v5_1644"
            elif slot_in_dim in (22 + 18, 22 + 18 + 3):
                expected_v2 = 86 + NUM_PLAYERS * 18 + d_slot * 4 + d_hist
                cfg["obs_version"] = "v1_960" if trunk_in_dim == (expected_v2 - 4) else "v2_964"
            else:
                cfg["obs_version"] = "v3_1260"

        if "enable_pair_features" not in cfg:
            sf_dim = SLOT_FEAT_DIM if cfg["obs_version"] == "v5_1644" else 22
            p_dim = 18 if cfg["obs_version"] in ("v1_960", "v2_964") else PLAYER_SUMMARY_DIM
            cfg["enable_pair_features"] = (slot_in_dim == sf_dim + p_dim + 3)

        model = cls(**cfg).to(device)
        model.load_state_dict(sd)
        model.eval()
        return model

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        if self.obs_version != "v5_1644":
            obs = slice_obs_to_legacy(obs, self.obs_version)
        g_feats = obs[:, : self.g_end]
        p_flat = obs[:, self.g_end : self.p_end]
        p_feats = p_flat.view(B, NUM_PLAYERS, self.p_summary_dim)
        s_feats = obs[:, self.p_end : self.s_end].view(
            B, NUM_PLAYERS, MAX_HAND_SIZE, self.slot_feat_dim
        )
        h_feats = obs[:, self.s_end : self.h_end].view(B, self.hist_len, self.hist_feat_dim)

        # Broadcast owner summary to each slot
        p_exp = p_feats.unsqueeze(2).expand(B, NUM_PLAYERS, MAX_HAND_SIZE, self.p_summary_dim)
        if self.enable_pair_features:
            # Exact legal on-the-fly analytical Pair-Combo features (zero leakage, zero schema change!)
            has_drawn = g_feats[:, 7:8]
            drawn_oh = g_feats[:, 9:23] * has_drawn  # [B, 14]
            has_dtop = g_feats[:, 24:25]
            dtop_oh = g_feats[:, 25:39] * has_dtop  # [B, 14]
            own_k_oh = s_feats[:, 0, :, 2:16]  # [B, 6, 14]
            own_rank_cnt = own_k_oh.sum(dim=1)  # [B, 14]

            m_dtop = (own_k_oh * dtop_oh.unsqueeze(1)).sum(dim=-1)  # [B, 6]
            m_drawn = (own_k_oh * drawn_oh.unsqueeze(1)).sum(dim=-1)  # [B, 6]
            in_pair = (own_k_oh * (own_rank_cnt >= 1.5).float().unsqueeze(1)).sum(dim=-1)  # [B, 6]

            pair_slot = torch.zeros((B, NUM_PLAYERS, MAX_HAND_SIZE, 3), dtype=obs.dtype, device=obs.device)
            pair_slot[:, 0, :, 0] = m_dtop
            pair_slot[:, 0, :, 1] = m_drawn
            pair_slot[:, 0, :, 2] = in_pair
            slot_tokens = torch.cat([s_feats, p_exp, pair_slot], dim=-1).reshape(B, NUM_SLOTS_TOTAL, -1)

            rv = self.rank_vals.to(dtype=obs.dtype)
            has_dtop_pair = m_dtop.max(dim=-1, keepdim=True).values
            dtop_pair_rank = ((dtop_oh * (own_rank_cnt >= 0.5).float()) * (rv / 13.0)).sum(dim=-1, keepdim=True)
            max_pair_sum = (((own_rank_cnt >= 1.5).float() * own_rank_cnt * rv) / 36.0).max(dim=-1, keepdim=True).values
            pair_global = torch.cat([has_dtop_pair, dtop_pair_rank, max_pair_sum], dim=-1)
        else:
            slot_tokens = torch.cat([s_feats, p_exp], dim=-1).reshape(B, NUM_SLOTS_TOTAL, -1)
            pair_global = None

        h_slots = self.slot_in(slot_tokens) + self.slot_pos_emb
        for layer in self.slot_layers:
            h_slots = layer(h_slots)
        h_slots = self.slot_out_norm(h_slots)  # [B, 30, d_slot]

        # History encoding (with Transformer self-attention in v3/v4!) + attention pooling
        h_hist_seq = F.silu(self.hist_in(h_feats)) + self.hist_pos_emb
        if self.hist_layers is not None:
            for hlayer in self.hist_layers:
                h_hist_seq = hlayer(h_hist_seq)
            h_hist_seq = self.hist_out_norm(h_hist_seq)
        h_weights = F.softmax(self.hist_attn_score(h_hist_seq), dim=1)
        h_hist = (h_hist_seq * h_weights).sum(dim=1)  # [B, d_hist]

        # Pool own slots (0..5) and opponent slots (6..29)
        own_s = h_slots[:, :MAX_HAND_SIZE, :]
        opp_s = h_slots[:, MAX_HAND_SIZE:, :]
        own_mean = own_s.mean(dim=1)
        own_max = own_s.max(dim=1).values
        opp_mean = opp_s.mean(dim=1)
        opp_max = opp_s.max(dim=1).values

        trunk_parts = [g_feats, p_flat, own_mean, own_max, opp_mean, opp_max, h_hist]
        if pair_global is not None:
            trunk_parts.append(pair_global)
        trunk_in = torch.cat(trunk_parts, dim=-1)
        h_global = self.trunk_norm(self.trunk_blocks(F.silu(self.trunk_in(trunk_in))))
        return h_global, h_slots

    def forward(
        self,
        obs: torch.Tensor,
        return_belief: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return (action_logits [B, 41], local_value [B], belief_logits [B, 30, 14] | None)."""
        B = obs.shape[0]
        h_global, h_slots = self.encode(obs)

        g_logits = self.global_act_head(h_global)  # [B, 5] -> [0, 1, 2, 3, 10]
        hg_exp_own = h_global.unsqueeze(1).expand(B, MAX_HAND_SIZE, self.d_model)
        own_logits = self.own_slot_head(
            torch.cat([h_slots[:, :MAX_HAND_SIZE, :], hg_exp_own], dim=-1)
        ).squeeze(-1)

        n_opp_slots = NUM_SLOTS_TOTAL - MAX_HAND_SIZE  # 24
        hg_exp_opp = h_global.unsqueeze(1).expand(B, n_opp_slots, self.d_model)
        opp_logits = self.opp_slot_head(
            torch.cat([h_slots[:, MAX_HAND_SIZE:, :], hg_exp_opp], dim=-1)
        ).squeeze(-1)

        if self.own_stack_head is not None:
            stack_logits = self.own_stack_head(
                torch.cat([h_slots[:, :MAX_HAND_SIZE, :], hg_exp_own], dim=-1)
            ).squeeze(-1)
        else:
            stack_logits = torch.full(
                (B, MAX_HAND_SIZE), -1e9, dtype=own_logits.dtype, device=own_logits.device
            )

        if self.bloat_head is not None:
            bloat_logits = self.bloat_head(h_global)  # [B, 2] -> [ACT_BLOAT_2, ACT_BLOAT_3]
        else:
            bloat_logits = torch.full(
                (B, 2), -1e9, dtype=own_logits.dtype, device=own_logits.device
            )

        logits = torch.cat(
            [
                g_logits[:, :4],
                own_logits,
                g_logits[:, 4:5],
                opp_logits,
                stack_logits,
                bloat_logits,
            ],
            dim=-1,
        )

        local_val = self.local_value_head(h_global).squeeze(-1)

        belief_logits = None
        if return_belief:
            hg_exp_all = h_global.unsqueeze(1).expand(B, NUM_SLOTS_TOTAL, self.d_model)
            belief_logits = self.belief_head(torch.cat([h_slots, hg_exp_all], dim=-1))

        return logits, local_val, belief_logits

    def masked_logits(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.enable_atomic_stack or (not self.enable_bloat_actions):
            other_legal = mask.clone()
            if self.enable_atomic_stack:
                other_legal[:, ACT_MULTI_MATCH] = False
            if not self.enable_bloat_actions:
                other_legal[:, ACT_BLOAT_2] = False
                other_legal[:, ACT_BLOAT_3] = False
            has_other = other_legal.any(dim=-1, keepdim=True)
            mask = torch.where(has_other, other_legal, mask)
        return logits.masked_fill(~mask, -1e9)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _, _ = self.forward(obs, return_belief=False)
        m_logits = self.masked_logits(logits, mask)
        if deterministic:
            actions = m_logits.argmax(dim=-1)
            log_probs = F.log_softmax(m_logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
            return actions, log_probs
        if temperature != 1.0:
            m_logits = m_logits / temperature
        probs = F.softmax(m_logits, dim=-1)
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        log_probs = F.log_softmax(m_logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
        return actions, log_probs


class CaboOracleCritic(nn.Module):
    """Perfect-information Critic (PerfectDou-style) using obs + oracle state (v5 + v4/v3/v2 compat)."""

    def __init__(self, hidden_dim: int = 512, obs_version: str = "v5_1644", enable_pair_features: bool = False):
        super().__init__()
        self.obs_version = obs_version
        self.enable_pair_features = bool(enable_pair_features)
        self.register_buffer("rank_vals", torch.arange(NUM_CARD_VALUES, dtype=torch.float32), persistent=False)
        if obs_version == "v1_960":
            obs_dim = 960
        elif obs_version == "v2_964":
            obs_dim = 964
        elif obs_version == "v3_1260":
            obs_dim = 1260
        else:
            obs_dim = OBS_DIM
        extra = 3 if self.enable_pair_features else 0
        self.net = nn.Sequential(
            nn.Linear(obs_dim + ORACLE_DIM + extra, hidden_dim),
            nn.SiLU(),
            ResBlock(hidden_dim),
            ResBlock(hidden_dim),
            ResBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.zeros_(self.net[-1].bias)

    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: torch.device | str) -> "CaboOracleCritic":
        sd = ckpt["critic"]
        in_dim = int(sd["net.0.weight"].shape[1])
        hid = int(sd["net.0.weight"].shape[0])
        pair_f = False
        if in_dim == 960 + ORACLE_DIM:
            ver = "v1_960"
        elif in_dim == 964 + ORACLE_DIM:
            ver = "v2_964"
        elif in_dim == 1260 + ORACLE_DIM:
            ver = "v3_1260"
        elif in_dim == 1260 + ORACLE_DIM + 3:
            ver = "v3_1260"
            pair_f = True
        elif in_dim == OBS_DIM + ORACLE_DIM + 3:
            ver = "v5_1644"
            pair_f = True
        else:
            ver = "v5_1644"
        m = cls(hidden_dim=hid, obs_version=ver, enable_pair_features=pair_f).to(device)
        m.load_state_dict(sd)
        m.eval()
        return m

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
        if self.obs_version != "v5_1644":
            obs = slice_obs_to_legacy(obs, self.obs_version)
        if self.enable_pair_features:
            B = obs.shape[0]
            has_dtop = obs[:, 24:25]
            dtop_oh = obs[:, 25:39] * has_dtop
            s_start = GLOBAL_DIM + CARD_COUNT_DIM + NUM_PLAYERS * PLAYER_SUMMARY_DIM
            sf_dim = SLOT_FEAT_DIM if self.obs_version == "v5_1644" else 22
            own_k_oh = obs[:, s_start : s_start + MAX_HAND_SIZE * sf_dim].view(B, MAX_HAND_SIZE, sf_dim)[:, :, 2:16]
            own_rank_cnt = own_k_oh.sum(dim=1)
            rv = self.rank_vals.to(dtype=obs.dtype)
            m_dtop = (own_k_oh * dtop_oh.unsqueeze(1)).sum(dim=-1)
            has_dtop_pair = m_dtop.max(dim=-1, keepdim=True).values
            dtop_pair_rank = ((dtop_oh * (own_rank_cnt >= 0.5).float()) * (rv / 13.0)).sum(dim=-1, keepdim=True)
            max_pair_sum = (((own_rank_cnt >= 1.5).float() * own_rank_cnt * rv) / 36.0).max(dim=-1, keepdim=True).values
            return self.net(torch.cat([obs, oracle, has_dtop_pair, dtop_pair_rank, max_pair_sum], dim=-1)).squeeze(-1)
        return self.net(torch.cat([obs, oracle], dim=-1)).squeeze(-1)


def upgrade_v4_to_v5_zero_init(
    v4_ckpt: dict,
    device: torch.device | str,
) -> tuple[CaboActorBeliefNet, CaboOracleCritic, dict]:
    """Zero-Init Weight Surgery: expand a trained v4 (1260-dim) Actor + OracleCritic to v5 (1644-dim)
    with exact 0.0 weights on the newly added Card Passport & Swap-actor_slot columns -> bit-for-bit
    identical predictions at Step 0 with zero regression!"""
    cfg = dict(v4_ckpt["model_cfg"])
    cfg["obs_version"] = "v5_1644"
    actor_v5 = CaboActorBeliefNet(**cfg).to(device)

    sd4 = v4_ckpt["actor"]
    sd5 = actor_v5.state_dict()
    for k, v in sd4.items():
        if k == "slot_in.weight":
            # v4: [d_slot, 22 + 26 + 3 = 51] -> v5: [d_slot, 34 + 26 + 3 = 63]
            w = torch.zeros_like(sd5[k])
            w[:, :22] = v[:, :22]
            # cols 22..33 (12 new Card Passport dims) stay exact 0.0!
            w[:, SLOT_FEAT_DIM:] = v[:, 22:]
            sd5[k] = w
        elif k == "hist_in.weight":
            # v4: [d_hist, 16] -> v5: [d_hist, 17]
            w = torch.zeros_like(sd5[k])
            w[:, :16] = v[:, :16]
            # col 16 (actor_slot) stays exact 0.0!
            sd5[k] = w
        else:
            sd5[k] = v.clone()
    actor_v5.load_state_dict(sd5)

    c_hid = int(v4_ckpt.get("critic_hidden", 448))
    c_pair = bool(v4_ckpt.get("critic_pair_features", True))
    critic_v5 = CaboOracleCritic(hidden_dim=c_hid, obs_version="v5_1644", enable_pair_features=c_pair).to(device)
    csd4 = v4_ckpt["critic"]
    csd5 = critic_v5.state_dict()
    for k, v in csd4.items():
        if k == "net.0.weight":
            w = torch.zeros_like(csd5[k])
            # Global + Player summary: [0..216] identical
            w[:, :216] = v[:, :216]
            # 30 slots: copy 22 base dims, leave 12 new Card Passport dims at 0.0
            for s_i in range(NUM_SLOTS_TOTAL):
                w[:, 216 + s_i * SLOT_FEAT_DIM : 216 + s_i * SLOT_FEAT_DIM + 22] = v[
                    :, 216 + s_i * 22 : 216 + (s_i + 1) * 22
                ]
            # 24 hist steps: copy 16 base dims, leave actor_slot col at 0.0
            h4_off = 216 + NUM_SLOTS_TOTAL * 22  # 876
            h5_off = 216 + NUM_SLOTS_TOTAL * SLOT_FEAT_DIM  # 1236
            for h_i in range(HISTORY_LEN):
                w[:, h5_off + h_i * HIST_FEAT_DIM : h5_off + h_i * HIST_FEAT_DIM + 16] = v[
                    :, h4_off + h_i * 16 : h4_off + (h_i + 1) * 16
                ]
            # Oracle + optional pair summary tail
            w[:, OBS_DIM:] = v[:, 1260:]
            csd5[k] = w
        else:
            csd5[k] = v.clone()
    critic_v5.load_state_dict(csd5)
    return actor_v5, critic_v5, cfg


def upgrade_v5_to_v6_zero_init(
    v5_ckpt: dict, device: torch.device | str, bloat_init_bias: float = -3.0
) -> tuple[CaboActorBeliefNet, CaboOracleCritic, dict]:
    """Zero-Init Action-Head Surgery: expand v5 (41-act) -> v6 (43-act with ACT_BLOAT_2/3) with ~0 regression!"""
    cfg = dict(v5_ckpt["model_cfg"])
    cfg["obs_version"] = "v5_1644"
    cfg["enable_bloat_actions"] = True
    actor_v6 = CaboActorBeliefNet(**cfg).to(device)

    sd5 = v5_ckpt["actor"]
    sd6 = actor_v6.state_dict()
    for k, v in sd5.items():
        sd6[k] = v.clone()
    nn.init.zeros_(sd6["bloat_head.2.weight"])
    nn.init.constant_(sd6["bloat_head.2.bias"], bloat_init_bias)
    actor_v6.load_state_dict(sd6)

    critic_v6 = CaboOracleCritic.from_checkpoint(v5_ckpt, device)
    critic_v6.train()
    return actor_v6, critic_v6, cfg


class CaboMatchBoundaryCritic(nn.Module):
    """Symmetric round-boundary critic estimating expected remaining match return
    from (rel_cum_scores, rel_reset_avail, rel_next_starter, max_cum_score).
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MATCH_STATE_DIM, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, match_feats: torch.Tensor) -> torch.Tensor:
        return self.net(match_feats).squeeze(-1)
