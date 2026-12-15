"""Local Web UI server for playing 5-player 100-Point Cabo against the trained RL AI."""

from __future__ import annotations

import argparse
import errno
import webbrowser
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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
    ACT_DISCARD_OR_SKIP,
    ACT_DRAW_DECK,
    ACT_DRAW_DISCARD,
    ACT_MULTI_MATCH,
    ACT_OPP_SLOT_BASE,
    ACT_OWN_SLOT_BASE,
    ACT_STACK_SLOT_BASE,
    ACT_STACK_SLOT_END,
    DECK_SIZE,
    EMPTY_SLOT,
    MAX_HAND_SIZE,
    NUM_PLAYERS,
    PHASE_MULTI_SELECT,
    PHASE_PEEK,
    PHASE_RESOLVE_DRAWN,
    PHASE_SPY,
    PHASE_SWAP_OPP,
    PHASE_SWAP_OWN,
    PHASE_TURN_START,
    decode_opp_slot_action,
)
from cabo.search import BeliefLookaheadAgent

HTML_PATH = Path(__file__).parent / "web" / "index.html"


def describe_action_zh(env_before: dict[str, Any], action: int, actor_name: str, env_after: CaboRefEnv) -> str:
    phase = env_before["phase"]
    if action == ACT_CABO:
        return f"🔥 {actor_name} 喊出了 CABO！其余玩家各剩最后 1 回合"
    if action == ACT_DRAW_DECK:
        return f"{actor_name} 从牌堆摸了一张暗牌"
    if action == ACT_DRAW_DISCARD:
        return f"{actor_name} 从弃牌堆拿走了 [{env_before['discard_top']}]"
    if action == ACT_DISCARD_OR_SKIP:
        if phase == PHASE_RESOLVE_DRAWN:
            d = env_before["drawn_card"]
            pow_txt = ""
            if d in (7, 8):
                pow_txt = "（触发 Peek 看自己）"
            elif d in (9, 10):
                pow_txt = "（触发 Spy 偷看对手）"
            elif d in (11, 12):
                pow_txt = "（触发 Swap 盲换）"
            return f"{actor_name} 弃掉了摸到的 [{d}]{pow_txt}"
        return f"{actor_name} 选择跳过技能"
    if ACT_OWN_SLOT_BASE <= action < ACT_OWN_SLOT_BASE + MAX_HAND_SIZE:
        s = action - ACT_OWN_SLOT_BASE
        if phase == PHASE_RESOLVE_DRAWN:
            discarded = env_after._discard_top()
            src = "弃牌堆牌" if env_before["drawn_from_discard"] else "暗牌"
            return f"{actor_name} 用{src}替换了自己的槽位 {s}，弃出 [{discarded}]"
        if phase == PHASE_MULTI_SELECT:
            return f"{actor_name} 选中自己槽位 {s} 准备同点数消除"
        if phase == PHASE_PEEK:
            return f"👁 {actor_name} 发动 Peek 查看了自己的槽位 {s}"
        if phase == PHASE_SWAP_OWN:
            return f"{actor_name} 选择给出自己槽位 {s} 准备盲换"
    if action == ACT_MULTI_MATCH:
        if phase == PHASE_RESOLVE_DRAWN:
            return f"{actor_name} 发起多张同点数消除..."
        # Check last history event
        last_ev = int(env_after.history[-1, 1])
        if last_ev == 4:  # EVT_MULTI_OK
            cval = int(env_after.history[-1, 2])
            nc = int(env_after.history[-1, 3])
            return f"✨ {actor_name} 多张同点数消除成功！弃出 {nc} 张 [{cval}]"
        nc = int(env_after.history[-1, 3])
        extra = "并额外盲摸 1 张惩罚牌（共 +2 张）" if nc >= 3 else "并保留摸牌（+1 张）"
        return f"💥 {actor_name} 亮出 {nc} 张不同牌触发惩罚！翻开的牌全部公开{extra}"
    if ACT_OPP_SLOT_BASE <= action < ACT_STACK_SLOT_BASE:
        rel, s = decode_opp_slot_action(action)
        p = env_before["current_player"]
        tgt = (p + rel) % NUM_PLAYERS
        tgt_name = "你" if tgt == 0 else f"AI-{tgt}"
        if phase == PHASE_SPY:
            return f"🔎 {actor_name} 发动 Spy 偷看了 {tgt_name} 的槽位 {s}"
        if phase == PHASE_SWAP_OPP:
            return f"⇄ {actor_name} 发动 Swap 将自己的槽位 {env_before['swap_own_slot']} 与 {tgt_name} 的槽位 {s} 盲换！"
    if ACT_STACK_SLOT_BASE <= action < ACT_STACK_SLOT_END:
        cval = int(env_after.history[-1, 2])
        nc = int(env_after.history[-1, 3])
        return f"⚡ {actor_name} 触发原子同点数消除！一次弃出 {nc} 张 [{cval}]"
    if action == ACT_BLOAT_2:
        last_ev = int(env_after.history[-1, 1])
        if last_ev == 4:
            cval = int(env_after.history[-1, 2])
            return f"✨ {actor_name} 亮 2 张意外凑成对子！弃出 2 张 [{cval}]"
        return f"💥 {actor_name} 故意亮 2 张不同牌扩牌（+1 张，准备控分冲 100→50！）"
    if action == ACT_BLOAT_3:
        last_ev = int(env_after.history[-1, 1])
        if last_ev == 4:
            cval = int(env_after.history[-1, 2])
            return f"✨ {actor_name} 亮 3 张意外凑成三同！弃出 3 张 [{cval}]"
        return f"💥 {actor_name} 故意亮 3 张吃重罚扩牌（+2 张：留摸牌 + 盲摸 1 张！）"
    return f"{actor_name} 执行动作 {action}"


class CaboWebGame:
    """Thread-safe game session holding CaboRefEnv and loaded PyTorch RL models."""

    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.lock = threading.Lock()
        self.device = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.checkpoint_path = checkpoint_path

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.update_num = ckpt.get("update", "?")
        self.actor = CaboActorBeliefNet.from_checkpoint(ckpt, self.device)

        self.critic = None
        self.mcritic = None
        self.search_agent = None
        if "critic" in ckpt:
            self.critic = CaboOracleCritic.from_checkpoint(ckpt, self.device)
            if "match_critic" in ckpt:
                self.mcritic = CaboMatchBoundaryCritic(hidden_dim=ckpt.get("match_critic_hidden", 128)).to(self.device)
                self.mcritic.load_state_dict(ckpt["match_critic"])
                self.mcritic.eval()
            self.search_agent = BeliefLookaheadAgent(
                self.actor,
                self.critic,
                self.mcritic,
                device=self.device,
                num_worlds=96,
                rollout_orbits=1,
                max_plies=22,
                prior_weight=0.05,
                opponent_temp=0.25,
            )

        self.use_search = self.search_agent is not None
        self.reveal_all = False
        self.round_history: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self.env = CaboRefEnv()
        self.new_match()

    def new_match(self, seed: int | None = None) -> dict[str, Any]:
        with self.lock:
            self.env = CaboRefEnv(seed=seed)
            self.env.reset_match(start_player=0)
            self.round_history = []
            mode_txt = f"多步信念搜索 ISMCTS ({self.search_agent.num_worlds} 世界)" if self.use_search else "快速直觉网络"
            self.logs = [f"新 100 分 5 人局开始（AI 模式：{mode_txt}）！你已私密查看自己的槽位 0 和槽位 1。"]
            return self._serialize_locked()

    def set_options(
        self,
        use_search: bool | None = None,
        reveal_all: bool | None = None,
        search_worlds: int | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if use_search is not None:
                self.use_search = bool(use_search) and (self.search_agent is not None)
            if reveal_all is not None:
                self.reveal_all = bool(reveal_all)
            if search_worlds is not None and self.search_agent is not None:
                self.search_agent.num_worlds = max(16, min(256, int(search_worlds)))
            return self._serialize_locked()

    def _snapshot_before(self) -> dict[str, Any]:
        return {
            "phase": self.env.phase,
            "current_player": self.env.current_player,
            "discard_top": self.env._discard_top(),
            "drawn_card": self.env.drawn_card,
            "drawn_from_discard": self.env.drawn_from_discard,
            "swap_own_slot": self.env.swap_own_slot,
        }

    def _record_round_if_done(self) -> None:
        if not self.env.done:
            return
        r_entry = {
            "round": int(self.env.round_num),
            "round_scores": [int(x) for x in self.env.final_scores.tolist()],
            "cum_scores": [int(x) for x in self.env.cum_scores.tolist()],
            "hit_100": [bool(x) for x in self.env.last_hit_100.tolist()],
            "cabo_caller": int(self.env.cabo_caller),
        }
        self.round_history.append(r_entry)
        resets = [
            ("你" if p == 0 else f"AI-{p}") for p in range(NUM_PLAYERS) if self.env.last_hit_100[p]
        ]
        msg = f"🏁 第 {self.env.round_num} 小局结束！本局罚分：你 +{self.env.final_scores[0]} | " + " ".join(
            f"AI-{p} +{self.env.final_scores[p]}" for p in range(1, NUM_PLAYERS)
        )
        self.logs.append(msg)
        if resets:
            self.logs.append(f"🎉 触发满 100 归 50 重置：{', '.join(resets)}！")
        if self.env.match_done:
            winners = [
                ("你" if p == 0 else f"AI-{p}")
                for p in range(NUM_PLAYERS)
                if self.env.match_win_shares[p] > 0
            ]
            self.logs.append(f"🏆 100 分整局结算！冠军：{', '.join(winners)}（最低分 {int(self.env.cum_scores.min())}）")
            # Auto-archive completed human matches for post-mortem & future red-teaming
            try:
                log_dir = Path("logs/human_games")
                log_dir.mkdir(parents=True, exist_ok=True)
                out_path = log_dir / f"match_{int(time.time())}.json"
                out_path.write_text(
                    json.dumps(
                        {
                            "checkpoint": self.checkpoint_path,
                            "use_search": self.use_search,
                            "search_worlds": self.search_agent.num_worlds if self.search_agent else 0,
                            "final_cum_scores": [int(x) for x in self.env.cum_scores.tolist()],
                            "winners": winners,
                            "round_history": self.round_history,
                            "logs": self.logs,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def human_action(self, action: int) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.env.current_player != 0:
                return self._serialize_locked()
            mask = self.env.legal_action_mask()
            if not (0 <= action < len(mask)) or not mask[action]:
                raise ValueError(f"Illegal action {action}")
            before = self._snapshot_before()
            self.env.step(action)
            self.logs.append(describe_action_zh(before, action, "你", self.env))
            self._record_round_if_done()
            self.logs = self.logs[-80:]
            return self._serialize_locked()

    @torch.no_grad()
    def ai_step(self) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.env.current_player == 0:
                return self._serialize_locked()
            p = self.env.current_player
            before = self._snapshot_before()
            search_tag = ""
            if self.use_search and self.search_agent is not None:
                action, s_info = self.search_agent.select_action(self.env)
                if s_info.get("method") == "belief_ismcts":
                    search_tag = f" [🧠 {s_info.get('worlds', 0)}世界 {s_info.get('ms', 0):.0f}ms]"
            else:
                mask = self.env.legal_action_mask()
                obs_t = torch.from_numpy(self.env.get_obs(p)).unsqueeze(0).to(self.device)
                mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
                a_t, _ = self.actor.act(obs_t, mask_t, deterministic=True)
                action = int(a_t.item())
            self.env.step(action)
            self.logs.append(describe_action_zh(before, action, f"AI-{p}", self.env) + search_tag)
            self._record_round_if_done()
            self.logs = self.logs[-80:]
            return self._serialize_locked()

    def next_round(self) -> dict[str, Any]:
        with self.lock:
            if self.env.done and not self.env.match_done:
                self.env.start_round()
                starter = "你" if self.env.current_player == 0 else f"AI-{self.env.current_player}"
                self.logs.append(f"🃏 第 {self.env.round_num + 1} 小局开始，由上局最低分 {starter} 先手！")
                self.logs = self.logs[-80:]
            return self._serialize_locked()

    @torch.no_grad()
    def get_hint(self) -> dict[str, Any]:
        with self.lock:
            if self.env.done or self.env.current_player != 0:
                return {"hints": []}
            mask = self.env.legal_action_mask()
            if self.env.phase == PHASE_RESOLVE_DRAWN:
                mask_eval = mask.copy()
                if self.actor.enable_atomic_stack:
                    mask_eval[ACT_MULTI_MATCH] = False
                if not self.actor.enable_bloat_actions:
                    mask_eval[ACT_BLOAT_2] = False
                    mask_eval[ACT_BLOAT_3] = False
                if not mask_eval.any():
                    mask_eval = mask
            else:
                mask_eval = mask
            obs_t = torch.from_numpy(self.env.get_obs(0)).unsqueeze(0).to(self.device)
            mask_t = torch.from_numpy(mask_eval).unsqueeze(0).to(self.device)
            logits, local_v, _ = self.actor(obs_t, return_belief=False)
            raw_probs = F.softmax(self.actor.masked_logits(logits, mask_t), dim=-1).squeeze(0).cpu().numpy()
            legal = np.flatnonzero(mask).tolist()

            # When Multi-Step Belief ISMCTS is active, calibrate selection % across ALL legal actions!
            if self.use_search and self.search_agent is not None:
                best_a, s_info = self.search_agent.select_action(self.env)
                if s_info.get("method") == "belief_ismcts":
                    cands = [int(a) for a in s_info["candidates"]]
                    q_means = [float(x) for x in s_info["q_means"]]
                    sim_scores = s_info["sim_scores"]
                    # Combine Q + clamped prior (same objective as search_agent) -> intuitive softmax %
                    pw = float(self.search_agent.prior_weight)
                    scores = np.array(
                        [q_means[i] + pw * max(float(np.log(max(raw_probs[cands[i]], 1e-8))), -2.8) for i in range(len(cands))],
                        dtype=np.float64,
                    )
                    tau = 0.06
                    exp_s = np.exp((scores - scores.max()) / tau)
                    search_p_cands = exp_s / max(float(exp_s.sum()), 1e-12)

                    # Reserve residual mass for any unevaluated legal actions so all legal moves show honest %
                    cand_set = set(cands)
                    other_legal = [int(a) for a in legal if int(a) not in cand_set]
                    other_mass = min(0.05, float(sum(raw_probs[a] for a in other_legal)))
                    cand_mass = 1.0 - other_mass
                    other_raw_sum = float(sum(raw_probs[a] for a in other_legal))

                    hints: list[dict[str, Any]] = []
                    for i, a in enumerate(cands):
                        hints.append(
                            {
                                "action": a,
                                "prob": round(float(search_p_cands[i] * cand_mass), 4),
                                "raw_prob": round(float(raw_probs[a]), 4),
                                "q": round(q_means[i], 3),
                                "sim_score": sim_scores[i],
                                "searched": True,
                            }
                        )
                    for a in other_legal:
                        p_a = (float(raw_probs[a]) / other_raw_sum * other_mass) if other_raw_sum > 1e-9 else 0.0
                        hints.append(
                            {
                                "action": a,
                                "prob": round(p_a, 4),
                                "raw_prob": round(float(raw_probs[a]), 4),
                                "searched": False,
                            }
                        )
                    hints.sort(key=lambda h: (h["action"] == best_a, h["prob"]), reverse=True)
                    return {
                        "hints": hints,
                        "local_val": round(float(local_v.item()), 3),
                        "search_ms": s_info.get("ms", 0.0),
                        "search_worlds": s_info.get("worlds", 0),
                    }

            ranked = sorted(legal, key=lambda a: float(raw_probs[a]), reverse=True)
            hints = [{"action": int(a), "prob": round(float(raw_probs[a]), 4), "searched": False} for a in ranked]
            return {"hints": hints, "local_val": round(float(local_v.item()), 3)}

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return self._serialize_locked()

    def _serialize_locked(self) -> dict[str, Any]:
        env = self.env
        reveal = self.reveal_all or env.done
        mask = env.legal_action_mask()
        legal_actions = [int(a) for a in np.flatnonzero(mask).tolist()]

        players = []
        for p in range(NUM_PLAYERS):
            slots = []
            for s in range(MAX_HAND_SIZE):
                v = int(env.hands[p, s])
                if v == EMPTY_SLOT:
                    slots.append({"slot": s, "occupied": False})
                else:
                    kv = int(env.known[0, p, s])
                    visible_val = v if reveal else (kv if kv >= 0 else None)
                    slots.append(
                        {
                            "slot": s,
                            "occupied": True,
                            "value": visible_val,
                            "known_by_me": kv >= 0,
                            "is_public": bool(env.is_public[p, s]),
                            "owner_knows": bool(env.known[p, p, s] >= 0),
                            "selected": bool(p == 0 and env.multi_selected[s]),
                            "is_swap_own": bool(p == 0 and env.swap_own_slot == s),
                        }
                    )
            players.append(
                {
                    "id": p,
                    "name": "你 (P0)" if p == 0 else f"AI-{p}",
                    "cum_score": int(env.cum_scores[p]),
                    "reset_available": not bool(env.reset_used[p]),
                    "round_score": int(env.final_scores[p]) if env.final_scores is not None else None,
                    "hit_100": bool(env.last_hit_100[p]) if env.done else False,
                    "match_winner": bool(env.match_win_shares is not None and env.match_win_shares[p] > 0),
                    "match_rank": float(env.match_ranks[p]) + 1.0 if env.match_ranks is not None else None,
                    "slots": slots,
                }
            )

        can_see_drawn = env.has_drawn and (env.current_player == 0 or env.drawn_from_discard or reveal)
        return {
            "round_display": int(env.round_num if env.done else env.round_num + 1),
            "turn_count": int(env.turn_count),
            "deck_remaining": int(DECK_SIZE - env.deck_ptr),
            "discard_top": int(env._discard_top()),
            "discard_len": int(env.discard_len),
            "current_player": int(env.current_player),
            "phase": int(env.phase),
            "cabo_caller": int(env.cabo_caller),
            "cabo_turns_left": int(env.cabo_turns_left),
            "has_drawn": bool(env.has_drawn),
            "drawn_from_discard": bool(env.drawn_from_discard),
            "drawn_card": int(env.drawn_card) if can_see_drawn else None,
            "round_done": bool(env.done),
            "match_done": bool(env.match_done),
            "legal_actions": legal_actions,
            "players": players,
            "round_history": self.round_history,
            "logs": self.logs[-30:],
            "settings": {
                "use_search": self.use_search,
                "search_available": self.search_agent is not None,
                "search_worlds": self.search_agent.num_worlds if self.search_agent is not None else 0,
                "reveal_all": self.reveal_all,
                "checkpoint_update": self.update_num,
                "device": str(self.device),
            },
        }


def make_handler(game: CaboWebGame):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal clean

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                html = HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/state":
                self._send_json(game.get_state())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/api/new_match":
                    self._send_json(game.new_match(seed=data.get("seed")))
                elif self.path == "/api/action":
                    self._send_json(game.human_action(int(data["action"])))
                elif self.path == "/api/ai_step":
                    self._send_json(game.ai_step())
                elif self.path == "/api/next_round":
                    self._send_json(game.next_round())
                elif self.path == "/api/hint":
                    self._send_json(game.get_hint())
                elif self.path == "/api/settings":
                    self._send_json(
                        game.set_options(
                            use_search=data.get("use_search"),
                            reveal_all=data.get("reveal_all"),
                            search_worlds=data.get("search_worlds"),
                        )
                    )
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as e:
                self._send_json({"error": str(e)}, code=400)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Player 100-Pt Cabo Web UI")
    parser.add_argument("--checkpoint", type=str, default="runs/cabo5_100pt_v7/champion_v7.pt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)

    game = CaboWebGame(args.checkpoint, device=args.device)
    handler = make_handler(game)
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as exc:
        if not args.open_browser or exc.errno != errno.EADDRINUSE:
            raise
        server = ThreadingHTTPServer((args.host, 0), handler)
    with server:
        url = f"http://{args.host}:{server.server_port}/"
        print(f"Cabo ({game.device})  {url}", flush=True)
        if args.open_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
