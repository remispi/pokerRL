"""The agent's networks. Treating the four suits alike is built in, so it need not be learned."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from poker_env import Rules
from poker_env.vec_env import obs_layout


class Net(nn.Module):
    """Cards go through a network shared by all suits; everything else is log-scaled."""

    def __init__(self, obs_size: int, planes: int, hidden_planes: int, outputs: int, width: int):
        super().__init__()
        self.card_size = 52 * planes
        ranks = 13 * (planes + hidden_planes)
        self.suit = nn.Sequential(nn.Linear(ranks, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.inp = nn.Linear(ranks + 128 + obs_size - self.card_size, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(),
                          nn.Linear(width, width)) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, outputs))
        nn.init.orthogonal_(self.out[-1].weight, 0.01)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, obs, hidden=None):
        cards = obs[:, : self.card_size]
        if hidden is not None:
            cards = torch.cat((cards, hidden), 1)
        cards = cards.view(len(obs), -1, 13, 4)  # plane, rank, suit
        suits = self.suit(cards.permute(0, 3, 1, 2).flatten(2))
        x = torch.cat((cards.sum(3).flatten(1), suits.sum(1), suits.amax(1),
                       torch.log1p(obs[:, self.card_size :])), 1)
        x = self.inp(x)
        for block in self.blocks:
            x = x + block(x)
        return self.out(x)


def autocast_context(device: torch.device):
    """Use bfloat16 autocast on CUDA when supported; forward ops run fast while losses stay float32."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def masked_log_probs(logits, mask):
    return torch.log_softmax(logits.float().masked_fill(~mask, -1e9), 1)


class Agent:
    """A policy together with the rules and action menu it was trained for."""

    def __init__(self, rules: Rules, raise_sizes=(0.5, 1.0, 2.0), history: int = 12,
                 width: int = 512, device: str | None = None):
        self.rules, self.raise_sizes = rules, tuple(sorted(raise_sizes))
        self.history, self.width = history, width
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.obs_size = obs_layout(rules, history)["history"].stop
        self.num_actions = len(self.raise_sizes) + 3
        self.net = Net(self.obs_size, 1 + rules.boards, 0, self.num_actions, width).to(self.device)

    @property
    def env_options(self) -> dict:
        return {"raise_sizes": self.raise_sizes, "history": self.history}

    def make_critic(self) -> Net:
        """Judges positions knowing all the cards, which removes much of poker's noise. Training only."""
        rules = self.rules
        return Net(self.obs_size, 1 + rules.boards, rules.num_players - 1 + rules.boards, 1,
                   self.width).to(self.device)

    @torch.no_grad()
    def probs(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(obs, device=self.device)
        mask = torch.as_tensor(mask, device=self.device)
        with autocast_context(self.device):
            logits = self.net(obs)
        return masked_log_probs(logits, mask).exp().cpu().numpy()

    @torch.no_grad()
    def act(self, env, out, rng) -> np.ndarray:
        """Sample one action per table (check/call where seat is -1, which means nobody to act)."""
        actions = np.ones(len(out.seat), dtype=np.int64)
        waiting = np.flatnonzero(out.seat >= 0)
        for start in range(0, len(waiting), 16384):  # huge batches would overflow GPU memory
            rows = waiting[start : start + 16384]
            mask = out.mask[rows]
            obs = torch.as_tensor(out.obs[rows], device=self.device)
            with autocast_context(self.device):
                logits = self.net(obs)
            logp = masked_log_probs(logits, torch.as_tensor(mask, device=self.device))
            noise = torch.as_tensor(rng.gumbel(size=mask.shape).astype(np.float32), device=self.device)
            actions[rows] = (logp + noise).argmax(1).cpu().numpy()
        return actions

    def copy(self) -> "Agent":
        twin = Agent(self.rules, self.raise_sizes, self.history, self.width, str(self.device))
        twin.net.load_state_dict(self.net.state_dict())
        return twin

    def save(self, path, **extra):
        """Written to a temporary file first, so that readers never see half a file."""
        path = Path(path)
        data = {"rules": self.rules.to_json(), "raise_sizes": list(self.raise_sizes),
                "history": self.history, "width": self.width, "net": self.net.state_dict(), **extra}
        torch.save(data, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    @classmethod
    def load(cls, path, device=None, with_extra=False):
        data = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(Rules.from_json(data["rules"]), data["raise_sizes"], data["history"],
                    data["width"], device)
        agent.net.load_state_dict(data["net"])
        return (agent, data) if with_extra else agent
