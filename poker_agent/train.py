"""Self-play training with PPO: ``python -m poker_agent.train --minutes 15``

The agent plays every seat at thousands of tables. At some tables it faces an earlier version of
itself instead, which keeps it from forgetting how to beat old strategies. Everything goes to
``runs/<name>/``:

    config.json      settings of the run
    metrics.jsonl    one line of statistics per report
    latest.pt        full training state, for --resume
    milestones/      at each milestone: the agent (.pt) and its recorded gameplay (.json)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import huber_loss

from poker_env import Rules, VecPoker

from .bots import BOTS, TITLES
from .evaluate import evaluate
from .model import Agent, autocast_context, masked_log_probs
from .snapshots import opening_chart, record_hands

RUNS = Path("runs")
MILESTONES = [0] + [m * 10**e for e in range(4, 12) for m in (1, 3)]  # hands: 0, 10K, 30K, 100K...
STOP = "STOP"  # creating this file in the run folder ends training cleanly
RUNNING = "RUNNING"  # touched while training, so that the UI and a second trainer can tell


def env_threads(tables: int) -> int:
    """Threads for the training tables, a quarter of VecPoker's own choice. Training mostly waits for
    the GPU, so more threads don't speed it up; they double the CPU time, and slow it down when
    other programs need the cores."""
    return max(1, tables // 1024)


def is_running(folder: Path) -> bool:
    try:
        return time.time() - (folder / RUNNING).stat().st_mtime < 60
    except FileNotFoundError:
        return False


@dataclass
class Config:
    name: str = "heads-up"
    hands: int = 50_000_000
    minutes: float = 0.0  # 0 = no time limit
    tables: int = 4096
    steps: int = 64  # decisions per table between updates
    carry: int = 32  # steps kept for hands still running at an update; longer hands are skipped
    epochs: int = 2
    batch: int = 16384
    lr: float = 3e-4
    clip: float = 0.2
    max_kl: float = 0.03  # stop an update early when the policy has moved this far
    gae: float = 0.95
    entropy: float = 0.03  # exploration bonus, shrinking to entropy_end over the run
    entropy_end: float = 0.003
    past_tables: float = 0.25  # share of tables against an earlier version
    past_every: int = 500_000  # hands between additions to the pool of earlier versions
    past_size: int = 12
    report_every: int = 10  # updates
    evaluate_every: float = 60.0  # seconds
    width: int = 512
    history: int = 12
    raise_sizes: tuple[float, ...] = (0.5, 1.0, 2.0)
    seed: int = 0
    device: str = ""


def advantages(values, rewards, done, seat, gae):
    """Generalised advantage estimates for hands with interleaved players.

    ``values``, ``done`` and ``seat`` are (steps, tables), ``rewards`` is (steps, tables, players).
    Each player's decisions within a hand form one episode, rewarded when the hand ends. Returns
    the advantages and which decisions belong to a finished hand; the others are meaningless.
    """
    steps, tables, players = rewards.shape
    ahead = torch.zeros(tables, players, device=values.device)  # value of the player's next decision
    trace = torch.zeros_like(ahead)
    finished = torch.zeros(tables, dtype=torch.bool, device=values.device)
    adv, complete = torch.zeros_like(values), torch.zeros_like(done)
    rows = torch.arange(tables, device=values.device)
    for t in range(steps - 1, -1, -1):
        over = done[t, :, None]
        ahead = torch.where(over, rewards[t], ahead)
        trace = torch.where(over, 0.0, trace)
        finished = finished | done[t]
        p = seat[t]
        a = ahead[rows, p] - values[t] + gae * trace[rows, p]
        adv[t], complete[t] = a, finished
        ahead[rows, p], trace[rows, p] = values[t], a
    return adv, complete


def finished_hands(done):
    """Which decisions of (steps, tables) belong to a hand that ends within these steps."""
    return done.flip(0).cummax(0).values.flip(0)


class Trainer:
    def __init__(self, rules: Rules, config: Config, resume: bool = False):
        self.rules, self.c = rules, config
        c = config
        if not re.fullmatch(r"[\w][\w .-]{0,60}", c.name) or c.name.endswith((".", " ")):
            raise ValueError("run names use letters, digits, spaces, dots, dashes and underscores")
        self.dir = RUNS / c.name
        self.milestone_dir = self.dir / "milestones"
        latest = self.dir / "latest.pt"
        if resume and not latest.exists():
            raise FileNotFoundError(f"nothing to resume in {self.dir}")
        if not resume and (self.dir / "config.json").exists():
            raise FileExistsError(f"{self.dir} already exists: pass --resume or another --name")
        if is_running(self.dir):
            raise RuntimeError(f"{self.dir} is already being trained")
        torch.manual_seed(c.seed)
        self.hands = self.updates = 0
        self.elapsed = 0.0
        self.achieved: list[str] = []
        self.past: list[dict] = []
        if resume:
            self.agent, saved = Agent.load(latest, c.device or None, with_extra=True)
            if self.agent.rules != rules:
                raise ValueError("cannot resume with different rules")
        else:
            self.agent = Agent(rules, c.raise_sizes, c.history, c.width, c.device or None)
        self.device = self.agent.device
        self.critic = self.agent.make_critic()
        self.optimizer = torch.optim.Adam(
            [*self.agent.net.parameters(), *self.critic.parameters()], lr=c.lr, eps=1e-5)
        if resume:
            self.critic.load_state_dict(saved["critic"])
            self.optimizer.load_state_dict(saved["optimizer"])
            for key in ("hands", "updates", "elapsed", "achieved", "past"):
                setattr(self, key, saved[key])
            self.past = [{k: v.to(self.device) for k, v in sd.items()} for sd in self.past]
        self.next_past = (self.hands // c.past_every + 1) * c.past_every
        self.rival = self.agent.copy()
        self.milestone_dir.mkdir(parents=True, exist_ok=True)
        (self.dir / STOP).unlink(missing_ok=True)
        (self.dir / "config.json").write_text(json.dumps(
            {**asdict(c), "rules": json.loads(rules.to_json())}, indent=2), encoding="utf-8")

        seed = c.seed + self.updates  # fresh cards after resuming
        self.env = VecPoker(rules, c.tables, seed=seed, copy=False,
                            threads=env_threads(c.tables), **self.agent.env_options)
        self.rng = np.random.default_rng(seed)
        self._allocate()

    def _allocate(self):
        c, n, d = self.c, self.rules.num_players, self.device
        shape = (c.carry + c.steps, c.tables)
        hidden = 52 * (n - 1 + self.rules.boards)
        self.obs = torch.zeros(*shape, self.agent.obs_size, device=d)
        self.hidden = torch.zeros(*shape, hidden, dtype=torch.bool, device=d)
        self.mask = torch.ones(*shape, self.agent.num_actions, dtype=torch.bool, device=d)
        self.action = torch.zeros(shape, dtype=torch.long, device=d)
        self.logp = torch.zeros(shape, device=d)
        self.seat = torch.zeros(shape, dtype=torch.long, device=d)
        self.reward = torch.zeros(*shape, n, device=d)
        self.done = torch.zeros(shape, dtype=torch.bool, device=d)
        self.todo = torch.zeros(shape, dtype=torch.bool, device=d)  # decisions still to learn from
        # At the first tables one fixed seat learns and an earlier version plays the others.
        self.num_past = round(c.tables * c.past_tables)
        self.learner = torch.arange(self.num_past, device=d) % n
        self.out = self.env.reset()

    @torch.no_grad()
    def collect(self) -> int:
        """Play ``steps`` decisions per table. Returns the number of hands finished."""
        c, d, k = self.c, self.device, self.num_past
        for x in (self.obs, self.hidden, self.mask, self.action, self.logp, self.seat, self.reward,
                  self.done, self.todo):
            x[: c.carry] = x[c.steps :].clone()
        if self.past and k:
            self.rival.net.load_state_dict(self.past[self.rng.integers(len(self.past))])
        hands = 0
        for t in range(c.carry, c.carry + c.steps):
            obs, mask, seat = self.obs[t], self.mask[t], self.seat[t]
            obs.copy_(torch.from_numpy(self.out.obs))
            mask.copy_(torch.from_numpy(self.out.mask))
            seat.copy_(torch.from_numpy(self.out.seat))
            if self.past and k:
                todo = self.todo[t]
                todo.fill_(True)
                todo[:k] = seat[:k] == self.learner
                with autocast_context(d):
                    lp = masked_log_probs(self.agent.net(obs), mask)
                    rp = masked_log_probs(self.rival.net(obs[:k]), mask[:k])
                lp_mix = lp.clone()
                lp_mix[:k] = torch.where(todo[:k, None], lp[:k], rp)
                action = torch.multinomial(lp_mix.exp(), 1).squeeze(1)
                action = torch.where(seat >= 0, action, 1)
                logp = torch.where(todo, lp.gather(1, action[:, None]).squeeze(1), 0.0)
            else:
                self.todo[t].fill_(True)
                with autocast_context(d):
                    lp = masked_log_probs(self.agent.net(obs), mask)
                action = torch.multinomial(lp.exp(), 1).squeeze(1)
                action = torch.where(seat >= 0, action, 1)
                logp = lp.gather(1, action[:, None]).squeeze(1)
            self.action[t] = action
            self.logp[t] = logp
            self.hidden[t].copy_(torch.from_numpy(self.env.privileged(dtype=np.bool_)))
            self.out = self.env.step(action.cpu().numpy())
            self.reward[t].copy_(torch.from_numpy(self.out.rewards))
            self.reward[t].mul_(self.reward_scale)
            self.done[t].copy_(torch.from_numpy(self.out.done))
            hands += int(self.out.done.sum())
        return hands

    @property
    def reward_scale(self) -> float:
        return 0.1 / self.rules.effective_min_bet

    @property
    def progress(self) -> float:
        c = self.c
        by_time = self.elapsed / (60 * c.minutes) if c.minutes else 0
        return min(1.0, max(self.hands / c.hands, by_time))

    def learn(self) -> dict:
        c = self.c
        shape = self.done.shape
        obs, hidden = self.obs.flatten(0, 1), self.hidden.flatten(0, 1)
        # Only finished hands are learned from, once each, so only they need the critic's opinion.
        need = finished_hands(self.done)
        k = self.num_past
        # When the first earlier version joins in mid-hand, its seat has decisions of both kinds and
        # the learned ones build on the others: judge all of them that once.
        if not (self.past and k and (self.todo[:, :k] & (self.seat[:, :k] != self.learner[None, :])).any()):
            need &= self.todo
        need_idx = need.flatten().nonzero().squeeze(1)
        values = torch.zeros(obs.shape[0], device=self.device)
        with torch.no_grad(), autocast_context(self.device):
            if len(need_idx) == obs.shape[0]:
                values = torch.cat([
                    self.critic(o, h.float()).float().squeeze(1)
                    for o, h in zip(obs.split(65536), hidden.split(65536))
                ])
            elif len(need_idx):
                values[need_idx] = torch.cat([
                    self.critic(o, h.float()).float().squeeze(1)
                    for o, h in zip(obs[need_idx].split(65536), hidden[need_idx].split(65536))
                ])
        values = values.view(shape)
        adv, complete = advantages(values, self.reward, self.done, self.seat, c.gae)
        index = (complete & self.todo).flatten().nonzero().squeeze(1)
        self.todo &= ~complete
        if not len(index):
            self.updates += 1
            return {}
        target, adv, old = (values + adv).flatten(), adv.flatten(), self.logp.flatten()
        mask, action = self.mask.flatten(0, 1), self.action.flatten()
        mean, std = adv[index].mean(), adv[index].std(unbiased=False) + 1e-6
        explained = 1 - (target[index] - values.flatten()[index]).var(unbiased=False) / (
            target[index].var(unbiased=False) + 1e-9)

        bonus = c.entropy * (c.entropy_end / c.entropy) ** self.progress
        for group in self.optimizer.param_groups:
            group["lr"] = c.lr * (1 - 0.7 * self.progress)
        stats, stop = [], False
        for _ in range(c.epochs):
            for b in index[torch.randperm(len(index), device=self.device)].split(c.batch):
                with autocast_context(self.device):
                    logits = self.agent.net(obs[b])
                    value = self.critic(obs[b], hidden[b].float()).squeeze(1)
                logps = masked_log_probs(logits, mask[b])
                logp = logps.gather(1, action[b, None]).squeeze(1)
                entropy = -(logps.exp() * logps.masked_fill(~mask[b], 0)).sum(1).mean()
                ratio, a = (logp - old[b]).exp(), (adv[b] - mean) / std
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                value_loss = huber_loss(value.float(), target[b])
                with torch.no_grad():
                    kl = (ratio - 1 - (logp - old[b])).mean()
                if kl > c.max_kl:
                    stop = True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                (policy_loss - bonus * entropy + 0.5 * value_loss).backward()
                for net in (self.agent.net, self.critic):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                self.optimizer.step()
                stats.append(torch.stack((entropy.detach(), value_loss.detach(), kl)))
            if stop:
                break
        self.updates += 1
        if not stats:
            return {}
        entropy, value_loss, kl = torch.stack(stats).mean(0).tolist()
        if not np.isfinite([entropy, value_loss, kl]).all():
            raise FloatingPointError("training diverged: try a lower --lr")
        return {"entropy": entropy, "value_loss": value_loss, "kl": kl,
                "explained": explained.item(), "decisions": len(index)}

    # ---- reports, evaluation, milestones ----

    def evaluate(self, hands: int = 16384) -> dict:
        """bb/100 and margin of error against every bot, on cards never used for training."""
        deals = hands // self.rules.num_players
        return {name: evaluate(self.agent, bot, self.rules, self.agent.env_options, deals,
                               seed=1_000_003 + self.updates) for name, bot in BOTS.items()}

    def log(self, **line):
        line = {"hands": self.hands, "seconds": round(self.elapsed, 1), **line}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def save(self):
        self.agent.save(self.dir / "latest.pt", critic=self.critic.state_dict(),
                        optimizer=self.optimizer.state_dict(), hands=self.hands,
                        updates=self.updates, elapsed=self.elapsed, achieved=self.achieved,
                        past=self.past)

    def milestone(self, title: str, results: dict):
        """Save the agent and a recording of how it plays right now."""
        number = len(list(self.milestone_dir.glob("*.json")))
        stem = self.milestone_dir / f"{number:03d}"
        self.agent.save(stem.with_suffix(".pt"))
        data = {"title": title, "hands": self.hands, "seconds": round(self.elapsed, 1),
                "results": results, "opening": opening_chart(self.agent),
                "games": {"against itself": record_hands(self.agent),
                          "against the equity bot": record_hands(self.agent, BOTS["equity"])}}
        temporary = stem.with_suffix(".part")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(stem.with_suffix(".json"))
        print(f"  milestone {number}: {title}", flush=True)

    def check_milestones(self, results=None):
        """Hand counts, and the first time each bot is beaten, confirmed on fresh hands."""
        titles = []
        passed = [m for m in MILESTONES if m <= self.hands and f"{m}" not in self.achieved]
        if passed:
            self.achieved += [f"{m}" for m in passed]
            titles.append(f"{passed[-1]:,} hands" if passed[-1] else "Untrained")
            results = results or self.evaluate()
        for name, (won, margin) in (results or {}).items():
            if f"beats {name}" in self.achieved or won <= margin or not self.hands:
                continue
            # With many checks one will look good by luck: confirm on four times as many new hands.
            won, margin = evaluate(self.agent, BOTS[name], self.rules, self.agent.env_options,
                                   65536 // self.rules.num_players, seed=2_000_003 + self.updates)
            if won > margin:
                self.achieved.append(f"beats {name}")
                titles.append(f"beats the {TITLES[name]} bot")
        if titles:
            title = ", ".join(titles)
            self.milestone(title[0].upper() + title[1:], results)
        return results

    def run(self):
        beat = self.dir / RUNNING
        beat.touch()
        try:
            self._run(beat)
        finally:
            beat.unlink(missing_ok=True)

    def _run(self, beat):
        c = self.c
        print(f"{self.dir}: {self.rules.num_players} players, {c.tables} tables, {self.device}", flush=True)
        results = self.check_milestones()
        if results and not self.hands:
            self.log(results=results)
        clock = report = checked = time.perf_counter()
        since = self.hands
        reason = "finished"
        while self.progress < 1:
            if (self.dir / STOP).exists():
                reason = "stopped"
                break
            beat.touch()
            self.hands += self.collect()
            stats = self.learn()
            now = time.perf_counter()
            self.elapsed += now - clock
            clock = now
            if self.hands >= self.next_past:
                self.next_past += c.past_every
                self.past.append({k: v.clone() for k, v in self.agent.net.state_dict().items()})
                if len(self.past) > c.past_size:  # thin out, keeping old and new versions alike
                    del self.past[self.rng.integers(len(self.past) - 1)]
            results = None
            if now - checked > c.evaluate_every:
                results = self.evaluate()
                checked = time.perf_counter()
            evaluated = self.check_milestones(results)
            if self.updates % c.report_every == 0 or evaluated:
                speed = (self.hands - since) / max(1e-6, now - report)
                report, since = now, self.hands
                self.log(**{k: round(v, 5) for k, v in stats.items()}, hands_per_second=round(speed),
                         **({"results": evaluated} if evaluated else {}))
                if evaluated:
                    self.save()
                    scores = "  ".join(f"{k} {v:+.0f} (+/-{e:.0f})" for k, (v, e) in evaluated.items())
                    print(f"{self.hands:>12,} hands {self.elapsed:6.0f}s  {scores}", flush=True)
        if self.hands:
            beat.touch()
            results = self.evaluate(65536)
            self.milestone(f"{reason.capitalize()} at {self.hands:,} hands", results)
            self.log(results=results)
        self.save()
        (self.dir / STOP).unlink(missing_ok=True)
        print(f"{reason} after {self.hands:,} hands", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a poker agent by self-play.")
    for f in fields(Config):
        option = "--" + f.name.replace("_", "-")
        if f.name == "raise_sizes":
            parser.add_argument(option, type=float, nargs="*", default=None,
                                help=f"pot fractions (default {f.default})")
        else:
            parser.add_argument(option, type=type(f.default), default=None, help=f"default {f.default}")
    parser.add_argument("--rules", help="JSON file written by Rules.to_json()")
    parser.add_argument("--players", type=int, help="players at the table (default 2)")
    parser.add_argument("--stack", type=int, help="starting stack in big blinds (default 100)")
    parser.add_argument("--resume", action="store_true", help="continue runs/<name>")
    args = vars(parser.parse_args(argv))
    rules_file, players, stack, resume = (args.pop(k) for k in ("rules", "players", "stack", "resume"))
    given = {k: tuple(v) if k == "raise_sizes" else v for k, v in args.items() if v is not None}
    if resume:
        run_name = given.get("name", Config.name)
        if not re.fullmatch(r"[\w][\w .-]{0,60}", run_name) or run_name.endswith((".", " ")):
            parser.error("run names use letters, digits, spaces, dots, dashes and underscores")
        saved = json.loads((RUNS / run_name / "config.json").read_text("utf-8"))
        rules = Rules(**saved.pop("rules"))
        saved["raise_sizes"] = tuple(saved["raise_sizes"])
        if rules_file or players or stack:
            parser.error("--resume keeps the rules of the run")
        given = {**saved, **given}
    else:
        rules = (Rules.from_json(Path(rules_file).read_text("utf-8")) if rules_file
                 else Rules(num_players=2, starting_stack=1000))
        if players:
            rules = rules.replace(num_players=players)
        if stack:
            rules = rules.replace(starting_stack=stack * rules.effective_min_bet)
    Trainer(rules, Config(**given), resume).run()


if __name__ == "__main__":
    main()
