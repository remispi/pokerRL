"""Speed of the environment under a uniformly random policy: ``python benchmark.py``"""

import time

import numpy as np
from numba import njit, prange

from poker_env import VecPoker, holdem, omaha


@njit(parallel=True, cache=True)
def pick(mask, seeds, out):
    for i in prange(len(mask)):
        x = seeds[i]
        x ^= x << np.uint64(13)
        x ^= x >> np.uint64(7)
        x ^= x << np.uint64(17)
        seeds[i] = x
        k = np.int64(x >> np.uint64(33)) % mask[i].sum()
        for a in range(mask.shape[1]):
            if mask[i, a]:
                if k == 0:
                    out[i] = a
                k -= 1


def run(name, rules, tables, threads, seconds=2.0):
    env = VecPoker(rules, tables, seed=0, threads=threads, copy=False)
    seeds = np.random.default_rng(0).integers(1, 2**63, tables).astype(np.uint64)
    actions = np.zeros(tables, dtype=np.int64)
    out = env.reset()
    pick(out.mask, seeds, actions)
    env.step(actions)
    steps = hands = 0
    spent = 0.0
    while spent < seconds:
        pick(out.mask, seeds, actions)
        start = time.perf_counter()
        out = env.step(actions)
        spent += time.perf_counter() - start
        steps += tables
        hands += int(out.done.sum())
    print(f"{name:<22}{tables:>8} tables {env.threads:>3} threads "
          f"{steps / spent / 1e6:8.2f} M steps/s {hands / spent / 1e6:7.2f} M hands/s")


if __name__ == "__main__":
    import os

    cores = os.cpu_count()
    for tables, threads in ((1, 1), (64, 1), (1024, 1), (1024, None), (4096, None),
                            (16384, cores // 2), (16384, cores), (65536, cores)):
        run("hold'em 6-max", holdem(), tables, threads)
    run("hold'em heads-up", holdem(num_players=2), 16384, cores)
    run("pot-limit Omaha 6-max", omaha(), 16384, cores)
