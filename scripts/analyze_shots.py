"""Where fired bullets end up, for a scripted policy or a trained run, on held-out ``test`` episodes.

Each bullet ends on a body (enemy or ally), leaves the arena or hits cover.
``no_target`` marks shots fired with no enemy on the aim ray. Read-only: the
engine is observed, never changed.

    python scripts/analyze_shots.py --out docs/results/dev/shot_outcomes.json \
        --policy 3:heuristic_calibrated --policy 4:runs/final/stage4/s4_harl_mappo_bc/seed_0
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import numpy as np

import dotshot.core.engine as engine_module
from benchmarks.eval.marl_eval import episode_seeds
from dotshot.core.arena import has_line_of_sight
from dotshot.envs.multi_agent import DotShotParallelEnv

FIRED: list = []


class _TrackedProjectile(engine_module.Projectile):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        FIRED.append(self)


def _outcome(engine, bullet) -> str:
    cfg = engine.cfg
    if not (0 <= bullet.x <= cfg.width and 0 <= bullet.y <= cfg.height):
        return "left_arena"
    prev = (bullet.x - bullet.dx * bullet.speed, bullet.y - bullet.dy * bullet.speed)
    return "body" if has_line_of_sight(*prev, bullet.x, bullet.y, cfg.obstacles) else "cover"


def shot_outcomes(policy, stage: int, n_episodes: int) -> dict:
    env = DotShotParallelEnv(stage=stage)
    shots = []  # (outcome, had a target on the aim ray)
    engine_module.Projectile, original = _TrackedProjectile, engine_module.Projectile
    try:
        for seed in episode_seeds("test", n_episodes):
            obs, _ = env.reset(seed=seed)
            policy.reset(env)
            engine, pending = env.engine, []
            tick = type(engine)._tick

            def traced(actions, engine=engine, pending=pending):
                result = tick(engine, actions)
                pending.extend(FIRED)
                FIRED.clear()
                for bullet in [b for b in pending if not b.active]:
                    shots.append((_outcome(engine, bullet), bullet.target_uid is not None))
                    pending.remove(bullet)
                return result

            engine._tick = traced
            while True:
                obs, _, terms, truncs, _ = env.step(policy.act(env, obs))
                if any(terms.values()) or any(truncs.values()):
                    break
            del engine._tick
    finally:
        engine_module.Projectile = original

    def pct(rows, outcome="body"):
        return round(100 * sum(r[0] == outcome for r in rows) / len(rows), 1) if rows else None

    targeted = [s for s in shots if s[1]]
    untargeted = [s for s in shots if not s[1]]
    return {
        "stage": stage,
        "episodes": n_episodes,
        "split": "test",
        "shots_per_episode": round(len(shots) / n_episodes, 1),
        "hit_pct": pct(shots),
        "left_arena_pct": pct(shots, "left_arena"),
        "cover_pct": pct(shots, "cover"),
        "no_target_pct": round(100 * len(untargeted) / len(shots), 1),
        "hit_pct_with_target": pct(targeted),
        "hit_pct_without_target": pct(untargeted),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", action="append", required=True, help="STAGE:scripted_name or STAGE:run_dir")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from benchmarks.runners.run_marl_baselines import POLICIES

    results = {}
    for spec in args.policy:
        stage, source = spec.split(":", 1)
        if source in POLICIES:
            policy = POLICIES[source](seed=0)
        else:
            from benchmarks.official.load_policy import load_policy

            policy = load_policy(source)[0]
        results[spec] = shot_outcomes(policy, int(stage), args.episodes)
        print(spec, json.dumps(results[spec]), flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
