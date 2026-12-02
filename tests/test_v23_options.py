"""v2.3 experiment options. Both are off by default, so v2.2 behaviour is unchanged."""

import numpy as np

from dotshot.core.config import ELEMENT_FIRE, ELEMENT_WATER
from dotshot.core.engine import ALLY_PROJ_FEATS, OBS_DIM, TOP_K_ALLY_PROJECTILES, DotShotEngine
from dotshot.core.entities import Enemy
from dotshot.envs.single_agent import DotShotSingleEnv

FIRE_EAST = {0: np.array([1, 1, 0, ELEMENT_WATER + 1])}


def _engine(**options):
    engine = DotShotEngine(stage=1, env_overrides={"action_repeat": 1, **options})
    engine.reset(seed=0)
    engine.enemies = []
    engine.spawn_timer = 10**6
    return engine


def test_ally_projectiles_are_observed_only_when_enabled():
    assert DotShotSingleEnv(stage=1).observation_space.shape == (OBS_DIM,)
    size = OBS_DIM + TOP_K_ALLY_PROJECTILES * ALLY_PROJ_FEATS
    assert DotShotSingleEnv(stage=1, env_overrides={"ally_projectile_obs": True}).observation_space.shape == (size,)

    plain, seeing = _engine(), _engine(ally_projectile_obs=True)
    for engine in (plain, seeing):
        engine.step(FIRE_EAST)
    obs = seeing.get_local_obs(0)
    np.testing.assert_array_equal(obs[:OBS_DIM], plain.get_local_obs(0))
    slot = obs[OBS_DIM:OBS_DIM + ALLY_PROJ_FEATS]
    assert slot[0] > 0 and slot[2] > 0  # east of the agent, moving east
    assert list(slot[4:7]) == [1.0, 0.0, 0.0] and slot[7] == 1.0 and slot[8] == 1.0
    assert not obs[OBS_DIM + ALLY_PROJ_FEATS:].any()


def _shaping(engine, ticks):
    total = {"aim_shaping": 0.0, "fire_element_credit": 0.0}
    for _ in range(ticks):
        _, _, _, info = engine.step(FIRE_EAST)
        for key in total:
            total[key] = info["reward_components"].get(key, 0.0)
    return total


def test_shaping_on_hit_pays_nothing_until_the_shot_lands():
    for on_hit in (False, True):
        engine = _engine(shaping_on_hit=on_hit)
        agent = engine.agents[0]
        enemy = Enemy(uid=999, x=agent.x + 300.0, y=agent.y, enemy_type=ELEMENT_FIRE)
        enemy.speed = 0.0
        engine.enemies = [enemy]
        fired = _shaping(engine, 1)
        assert (fired["fire_element_credit"] > 0) is (not on_hit)
        assert (fired["aim_shaping"] > 0) is (not on_hit)
        landed = _shaping(engine, 30)
        assert landed["fire_element_credit"] > 0 and landed["aim_shaping"] > 0


def test_shaping_on_hit_pays_nothing_for_a_miss():
    engine = _engine(shaping_on_hit=True)  # no enemy at all
    assert _shaping(engine, 150) == {"aim_shaping": 0.0, "fire_element_credit": 0.0}


def test_shot_cost_is_charged_per_bullet_fired():
    for cost in (0.0, 1.0):
        engine = _engine(shot_cost=cost)
        for _ in range(30):  # cooldown 12: bullets leave on ticks 1, 13 and 25
            _, _, _, info = engine.step(FIRE_EAST)
        assert engine.telemetry["shots_fired"] == 3
        np.testing.assert_allclose(info["reward_components"]["shot_cost"], -cost * 3 / 10.0)
