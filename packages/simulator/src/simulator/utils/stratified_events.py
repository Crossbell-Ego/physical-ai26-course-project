"""Isaac Lab reset event for the coverage-aware start conditions of ``stratified.py``."""

from __future__ import annotations

import random

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase

from .scene_factors import env_prims
from .stratified import CellDeck, deal_apart, focus_weights


class stratified_start(ManagerTermBase):
    """Deal two object positions and the light of every episode from shuffled decks of grid cells."""

    def __init__(self, cfg: EventTerm, env):
        super().__init__(cfg, env)
        p = cfg.params
        seed = env.cfg.seed if env.cfg.seed is not None else 0

        def deck(name, area, grid, factor):
            log = p["focus_log"]
            weights = focus_weights(log, name, area, grid, factor) if log else None
            print(f"[stratified] {name}: {grid[0]}x{grid[1]} cells, weights {weights or 'equal'}")
            return CellDeck(area, grid, random.Random(f"{seed}:stratified:{name}"), weights)

        self._objects = [deck(n, a, p["object_grid"], "object_position") for n, a in p["areas"].items()]
        self._light = deck(p["light"], p["light_area"], p["light_grid"], "lighting")

    def __call__(self, env, env_ids, areas, object_grid, min_distance, light, light_area, light_grid, focus_log):
        ids = list(range(env.num_envs)) if env_ids is None else sorted(env_ids.tolist())
        prims = env_prims(env.scene, light, ids)
        for env_id, prim in zip(ids, prims):
            one = torch.tensor([env_id], device=env.device)
            for name, xy in zip(areas, deal_apart(*self._objects, min_distance)):
                asset = env.scene[name]
                root = asset.data.default_root_state[one].clone()
                root[:, 0], root[:, 1] = xy
                root[:, :3] += env.scene.env_origins[one]
                asset.write_root_pose_to_sim(root[:, :7], env_ids=one)
                asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=one)
            cell = self._light.cards()[0]
            self._light.take(cell)
            intensity, temperature = self._light.point(cell)
            prim.GetAttribute("inputs:intensity").Set(intensity)
            prim.GetAttribute("inputs:color").Set((0.75, 0.75, 0.75))  # as randomize_light without color variation
            prim.GetAttribute("inputs:enableColorTemperature").Set(True)
            prim.GetAttribute("inputs:colorTemperature").Set(temperature)


def stratified_starts(areas, object_grid, min_distance, light, light_area, light_grid, focus_log=None) -> EventTerm:
    """Reset event. ``areas``: exactly two objects -> ((x_min, x_max), (y_min, y_max)) in the env frame, metres."""
    if len(areas) != 2:
        raise ValueError("stratified_starts places exactly two objects")
    return EventTerm(
        func=stratified_start,
        mode="reset",
        params={
            "areas": areas, "object_grid": object_grid, "min_distance": min_distance, "light": light,
            "light_area": light_area, "light_grid": light_grid, "focus_log": focus_log,
        },
    )
