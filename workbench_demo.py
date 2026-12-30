"""Kinematic pick-and-place targets for the UR3 workbench."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
import sys

import numpy as np


UR3_PROJECT = Path('/home/xia/ur3_mujoco')
sys.path.insert(0, str(UR3_PROJECT))
from pick_place_demo import PickPlace


@dataclass(frozen=True)
class GraspObject:
    body: str
    color: str
    tray_offset: tuple[float, float]
    grasp_angle: float

    @property
    def task(self):
        return f'Pick up the {self.color} block and place it in the blue tray.'


OBJECTS = (
    GraspObject('demo_cube', 'red', (0.0, 0.0), .45),
    GraspObject('demo_green_block', 'green', (-.045, .043), .52),
    GraspObject('demo_yellow_block', 'yellow', (.046, .043), .36),
)


class ObjectPickPlace(PickPlace):
    def __init__(self, model, target, *, start_pose=None, return_home=True):
        self.target = target
        super().__init__(model)
        if start_pose is not None:
            duration, path, opening, closing, mode = self.plan[0]
            self.plan[0] = (duration, [start_pose, path[-1]], opening, closing, mode)
        if not return_home:
            # Keep the vertical retreat above the tray and omit the trip home.
            self.plan.pop()
        self.duration = sum(segment[0] for segment in self.plan)
        self.end_pose = self.plan[-1][1][-1]

    def _plan(self):
        # The shared planner calls this hook after resolving the robot's joints.
        block = self.m.body(self.target.body)
        tray = self.m.geom('demo_bin_bottom')
        block_height = self.m.geom(f'{self.target.body}_visual').size[2]
        tray_surface = self.m.body('demo_bin').pos[2] + tray.pos[2] + tray.size[2]
        self.cube = int(block.mocapid[0])
        self.start = block.pos.copy()
        self.end = np.array([*self.m.body('demo_bin').pos[:2], tray_surface + block_height])
        self.end[:2] += self.target.tray_offset
        self.grip_angle = self.target.grasp_angle
        return super()._plan()


class WorkbenchDemo:
    def __init__(self, model):
        self.moves = []
        start_pose = None
        for target in OBJECTS:
            move = ObjectPickPlace(model, target, start_pose=start_pose, return_home=False)
            self.moves.append(move)
            start_pose = move.end_pose
        self.end_times = list(accumulate(move.duration for move in self.moves))
        self.duration = self.end_times[-1]

    def tick(self, data, elapsed):
        active = min(bisect_right(self.end_times, elapsed), len(self.moves) - 1)
        for index, move in enumerate(self.moves):
            if index != active:
                data.mocap_pos[move.cube] = move.end if index < active else move.start
        start = self.end_times[active - 1] if active else 0.0
        move = self.moves[active]
        move.tick(data, min(elapsed - start, move.duration))
        return elapsed >= self.duration
