"""local_planner with the 2.5D grid (map_source cells, 3-nov): obstacle cells become hits, ground cells free,
the floor just ahead that the grid does not show becomes occupied, and the rover's trail never holds a hole
open in a wall. people_mask.filter_cells keeps people out. No ROS."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from erc_controller import local_planner as lp  # noqa: E402
from erc_controller.people_mask import PeopleMask  # noqa: E402


def floor(x0=0.25, x1=3.5, half=1.5, res=0.1, stop=None):
    """Ground cells in the rover frame, optionally ending at x = stop (a ledge)."""
    xs = np.arange(x0, x1, res) + 0.5 * res
    ys = np.arange(-half, half, res) + 0.5 * res
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    X, Y = X.ravel(), Y.ravel()
    k = np.ones(len(X), bool) if stop is None else X < stop
    return X[k], Y[k], np.zeros(int(k.sum()), bool)


def test_ground_is_free_and_a_wall_is_occupied_after_two_grids():
    m = lp.LocalCostmap(-5, -5, 5, 5)
    fx, fy, fo = floor(x1=2.0)
    wx = np.full(15, 2.05)
    wy = np.linspace(-0.7, 0.7, 15)
    cx, cy = np.concatenate([fx, wx]), np.concatenate([fy, wy])
    ob = np.concatenate([fo, np.ones(15, bool)])
    for _ in range(2):
        m.update_cells(0.0, 0.0, 0.0, cx, cy, ob)
    assert float(m.clearance_at(2.05, 0.0)[0]) == 0.0
    assert float(m.clearance_at(1.0, 0.0)[0]) > 0.9
    assert m.seen[m.cell(1.0, 0.0)] and not m.seen[m.cell(-2.0, 0.0)]


def test_the_floor_ending_ahead_is_occupied():
    m = lp.LocalCostmap(-5, -5, 5, 5)
    fx, fy, fo = floor(stop=0.9)                 # a ledge 0.9 m ahead: nothing shows past it
    for _ in range(2):
        m.update_cells(0.0, 0.0, 0.0, fx, fy, fo)
    assert float(m.clearance_at(1.2, 0.0)[0]) == 0.0
    assert float(m.clearance_at(0.5, 0.0)[0]) > 0.2


def test_a_whole_floor_leaves_nothing_void():
    m = lp.LocalCostmap(-5, -5, 5, 5)
    fx, fy, fo = floor()
    for _ in range(3):
        assert m.update_cells(0.0, 0.0, 0.0, fx, fy, fo) == 0
    assert not m.occupied().any()


def test_grid_rotated_with_the_heading():
    m = lp.LocalCostmap(-5, -5, 5, 5)
    for _ in range(2):
        m.update_cells(1.0, 1.0, math.pi / 2, np.array([2.0]), np.array([0.0]), np.array([True]))
    assert float(m.clearance_at(1.0, 3.0)[0]) == 0.0


def test_no_trail_hole_in_a_wall_the_rover_brushed():
    r = lp.LocalReplanner([(0.0, 0.0), (10.0, 0.0)], trail_m=0.3)
    for k in range(3):
        r.observe_cells(float(k), 0.0, 0.0, 0.0, np.array([0.1]), np.array([0.0]), np.array([True]))
    assert float(r.map.clearance_at(0.1, 0.0)[0]) == 0.0


def test_people_cells_are_dropped():
    pm = PeopleMask()
    pm.observe(0.0, 0.0, 0.0, 0.0, [(-5.0, 5.0, 2.0)])
    cx, cy = np.array([2.0, 1.0, 2.0]), np.array([0.0, 0.0, 1.5])
    keep = pm.filter_cells(0.1, 0.0, cx, cy)
    assert keep.tolist() == [False, True, True]
