"""The gyro's scale error, measured with the camera while standing still, and taken out of odometry.

The indoor mission collapses with a gyro scale error of 9% or more (loop_patrol_sim, competition
mode: 119/120 cones at +-6%, 81-91/120 at +-9%): every 90-degree corner then puts ~8 deg of heading
error in, in 2 m corridors, faster than the wall matching takes it out. One unit was measured at
+8.6% over two full turns (ekf_local.yaml). The units differ and nothing can be measured on site.

So the mission measures it. Between two moments when the rover stands still -- scan stops, a
cone being shown -- the rotation the camera sees (goal_homing: SIFT + essential matrix, pure
rotation fit) is compared with the rotation odometry reports. Standing still at both ends, the
image lag does not matter. Pairs turned 20-80 deg (the views overlap), with no translation, are
kept; their median ratio is the scale. OdomRescaler then re-integrates the odometry: the same
distance increments, the yaw increments divided by that scale. With no pairs yet the scale is 1
and the pose is odometry's own.

No ROS: the nodes and the simulators run this.
"""
import math
from typing import List, Optional, Tuple

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class OdomRescaler:
    """Odometry pose stream -> the same stream with yaw increments divided by `scale`."""

    def __init__(self):
        self.scale = 1.0                 # odometry rotation / true rotation
        self._prev = None
        self.x = self.y = self.yaw = None

    def update(self, x, y, yaw) -> Tuple[float, float, float]:
        if self._prev is None:
            self._prev = (x, y, yaw)
            self.x, self.y, self.yaw = x, y, yaw
            return x, y, yaw
        px, py, pyaw = self._prev
        dyaw_raw = _wrap(yaw - pyaw)
        mid = pyaw + 0.5 * dyaw_raw
        d = (x - px) * math.cos(mid) + (y - py) * math.sin(mid)      # distance along the heading
        lat = -(x - px) * math.sin(mid) + (y - py) * math.cos(mid)   # (kept: the EKF may slip sideways)
        dyaw = dyaw_raw / self.scale
        m2 = self.yaw + 0.5 * dyaw
        self.x += d * math.cos(m2) - lat * math.sin(m2)
        self.y += d * math.sin(m2) + lat * math.cos(m2)
        self.yaw = _wrap(self.yaw + dyaw)
        self._prev = (x, y, yaw)
        return self.x, self.y, self.yaw


class GyroScaleCalibrator:
    """Still moments of the rover -> pairs -> the gyro's scale.

    feed(t, x, y, yaw): the RAW odometry (before rescaling), every update.
    still_sample(): when the rover has been still for still_s, the (t, raw yaw) to take a frame at;
      the caller keeps the frame and calls add_sample(t, raw_yaw, frame_ref).
    Pairs of consecutive samples then need the camera's rotation between their frames:
      pending() -> (frame_ref_a, frame_ref_b) to measure; add_measurement(a, b, vision_rot_rad).
    """

    def __init__(self, still_s=1.0, still_yaw_deg=0.6, still_move_m=0.02, min_turn_deg=20.0,
                 max_turn_deg=80.0, max_move_m=0.15, min_pairs=3, lo=0.75, hi=1.33):
        self.still_s, self.still_yaw = still_s, math.radians(still_yaw_deg)
        self.still_move = still_move_m
        self.min_turn, self.max_turn = math.radians(min_turn_deg), math.radians(max_turn_deg)
        self.max_move = max_move_m
        self.min_pairs, self.lo, self.hi = min_pairs, lo, hi
        self._hist: List[tuple] = []
        self._samples: List[tuple] = []           # (t, x, y, raw_yaw_unwrapped, frame_ref)
        self._pending: List[tuple] = []
        self.ratios: List[float] = []
        self._yaw_unwrapped = None
        self._last_raw = None
        self._last_sample_t = -math.inf

    def feed(self, t, x, y, yaw):
        if self._last_raw is None:
            self._yaw_unwrapped = yaw
        else:
            self._yaw_unwrapped += _wrap(yaw - self._last_raw)
        self._last_raw = yaw
        self._hist.append((t, x, y, self._yaw_unwrapped))
        while self._hist and t - self._hist[0][0] > self.still_s + 0.5:
            self._hist.pop(0)

    def is_still(self):
        if len(self._hist) < 3 or self._hist[-1][0] - self._hist[0][0] < self.still_s:
            return False
        t1 = self._hist[-1][0]
        w = [h for h in self._hist if t1 - h[0] <= self.still_s]
        ys = [h[3] for h in w]
        xs = np.array([(h[1], h[2]) for h in w])
        return (max(ys) - min(ys) <= self.still_yaw
                and float(np.hypot(*(xs.max(0) - xs.min(0)))) <= self.still_move)

    def want_sample(self, t):
        """Still, and no sample yet in this still period."""
        return self.is_still() and t - self._last_sample_t > self.still_s + 0.5

    def add_sample(self, t, frame_ref):
        """A frame taken now, standing still (the caller checked want_sample)."""
        _, x, y, yu = self._hist[-1]
        self._last_sample_t = t
        if self._samples:
            pt, px, py, pyu, pref = self._samples[-1]
            turn = yu - pyu
            if self.min_turn <= abs(turn) <= self.max_turn and math.hypot(x - px, y - py) <= self.max_move:
                self._pending.append((pref, frame_ref, turn))
        self._samples.append((t, x, y, yu, frame_ref))
        del self._samples[:-2]

    def pending(self):
        return list(self._pending)

    def add_measurement(self, pair, vision_rot) -> Optional[float]:
        """pair: an element of pending(); vision_rot: the camera's rotation, rad (NaN: failed)."""
        if pair in self._pending:
            self._pending.remove(pair)
        _, _, turn = pair
        if vision_rot == vision_rot and abs(vision_rot) > math.radians(5.0) and np.sign(vision_rot) == np.sign(turn):
            r = turn / vision_rot
            if 0.5 < r < 2.0:
                self.ratios.append(float(r))
        return self.scale()

    def scale(self) -> Optional[float]:
        if len(self.ratios) < self.min_pairs:
            return None
        s = float(np.median(self.ratios))
        return s if self.lo <= s <= self.hi else None
