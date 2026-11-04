#!/usr/bin/env python3
"""High-level checkpoint mission controller: the outdoor GPS mission.

Waypoints are generated using A* path planning on a static costmap if the
costmap/planner services are available, falling back to linear GPS
interpolation otherwise. This avoids untraversable terrain (buildings,
obstacles) when planning routes to checkpoints.

Costmap generation and A* planning are now ROS services
(erc_static_map_msgs/srv/GenerateCostmap and .../PlanPath), served by
erc_static_map_node and erc_astar_planner_node respectively, instead of a
one-shot topic/parameter pipeline. This node calls GenerateCostmap once per
leg with that leg's own start/goal GPS, then PlanPath with the response --
so a multi-checkpoint mission gets a correctly-scoped costmap per leg
without needing a separate process per leg, and without ever having to
guess or separately latch a UTM zone/origin: GenerateCostmap's response
carries utm_crs/origin_utm_x/origin_utm_y and those are passed straight
through to PlanPath.

The planned path is reduced to a route by line-of-sight shortcutting against
the same costmap it was planned over, so every straight segment of the route is
guaranteed free of lethal cells (keeping 10 evenly indexed poses instead put
27-47 lethal cells back under the segments in three test scenarios -- see
erc_controller/test/test_waypoint_reduction.py).

With local_replan (off by default) the route is also corrected on the move:
local_planner.LocalReplanner maps /erc/free_space into the leg's frame and,
when the route ahead runs into something OSM did not have, splices in an A*
path to the first clear point of the route past it. See local_planner.py for
why (the 22-sept saw-tooth along a hedge) and its open limits.

The route is driven with a carrot: a goal kept a fixed distance ahead of the
rover's projection onto the route and re-published several times a second,
rather than a few waypoints each held until the rover enters a proximity
radius. Two things measured on mission_10sept forced that:
- The model reads the goal as a displacement and was trained on goals 0-6 s
  ahead (p50 1.6 m, p99 5.2 m). Waypoints up to 15 m apart, released at 8 m,
  put the goal 9-20 m away on 100% of ticks.
- Shrinking spacing and radius does not fix that: the rover ran 3-6 m off the
  route, so a small radius is never entered and the goal falls behind (one
  waypoint switch in the whole run at 3 m / 1.5 m). A carrot has no "reached"
  state to miss; replayed on the same trajectory it kept the goal inside the
  training range on 76% of ticks at 1.5 m ahead.
"""

import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np
import requests

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import Imu, LaserScan, NavSatFix, PointCloud2
from std_msgs.msg import Bool, Float32, String

from erc_controller_msgs.action import StartMission
from erc_static_map_msgs.srv import GenerateCostmap, PlanPath

from tf2_ros import TransformBroadcaster

from erc_controller import local_planner
from erc_controller import local_recovery
from erc_controller.motion_control import CommandShaper
from erc_controller.people_mask import WAIT_DEFAULTS as PEOPLE_WAIT_DEFAULTS
from erc_controller.people_mask import PeopleMask, PeopleWait
from erc_controller.safety_envelope import DEFAULTS as SAFETY_DEFAULTS
from erc_controller.safety_envelope import SafetyEnvelope


# nav_msgs/OccupancyGrid convention: 0-100 is a probability of occupancy and
# -1 is unknown, so >= 100 means "definitely blocked". erc_static_map_node
# writes exactly 100 for building footprints (its LETHAL_COST) and leaves
# unmapped-but-traversable terrain at 0; unknown (-1) is never emitted, and
# would be treated as traversable here, which matches that node's stated
# "unmapped, open, traversable" reading.
LETHAL_COST = 100


# The goal and modality topics carry LATCHED STATE, not events: "the goal is
# here", "read the pose token, ignore the satellite one". The goal is
# re-published several times a second but the modality flags only once per
# leg, so with the default volatile QoS an inference node that starts (or
# restarts) mid-leg receives no modality and silently falls
# back to its own defaults -- which select modality 0 (satellite), where the
# model masks the GPS goal out entirely. The rover then drives on visual habit
# with no goal and nothing reports it.
#
# TRANSIENT_LOCAL with depth 1 makes a late joiner receive the current value
# immediately. Both ends must declare it: a volatile publisher and a
# transient-local subscriber are INCOMPATIBLE and never connect at all, which
# is why every subscriber carries the same profile. It is also why manual
# `ros2 topic pub` on these topics needs `--qos-durability transient_local`.
LATCHED_QOS = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


# How far past the rover's last route projection the next one may be found.
# A route that doubles back close to itself would otherwise let the
# projection jump onto its later stretch and skip everything in between.
PROJECTION_WINDOW_M = 10.0
_METERS_PER_DEG_LAT = math.radians(1.0) * 6378137.0


def latlon_to_local(frame, lat, lon):
    lat0, lon0, k_east, k_north = frame
    return (lon - lon0) * k_east, (lat - lat0) * k_north


def local_to_latlon(frame, east, north):
    lat0, lon0, k_east, k_north = frame
    return lat0 + north / k_north, lon0 + east / k_east


def route_to_local(route):
    """[(lat, lon), ...] -> (frame, points (N, 2) east/north m, cumulative arc length).

    Equirectangular about the first point: over one leg (tens of meters) its
    error is millimetric, and it needs no UTM zone.
    """
    lat0, lon0 = route[0]
    frame = (lat0, lon0, _METERS_PER_DEG_LAT * math.cos(math.radians(lat0)), _METERS_PER_DEG_LAT)
    pts = np.array([latlon_to_local(frame, lat, lon) for lat, lon in route], dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return frame, pts, cum


def project_forward(pts, cum, east, north, s_min, window_m=PROJECTION_WINDOW_M):
    """Arc length of the route point closest to (east, north), never below s_min.

    Only segments overlapping [s_min, s_min + window_m] are searched, and the
    result never moves backward: the carrot has to keep leading the rover.
    """
    best_s, best_d = s_min, math.inf
    for i in range(len(pts) - 1):
        if cum[i + 1] < s_min:
            continue
        if cum[i] > s_min + window_m:
            break
        a = pts[i]
        ab = pts[i + 1] - a
        seg2 = float(ab @ ab)
        t = 0.0 if seg2 == 0.0 else min(1.0, max(0.0, ((east - a[0]) * ab[0] + (north - a[1]) * ab[1]) / seg2))
        d = math.hypot(east - (a[0] + t * ab[0]), north - (a[1] + t * ab[1]))
        if d < best_d:
            best_d, best_s = d, cum[i] + t * math.sqrt(seg2)
    return max(s_min, best_s)


def point_at(pts, cum, s):
    """(east, north, route bearing in degrees, 0 = North, clockwise) at arc length s.

    s is clamped to the route, so a carrot running off the end sits on the
    final point and keeps the last segment's bearing.
    """
    s = min(max(s, 0.0), float(cum[-1]))
    i = int(min(max(np.searchsorted(cum, s, side='right') - 1, 0), len(pts) - 2))
    a, b = pts[i], pts[i + 1]
    seg = cum[i + 1] - cum[i]
    t = 0.0 if seg <= 0.0 else (s - cum[i]) / seg
    bearing = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0
    return float(a[0] + t * (b[0] - a[0])), float(a[1] + t * (b[1] - a[1])), bearing


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: int
    sequence: int
    latitude: float
    longitude: float


class CheckpointControllerNode(Node):

    def __init__(self):
        super().__init__('checkpoint_controller_node')

        self.declare_parameter('checkpoint_list_url', 'http://localhost:8000/checkpoints-list')
        self.declare_parameter('checkpoint_reached_url', 'http://localhost:8000/checkpoint-reached')
        # Position for leg starts, carrot projection and arrival: the EKF-filtered
        # fix (navsat_transform, 10 Hz) rather than the raw SDK fix, which
        # refreshes every ~1.3 s in 0.4 m steps. Needs erc_localization's
        # localization_global.launch.py running.
        self.declare_parameter('gps_topic', '/erc/gps/filtered')
        self.declare_parameter('model_cmd_vel_topic', '/erc/controller/cmd_vel')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('goal_gps_topic', '/goal_gps')
        self.declare_parameter('goal_compass_topic', '/goal_compass')
        self.declare_parameter('use_pose_goal_topic', '/use_pose_goal')
        self.declare_parameter('use_satellite_topic', '/use_satellite')
        self.declare_parameter('use_image_goal_topic', '/use_image_goal')
        self.declare_parameter('use_lan_prompt_topic', '/use_lan_prompt')
        self.declare_parameter('enable_inference_topic', '/enable_inference')
        # Arrival radius for a checkpoint. The SDK decides for itself whether a
        # checkpoint counts -- its radius is not documented anywhere in this
        # repo -- and the old 8 m had the rover declare arrival at 7.7 m on
        # mission_10sept. After a rejection the radius halves, down to
        # min_checkpoint_proximity_m, so the rover closes in instead of
        # re-posting from the same spot: 6 -> 3 -> 1.5 -> 1 m.
        self.declare_parameter('checkpoint_proximity_m', 8.0)
        self.declare_parameter('min_checkpoint_proximity_m', 1.0)
        # How far ahead along the route the carrot sits, and how often it is
        # re-published. 1.5 m kept the goal inside the model's training range
        # (<= 5.2 m) on 76% of mission_10sept's ticks (2.0 m: 71%, 3.0 m: 60%);
        # the goal distance is sqrt(lookahead^2 + cross-track^2), so it is never
        # shorter than this. 3 Hz matches the inference tick.
        self.declare_parameter('carrot_distance_m', 1.5)
        self.declare_parameter('carrot_rate_hz', 3.0)
        self.declare_parameter('control_rate_hz', 10.0)
        # Acceleration limits on what this node writes to /cmd_vel (see
        # CommandShaper). Chosen in test/controller_sim.py against the measured
        # 1.3 s actuation delay; 0 disables a limit. Stops requested through
        # _request_stop and mission cancels bypass them.
        self.declare_parameter('max_linear_accel', 0.3)
        self.declare_parameter('max_linear_decel', 0.6)
        self.declare_parameter('max_angular_accel', 0.6)
        self.declare_parameter('max_angular_decel', 1.2)
        self.declare_parameter('http_timeout_s', 15.0)
        self.declare_parameter('verification_retry_s', 1.0)
        # Costmap/planner service call tuning. Costmap generation involves a
        # network-bound OSM query and can be slow; give it a generous
        # timeout and treat a timeout/failure the same as "service
        # unavailable" -- fall back to linear interpolation rather than
        # blocking the mission indefinitely on one leg's map.
        self.declare_parameter('costmap_service_timeout_s', 60.0)
        self.declare_parameter('planner_service_timeout_s', 15.0)
        # Longest straight segment of a route. Line-of-sight shortcutting
        # already guarantees each segment is obstacle-free; the cap bounds the
        # shortcut search and how long a single straight run can get. It no
        # longer sets how far away the goal is -- the carrot does.
        self.declare_parameter('max_waypoint_spacing_m', 15.0)
        # Local obstacle map + replanning onto the global route (local_planner.py).
        # Off by default: never run in the field. Needs erc_perception's
        # /erc/free_space and the compass. local.* are LocalReplanner's parameters.
        self.declare_parameter('local_replan', False)
        self.declare_parameter('heading_topic', '/erc/heading_deg')
        self.declare_parameter('free_space_topic', '/erc/free_space')
        self.declare_parameter('local_costmap_topic', '/erc/local_costmap')
        self.declare_parameter('local_route_topic', '/erc/local_route')
        # 1 Hz is enough to look at; mission_nav2 builds MPPI's costmap from it and wants ~3 Hz
        self.declare_parameter('local_costmap_rate_hz', 1.0)
        # For RViz (config: rviz/local_planning.rviz, fixed frame leg_local). The
        # leg frame is the carrot's own east/north metres from the leg start; it
        # is not in the map->odom->base_link tree, so this node also publishes
        # leg_local->rover_leg (the pose the carrot and the planner use) and a copy
        # of /erc/free_space in rover_leg. Always on during a leg: cheap, and it
        # is what makes a bag reviewable.
        self.declare_parameter('global_route_topic', '/erc/global_route')
        self.declare_parameter('carrot_point_topic', '/erc/carrot')
        self.declare_parameter('free_space_leg_topic', '/erc/free_space_leg')
        # Where the local map puts the rover (local_planner.OdomPose). 'gps': /erc/gps/filtered, as before.
        # 'odom': dead reckoning on odom_topic along the heading, the GPS only moving the checkpoint (slowly,
        # odom_pose.gps_tau_s): mission_galileo_30oct_b's map, rebuilt from its own profiles, had the rover
        # inside a wall 14 % of the time with the GPS pose and 2 % with this one. The legs of a mission then
        # share one frame (the first leg's), so keep_map carries the map over as it is.
        self.declare_parameter('local_map_pose', 'gps')
        # What the local map is built from. 'profile': /erc/free_space, one range per bearing (as before).
        # 'cells': erc_perception's 2.5D grid on height_cells_topic (free_space_node height_grid:=true): every
        # seen cell, ground or obstacle, and the floor just ahead that does not show (a drop) as an obstacle
        # (local_planner.LocalCostmap.update_cells). 3-nov, Galileo: the profile put a phantom at the foot of
        # every ramp and left the rest of what the camera saw out of the map.
        self.declare_parameter('map_source', 'profile')
        self.declare_parameter('height_cells_topic', '/erc/height_cells')
        self.declare_parameter('odom_topic', '/erc/odometry/local')
        self.declare_parameter('odom_pose.gps_tau_s', 20.0)
        # leg_local's parent in TF, so the local map shows in any display frame (Foxglove's default is not
        # rover_leg): '' keeps leg_local a tree of its own, as before.
        self.declare_parameter('leg_tf_parent', 'odom')
        for name, default in local_planner.DEFAULTS.items():
            self.declare_parameter(f'local.{name}', default)
        # What to do when that map says the route ahead is blocked (local_recovery.py):
        # recovery.look stops and looks before trusting a replan; recovery.explore drives to
        # a frontier when there is no path. Both off by default; they need local_replan.
        # controller_sim (28-sept, 14 scenarios x 6 seeds, Wuhan turn gain 1.23): today's
        # local_replan 75/84 missions with 6 hits; + local.rejoin_respects_unseen,
        # local.unseen_extend_m 2.5 and recovery.explore 84/84, no hit. recovery.look added
        # 30-40 s per mission and, on the older plant, led the side-step into a bench gap.
        for name, default in local_recovery.DEFAULTS.items():
            self.declare_parameter(f'recovery.{name}', False if name in ('look', 'explore') else default)
        # Back off what the rover's nose is pinned against (local_recovery.BackOff): off by default.
        self.declare_parameter('backoff', False)
        for name, default in local_recovery.BACKOFF_DEFAULTS.items():
            self.declare_parameter(f'backoff.{name}', default)
        # The OSM layer as the local planner uses it (in leg_local, moved with OdomPose's correction).
        self.declare_parameter('local_static_costmap_topic', '/erc/local_static_costmap')
        # the carrot's side-step says what it is doing here; recovery waits while it manoeuvres
        self.declare_parameter('debug_topic', '/erc/controller/debug')
        # heading_node's source gyro_gps (heading = gyro + GPS, for units whose magnetometer does
        # not see the rover turn: mission_botswana) only knows the absolute heading once the
        # rover has driven a few metres. Until /erc/heading_anchored says true, a leg starts by
        # driving straight ahead -- the carrot on a goal dead ahead, side-step and obstacle stop
        # active -- up to anchor_drive_max_m. Any other source says true at once: nothing changes.
        # 0 disables the drive.
        self.declare_parameter('heading_anchored_topic', '/erc/heading_anchored')
        # 12 m: heading_node gyro_gps anchors on a 6 m window needing 4.5 m of GPS track (3-nov)
        self.declare_parameter('anchor_drive_max_m', 12.0)
        self.declare_parameter('anchor_drive_timeout_s', 60.0)
        # Tilt stop (20-oct). Outdoors the rover must drive up and down slopes -- the organisers' tracks
        # go to 18 deg -- so the stop is well above that: 25 deg from the attitude at mission start,
        # with the accelerometer agreeing (the attitude filter alone read 15-17 deg turning in place on
        # a flat floor, 12-oct). The rollovers were at 41 deg of pitch (mission_16sept) and climbing
        # past 37.8 deg (off-road, 29-sept). Tilted: stop, then back down the way it came,
        # tilt.backoff_s at tilt.backoff_v, again after tilt.retry_s while still tilted, at most
        # tilt.tries times. It drives on once the tilt is under tilt.resume_deg -- above the 18 deg
        # of a slope it may be standing on. With local_replan the place is marked as an obstacle so
        # the route goes round it. Off with tilt_stop:=false.
        self.declare_parameter('tilt_stop', True)
        self.declare_parameter('attitude_topic', '/erc/imu_attitude')
        self.declare_parameter('tilt.max_deg', 25.0)
        self.declare_parameter('tilt.resume_deg', 20.0)
        self.declare_parameter('tilt.resume_s', 1.0)
        self.declare_parameter('tilt.accel_confirm_deg', 6.0)
        self.declare_parameter('tilt.backoff_s', 1.5)
        self.declare_parameter('tilt.backoff_v', 0.25)
        self.declare_parameter('tilt.retry_s', 3.0)
        self.declare_parameter('tilt.tries', 3)
        self.declare_parameter('tilt.mark_m', 0.6)
        # People (20-oct): YOLO26 'person' on objects_topic (object_detector_node; '' = off). One in the
        # way -- 2 sightings within 1 s, 3 m ahead or less, 0.6 m or less from the rover's line --
        # holds the rover until they are gone and two new profiles have seen the ground there (20 s
        # at most); their bearings are kept off the local map. The rule of the indoor plant mission
        # (people_mask.PeopleWait).
        self.declare_parameter('objects_topic', '/erc/objects')
        self.declare_parameter('person_classes', ['person'])
        self.declare_parameter('people_wait', True)
        for name, default in PEOPLE_WAIT_DEFAULTS.items():
            self.declare_parameter(f'people.{name}', default)

        self._lock = threading.RLock()
        self._gps_condition = threading.Condition(self._lock)
        self._current_lat: Optional[float] = None
        self._current_lon: Optional[float] = None
        self._last_model_cmd = Twist()
        self._mission_active = False
        self._motion_allowed = False
        self._stop_requested = True
        self._current_sequence = 0
        self._current_distance_m = float('inf')
        self._shaper = CommandShaper(*self._shaper_limits())
        self._last_output_time = None
        self._heading_deg: Optional[float] = None
        self._scans = []               # LaserScans not yet folded into the local map
        self._recovery_cmd = None      # (v, w) while local_recovery holds the rover
        self._reflex_busy_t = -math.inf  # last time the side-step reported a manoeuvre
        self._reenable_at = None       # re-enable the carrot after a recovery (reset)
        self._static_map = None        # this leg's OSM costmap, for the local planner
        self._heading_anchored: Optional[bool] = None   # None: nobody said (old heading_node)
        self._anchor_epoch = 0         # anchor / re-anchor events seen: the heading jumped
        self._envelope = SafetyEnvelope()
        self._tilt_back_until = None   # backing off a tilt until this monotonic time
        self._tilt_tries = 0
        self._tilt_next_try = 0.0
        self._was_tilted = False
        self._tilt_mark = False        # mark the place ahead in the local map (next _local_step)
        self._people_mask = PeopleMask()
        self._people_wait = PeopleWait(**{n: self._param(f'people.{n}') for n in PEOPLE_WAIT_DEFAULTS})
        self._people_hold = False
        self._map_xy = None            # the rover where the local map has it (BackOff's tries limit)
        self._backoff = local_recovery.BackOff(
            **{n: self._param(f'backoff.{n}') for n in local_recovery.BACKOFF_DEFAULTS})

        self._model_cmd_sub = self.create_subscription(
            Twist, self._param('model_cmd_vel_topic'), self._model_cmd_callback, 10
        )
        self._gps_sub = self.create_subscription(
            NavSatFix, self._param('gps_topic'), self._gps_callback, 10
        )
        self._heading_sub = self.create_subscription(
            Float32, self._param('heading_topic'), self._heading_callback, 10)
        if self._param('local_map_pose') not in ('gps', 'odom'):
            raise ValueError(f"local_map_pose must be 'gps' or 'odom', not {self._param('local_map_pose')!r}")
        self._odom_pose = local_planner.OdomPose(float(self._param('odom_pose.gps_tau_s')))
        self._odom_frame = None        # the mission's frame for local_map_pose odom (the first leg's)
        self._odom_last = None         # last odometry (x, y, yaw) in its own frame, for TF
        if self._param('odom_topic'):
            self._odom_sub = self.create_subscription(
                Odometry, self._param('odom_topic'), self._odom_callback, 50)
        self._scan_sub = self.create_subscription(
            LaserScan, self._param('free_space_topic'), self._scan_callback, 10)
        if self._param('map_source') not in ('profile', 'cells'):
            raise ValueError(f"map_source must be 'profile' or 'cells', not {self._param('map_source')!r}")
        self._grids = []               # 2.5D grids not yet folded into the local map (map_source cells)
        if self._param('map_source') == 'cells':
            self._cells_sub = self.create_subscription(
                PointCloud2, self._param('height_cells_topic'), self._cells_callback, 10)
        self._debug_sub = self.create_subscription(
            String, self._param('debug_topic'), self._debug_callback, 10)
        self._anchored_sub = self.create_subscription(
            Bool, self._param('heading_anchored_topic'), self._anchored_callback, LATCHED_QOS)
        self._attitude_sub = self.create_subscription(
            Imu, self._param('attitude_topic'), self._attitude_callback, 10)
        if self._param('objects_topic'):
            self._objects_sub = self.create_subscription(
                String, self._param('objects_topic'), self._objects_callback, 10)
        self._local_map_pub = self.create_publisher(OccupancyGrid, self._param('local_costmap_topic'), 1)
        self._static_layer_pub = self.create_publisher(OccupancyGrid, self._param('local_static_costmap_topic'), 1)
        self._local_route_pub = self.create_publisher(Path, self._param('local_route_topic'), LATCHED_QOS)
        self._global_route_pub = self.create_publisher(Path, self._param('global_route_topic'), LATCHED_QOS)
        self._carrot_pub = self.create_publisher(PointStamped, self._param('carrot_point_topic'), 10)
        self._scan_leg_pub = self.create_publisher(LaserScan, self._param('free_space_leg_topic'), 10)
        self._tf = TransformBroadcaster(self)

        # cmd_vel is streaming data and stays volatile; everything below it is
        # latched state (see LATCHED_QOS).
        self._cmd_pub = self.create_publisher(Twist, self._param('cmd_vel_topic'), 10)
        self._goal_gps_pub = self.create_publisher(NavSatFix, self._param('goal_gps_topic'), LATCHED_QOS)
        self._goal_compass_pub = self.create_publisher(Float32, self._param('goal_compass_topic'), LATCHED_QOS)
        self._use_pose_pub = self.create_publisher(Bool, self._param('use_pose_goal_topic'), LATCHED_QOS)
        self._use_satellite_pub = self.create_publisher(Bool, self._param('use_satellite_topic'), LATCHED_QOS)
        self._use_image_pub = self.create_publisher(Bool, self._param('use_image_goal_topic'), LATCHED_QOS)
        self._use_lan_pub = self.create_publisher(Bool, self._param('use_lan_prompt_topic'), LATCHED_QOS)
        self._enable_pub = self.create_publisher(Bool, self._param('enable_inference_topic'), LATCHED_QOS)

        self._costmap_client = self.create_client(GenerateCostmap, 'erc_static_map/generate_costmap')
        self._planner_client = self.create_client(PlanPath, 'erc_static_map/plan_path')

        self._action_server = ActionServer(
            self,
            StartMission,
            'start_mission',
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
        )
        self._timer = self.create_timer(1.0 / self._param('control_rate_hz'), self._publish_output)
        self.get_logger().info('Checkpoint controller ready; waiting for start_mission action.')

    def _param(self, name: str):
        return self.get_parameter(name).value

    def _goal_callback(self, _goal_request):
        with self._lock:
            return GoalResponse.REJECT if self._mission_active else GoalResponse.ACCEPT

    def _cancel_callback(self, _goal_handle):
        return CancelResponse.ACCEPT

    def _model_cmd_callback(self, msg: Twist):
        with self._lock:
            self._last_model_cmd = msg

    def _gps_callback(self, msg: NavSatFix):
        with self._gps_condition:
            self._current_lat = msg.latitude
            self._current_lon = msg.longitude
            if self._odom_frame is not None:
                self._odom_pose.gps(time.monotonic(), *latlon_to_local(self._odom_frame, msg.latitude, msg.longitude))
            self._gps_condition.notify_all()

    def _odom_callback(self, msg: Odometry):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.pose.position
        with self._lock:
            self._odom_last = (p.x, p.y, yaw)
            if self._heading_deg is not None:
                self._odom_pose.odom(p.x, p.y, yaw, math.radians(90.0 - self._heading_deg))

    def _debug_callback(self, msg: String):
        if '[side-step]' in msg.data:
            with self._lock:
                self._reflex_busy_t = time.monotonic()

    def _heading_callback(self, msg: Float32):
        with self._lock:
            self._heading_deg = float(msg.data)

    def _anchored_callback(self, msg: Bool):
        with self._gps_condition:
            if msg.data:
                self._anchor_epoch += 1
            self._heading_anchored = bool(msg.data)
            self._gps_condition.notify_all()

    def _scan_callback(self, msg: LaserScan):
        with self._lock:
            active = self._mission_active
            self._people_wait.profile(self._frame_time(msg.header.stamp))
            if self._param('backoff'):
                b = np.degrees(msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment)
                self._backoff.profile(time.monotonic(), b, np.asarray(msg.ranges, float))
        if active:
            leg = LaserScan()
            leg.header.stamp, leg.header.frame_id = msg.header.stamp, 'rover_leg'
            leg.angle_min, leg.angle_max, leg.angle_increment = msg.angle_min, msg.angle_max, msg.angle_increment
            leg.range_min, leg.range_max, leg.ranges = msg.range_min, msg.range_max, msg.ranges
            self._scan_leg_pub.publish(leg)
        with self._lock:
            if self._mission_active and self._param('local_replan'):
                # stamped on arrival with the heading of that moment; at 3 Hz
                # the loop in _follow_route drains these within ~0.1 s
                self._scans.append((time.monotonic(), msg, self._heading_deg))
                del self._scans[:-10]

    def _cells_callback(self, msg: PointCloud2):
        """free_space_node's 2.5D grid (x, y, z, top, obstacle as float32): queued with the heading of its
        arrival, as the profiles are."""
        names = [f.name for f in msg.fields]
        if msg.width == 0 or 'obstacle' not in names:
            return
        a = np.frombuffer(bytes(msg.data), np.float32).reshape(msg.width * msg.height, len(names))
        with self._lock:
            if self._mission_active and self._param('local_replan'):
                self._grids.append((time.monotonic(), msg.header.stamp, a[:, names.index('x')].copy(),
                                    a[:, names.index('y')].copy(), a[:, names.index('obstacle')] > 0.5,
                                    self._heading_deg))
                del self._grids[:-10]

    def _frame_time(self, stamp):
        """A message stamp (ROS time of the camera frame) on the monotonic clock this node keeps."""
        s = stamp.sec + 1e-9 * stamp.nanosec
        age = self.get_clock().now().nanoseconds * 1e-9 - s if s > 0 else 0.0
        return time.monotonic() - min(max(age, 0.0), 10.0)

    def _attitude_callback(self, msg: Imu):
        now = time.monotonic()
        q, a = msg.orientation, msg.linear_acceleration
        with self._lock:
            self._envelope.observe_attitude(now, q.x, q.y, q.z, q.w)
            self._envelope.observe_accel(now, a.x, a.y, a.z)

    def _objects_callback(self, msg: String):
        persons = set(self._param('person_classes'))
        try:
            doc = json.loads(msg.data)
        except ValueError:
            return
        people = [(float(d['bearing_right_deg']), float(d['bearing_left_deg']),
                   d['range_m'] if d.get('range_m') is not None else d.get('range_scan_m'))
                  for d in doc.get('detections', []) if d.get('label') in persons and 'bearing_left_deg' in d]
        stamp = float(doc.get('stamp', 0.0))
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp if stamp > 0 else 0.0
        t = time.monotonic() - min(max(age, 0.0), 10.0)
        with self._lock:
            heading = self._heading_deg
            if heading is not None:
                self._people_mask.observe(t, 0.0, 0.0, math.radians(90.0 - heading), people)
            self._people_wait.observe(t, people)

    def _safety_params(self):
        """The envelope with its tilt layer only: speed caps and obstacle layers stay with the control
        law and the carrot controller's reflexes, as before."""
        p = dict(SAFETY_DEFAULTS)
        p.update({'safety.max_linear_vel': 10.0, 'safety.max_angular_vel': 10.0,
                  'safety.max_lateral_accel': 100.0, 'safety.min_moving_linear_vel': 0.0,
                  'safety.max_reverse_vel': float(self._param('tilt.backoff_v')),
                  'safety.obstacle_enabled': False, 'safety.too_close_m': 0.0, 'safety.slow_distance_m': 0.0,
                  'safety.stop_if_attitude_stale': False,
                  'safety.tilt_enabled': bool(self._param('tilt_stop')),
                  'safety.max_tilt_deg': float(self._param('tilt.max_deg')),
                  'safety.tilt_resume_deg': float(self._param('tilt.resume_deg')),
                  'safety.tilt_resume_s': float(self._param('tilt.resume_s')),
                  'safety.tilt_accel_confirm_deg': float(self._param('tilt.accel_confirm_deg'))})
        return p

    def _reflexes(self, now, v, w):
        """People and tilt on the command about to go out. Called with the lock held.
        -> (v, w, hard, note)."""
        note = None
        if self._param('people_wait') and self._param('objects_topic'):
            hold, pnote = self._people_wait.step(now)
            if pnote:
                note = pnote
            self._people_hold = hold
            if hold:
                v, w = 0.0, 0.0
        if self._param('backoff') and not self._people_hold:
            back, bnote = self._backoff.step(now, v, *(self._map_xy or (None, None)))
            if bnote:
                note = bnote
            if back is not None:
                v, w = back, 0.0
            elif bnote:
                # done backing: the carrot's controller recorded commands that never went out -- reset it
                self._enable_pub.publish(Bool(data=False))
                self._reenable_at = now + 0.3
        p = self._safety_params()
        if not p['safety.tilt_enabled']:
            return v, w, False, note
        tilted = self._envelope._tilt_gate(now, p)[0]
        if tilted and not self._was_tilted:
            self._tilt_tries, self._tilt_next_try = 0, now
            self._tilt_mark = True
            note = f'tilt {self._envelope.tilt_deg:.1f} deg: stop, back down the way it came'
        if not tilted and self._was_tilted:
            note = f'level again ({self._envelope.tilt_deg:.1f} deg): on'
            self._tilt_back_until = None
        self._was_tilted = tilted
        if tilted:
            if self._tilt_back_until is None and now >= self._tilt_next_try \
                    and self._tilt_tries < int(self._param('tilt.tries')):
                self._tilt_tries += 1
                self._tilt_back_until = now + float(self._param('tilt.backoff_s'))
            if self._tilt_back_until is not None and now < self._tilt_back_until:
                v, w = -float(self._param('tilt.backoff_v')), 0.0
            elif self._tilt_back_until is not None:
                self._tilt_back_until = None
                self._tilt_next_try = now + float(self._param('tilt.retry_s'))
        v, w, hard, _n = self._envelope.limit(now, v, w, p)
        return v, w, hard, note

    def _shaper_limits(self):
        return (float(self._param('max_linear_accel')), float(self._param('max_linear_decel')),
                float(self._param('max_angular_accel')), float(self._param('max_angular_decel')))

    def _publish_output(self):
        now = time.monotonic()
        with self._lock:
            target = self._last_model_cmd if (
                self._mission_active and self._motion_allowed and not self._stop_requested
            ) else Twist()
            if self._recovery_cmd is not None and self._mission_active and self._motion_allowed \
                    and not self._stop_requested:
                target = Twist()
                target.linear.x, target.angular.z = self._recovery_cmd
            dt = 0.0 if self._last_output_time is None else now - self._last_output_time
            self._last_output_time = now
            v, w = target.linear.x, target.angular.z
            note = None
            if self._mission_active:
                v, w, hard, note = self._reflexes(now, v, w)
                if hard:
                    self._shaper.cut(v, w)
            self._shaper.configure(*self._shaper_limits())
            linear, angular = self._shaper.step(v, w, dt)
        if note:
            self.get_logger().info(f'[reflex] {note}')
        output = Twist()
        output.linear.x = linear
        output.angular.z = angular
        self._cmd_pub.publish(output)

    def _publish_modality(self):
        """Select modality 4 (pose goal only) on the inference node.

        pose=True with the other three False is what compute_modality_id maps to
        4, the GPS-only modality: the model reads the goal_pose token and masks
        the satellite, goal-image and language ones. Satellite is False because
        no satellite tile is ever supplied -- the inference node feeds a black
        placeholder -- so any modality that reads that token navigates blind.
        """
        self._use_pose_pub.publish(Bool(data=True))
        self._use_satellite_pub.publish(Bool(data=False))
        self._use_image_pub.publish(Bool(data=False))
        self._use_lan_pub.publish(Bool(data=False))

    def _publish_carrot(self, lat: float, lon: float, bearing_deg: float):
        goal = NavSatFix()
        goal.latitude = lat
        goal.longitude = lon
        self._goal_gps_pub.publish(goal)
        # The heading the rover should have at the carrot: the route's own
        # direction there, in the SDK compass convention (0 = North,
        # clockwise-positive) that /erc/heading_deg uses. The model reads it as
        # cos/sin(goal - current heading); in its training data that difference
        # was within 20 deg for 88% of samples, because it was the heading the
        # robot really had on arrival. The constant 0.0 sent before meant
        # "arrive facing north" on every leg and so fed the model the rover's
        # absolute heading instead.
        self._goal_compass_pub.publish(Float32(data=float(bearing_deg)))

    def _start_motion(self, sequence: int):
        self._publish_modality()
        self._enable_pub.publish(Bool(data=True))
        with self._lock:
            self._motion_allowed = True
            self._stop_requested = False
            self._current_sequence = sequence

    def _request_stop(self):
        with self._lock:
            self._motion_allowed = False
            self._stop_requested = True
        self._enable_pub.publish(Bool(data=False))
        self._publish_zero()

    def _resume_motion(self):
        with self._lock:
            self._motion_allowed = True
            self._stop_requested = False
        # Re-assert the modality, not just the enable flag: if the inference
        # node restarted during the pause it would otherwise come back on its
        # own defaults (modality 0, satellite). LATCHED_QOS already covers the
        # restart case on its own; this is the belt to that pair of braces, and
        # it costs four Bool publishes on a path that runs once per checkpoint.
        self._publish_modality()
        self._enable_pub.publish(Bool(data=True))

    def _publish_zero(self):
        # Immediate, not shaped: the next shaped output must start from the zero
        # the rover was actually sent.
        with self._lock:
            self._shaper.reset()
        self._cmd_pub.publish(Twist())

    def _call_service_sync(self, client, request, timeout_s: float):
        """Call a service and block the calling thread until it completes or
        times out. _execute_callback runs on a MultiThreadedExecutor worker
        thread (not the main spin thread), so blocking here is fine -- it
        does not stall other callbacks, unlike call_async().result() from a
        single-threaded context."""
        if not client.wait_for_service(timeout_sec=timeout_s):
            return None
        future = client.call_async(request)
        event = threading.Event()
        future.add_done_callback(lambda _f: event.set())
        if not event.wait(timeout=timeout_s):
            return None
        try:
            return future.result()
        except Exception as e:
            self.get_logger().warn(f'Service call raised: {e}')
            return None

    def _generate_route(self, start_lat: float, start_lon: float,
                        target_lat: float, target_lon: float) -> List[Tuple[float, float]]:
        """Route for one leg (start -> target) as [(lat, lon), ...], start included.

        Calls erc_static_map/generate_costmap for this leg's own A (start)
        and B (target), then erc_static_map/plan_path with the response --
        passing utm_crs/origin_utm straight through, so this node never
        guesses or separately derives either one (see module docstring).
        Falls back to the straight line start -> target if either service is
        unavailable, times out, or fails, or if planning finds no path.
        """
        log = self.get_logger()
        straight = [(start_lat, start_lon), (target_lat, target_lon)]
        self._static_map = None

        costmap_req = GenerateCostmap.Request()
        costmap_req.origin_lat = start_lat
        costmap_req.origin_lon = start_lon
        costmap_req.checkpoint_lat = target_lat
        costmap_req.checkpoint_lon = target_lon

        costmap_resp = self._call_service_sync(
            self._costmap_client, costmap_req, float(self._param('costmap_service_timeout_s'))
        )
        if costmap_resp is None:
            log.warn('generate_costmap service unavailable or timed out; driving a straight line')
            return straight
        if not costmap_resp.success:
            log.warn(f'generate_costmap failed ({costmap_resp.message}); driving a straight line')
            return straight

        plan_req = PlanPath.Request()
        plan_req.origin_lat = start_lat
        plan_req.origin_lon = start_lon
        plan_req.checkpoint_lat = target_lat
        plan_req.checkpoint_lon = target_lon
        plan_req.costmap = costmap_resp.costmap
        plan_req.utm_crs = costmap_resp.utm_crs
        plan_req.origin_utm_x = costmap_resp.origin_utm_x
        plan_req.origin_utm_y = costmap_resp.origin_utm_y

        plan_resp = self._call_service_sync(
            self._planner_client, plan_req, float(self._param('planner_service_timeout_s'))
        )
        if plan_resp is None:
            log.warn('plan_path service unavailable or timed out; driving a straight line')
            return straight
        if not plan_resp.success or len(plan_resp.path.poses) < 2:
            log.warn(f'plan_path failed ({plan_resp.message}); driving a straight line')
            return straight

        occupancy = self._grid_occupancy(costmap_resp.costmap)
        if occupancy is not None:
            self._static_map = (*occupancy, costmap_resp.utm_crs,
                                costmap_resp.origin_utm_x, costmap_resp.origin_utm_y)
        route = self._path_to_route(
            plan_resp.path, costmap_resp.utm_crs,
            (costmap_resp.origin_utm_x, costmap_resp.origin_utm_y),
            costmap=costmap_resp.costmap,
        )
        return route if len(route) >= 2 else straight

    @staticmethod
    def _grid_occupancy(grid):
        """(occupied[row, col], resolution, origin_x, origin_y) from an OccupancyGrid."""
        h, w = grid.info.height, grid.info.width
        if h == 0 or w == 0 or grid.info.resolution <= 0.0:
            return None
        data = np.asarray(grid.data, dtype=np.int16).reshape((h, w))
        return (data >= LETHAL_COST,
                float(grid.info.resolution),
                float(grid.info.origin.position.x),
                float(grid.info.origin.position.y))

    @staticmethod
    def _segment_is_clear(occ, res, ox, oy, p, q, step_ratio=0.4):
        """Is the straight segment p->q free of lethal cells?

        Sampled at 0.4 of a cell, which cannot skip over a cell whose width is
        one full cell. A leaving-the-grid segment counts as blocked: off-map is
        exactly the terrain nothing has checked.
        """
        h, w = occ.shape
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = math.hypot(dx, dy)
        n = max(1, int(math.ceil(length / (step_ratio * res))))
        for i in range(n + 1):
            t = i / n
            c = int(math.floor((p[0] + dx * t - ox) / res))
            r = int(math.floor((p[1] + dy * t - oy) / res))
            if not (0 <= c < w and 0 <= r < h) or occ[r, c]:
                return False
        return True

    @classmethod
    def _shortcut_path(cls, points, grid, max_spacing_m):
        """Greedy line-of-sight shortcutting: the fewest waypoints such that every
        straight segment between consecutive ones is obstacle-free.

        This replaces "keep 10 evenly indexed poses", which discarded exactly the
        detail the planner existed to produce -- every detour finer than the
        sampling interval became a straight line nobody had checked.

        Look-ahead is capped at max_spacing_m, which both bounds the segment
        length and keeps this O(n * cap) instead of O(n^2) on a long open run.
        """
        occupancy = cls._grid_occupancy(grid)
        if occupancy is None or len(points) < 2:
            return list(points)
        occ, res, ox, oy = occupancy

        out = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:
            best = anchor + 1
            for j in range(anchor + 1, len(points)):
                if math.dist(points[anchor], points[j]) > max_spacing_m:
                    break
                # Stop extending at the first blocked segment rather than
                # scanning past it: a farther point being visible again does not
                # make the segment through the obstacle safe.
                if not cls._segment_is_clear(occ, res, ox, oy, points[anchor], points[j]):
                    break
                best = j
            out.append(points[best])
            anchor = best
        return out

    @staticmethod
    def _resample_by_distance(points, spacing_m):
        """Fallback when no usable costmap is available: keep the endpoints and one
        point roughly every spacing_m. Still follows the planned path -- unlike a
        fixed count, the sampling interval does not grow with the leg length."""
        if len(points) < 2:
            return list(points)
        out = [points[0]]
        for pt in points[1:]:
            if math.dist(out[-1], pt) >= spacing_m:
                out.append(pt)
        if out[-1] != points[-1]:
            out.append(points[-1])
        return out

    def _path_to_route(self, path, utm_crs: str, origin_utm: Tuple[float, float],
                       costmap=None) -> List[Tuple[float, float]]:
        """Reduce a planned Path to a GPS route, preserving obstacle avoidance.

        utm_crs / origin_utm are the SAME values erc_static_map_node used to
        build the costmap this path was planned over (passed straight
        through from the GenerateCostmap response -- see _generate_route),
        so this is a direct inverse of that node's local-ENU -> UTM -> GPS
        chain rather than a guess. The first point, where the rover stood when
        the leg was planned, is kept: the carrot needs the first segment.
        """
        import pyproj

        poses = path.poses
        if len(poses) < 2:
            return []

        max_spacing = float(self._param('max_waypoint_spacing_m'))
        points = [(ps.pose.position.x, ps.pose.position.y) for ps in poses]

        if costmap is not None:
            kept = self._shortcut_path(points, costmap, max_spacing)
            self.get_logger().info(
                f'Path reduced {len(points)} -> {len(kept)} route points by line-of-sight '
                f'shortcutting (max spacing {max_spacing:.0f} m)')
        else:
            kept = self._resample_by_distance(points, max_spacing)
            self.get_logger().warn(
                f'No costmap available to verify route segments; falling back to '
                f'distance resampling ({len(points)} -> {len(kept)} points). Straight '
                f'lines between these are NOT checked against obstacles.')

        origin_x, origin_y = origin_utm
        transformer = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

        route = []
        for x, y in kept:
            lon, lat = transformer.transform(x + origin_x, y + origin_y)
            route.append((lat, lon))
        return route

    def _fetch_checkpoints(self):
        response = requests.post(
            self._param('checkpoint_list_url'), json={}, timeout=self._param('http_timeout_s')
        )
        response.raise_for_status()
        payload = response.json()
        checkpoints = [
            Checkpoint(
                checkpoint_id=int(item['id']),
                sequence=int(item['sequence']),
                latitude=float(item['latitude']),
                longitude=float(item['longitude']),
            )
            for item in payload['checkpoints_list']
        ]
        checkpoints.sort(key=lambda item: item.sequence)
        return checkpoints, int(payload.get('latest_scanned_checkpoint', 0))

    def _post_checkpoint_reached(self):
        response = requests.post(
            self._param('checkpoint_reached_url'), json={}, timeout=self._param('http_timeout_s')
        )
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError):
            payload = {}
        return response.status_code, payload

    def _follow_route(self, goal_handle, checkpoint: Checkpoint, route, arrival_threshold_m: float) -> bool:
        """Drive `route` by streaming a carrot to the inference node.

        The carrot is the route point carrot_distance_m of arc length ahead of
        the rover's projection onto the route, and its heading is the route's
        own direction there. Returns True once the rover is within
        arrival_threshold_m of the checkpoint, False if the mission is canceled.
        """
        frame, pts, cum = route_to_local(route)
        odom = self._param('local_replan') and self._param('local_map_pose') == 'odom'
        if odom:
            # one frame for the whole mission; the route and the rover where the map has them (OdomPose)
            with self._gps_condition:
                if self._odom_frame is None:
                    self._odom_frame = frame
                    self._odom_pose.reset(*latlon_to_local(frame, *route[0]))
                frame = self._odom_frame
                pts = np.array([latlon_to_local(frame, lat, lon) for lat, lon in route], float) - self._odom_pose.corr
                pts[0] = (self._odom_pose.x, self._odom_pose.y)
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        goal_e, goal_n = latlon_to_local(frame, checkpoint.latitude, checkpoint.longitude)
        replanner = None
        if self._param('local_replan'):
            lp_params = {n: self._param(f'local.{n}') for n in local_planner.DEFAULTS}
            prev = getattr(self, '_mission_map', None)
            if lp_params['keep_map'] and prev is not None:
                # the last leg's map comes along (walls seen stay known): this leg's origin in the last frame
                old_replanner, old_frame = prev
                offset = latlon_to_local(old_frame, frame[0], frame[1])
                replanner = local_planner.LocalReplanner(pts, previous=old_replanner, offset=offset, **lp_params)
            else:
                replanner = local_planner.LocalReplanner(pts, **lp_params)
            self._mission_map = (replanner, frame)
            extra_lethal = self._static_lethal(frame, shift=self._odom_pose.corr if odom else None)
            with self._lock:
                self._scans.clear()
                self._grids.clear()
            self.get_logger().info(
                f'Local replanning ON; leg frame origin ({frame[0]:.8f}, {frame[1]:.8f}), '
                f'map {replanner.map.w}x{replanner.map.h} cells, static OSM costmap '
                f'{"used" if extra_lethal else "not available"}, rover pose from '
                + ('odometry (GPS - odometry so far: %.1f, %.1f m)' % tuple(self._odom_pose.corr) if odom
                   else 'the GPS') + '.')
            self._publish_local_route(pts)
        recovery = None
        if replanner is not None and (self._param('recovery.look') or self._param('recovery.explore')):
            recovery = local_recovery.BlockedRecovery(
                **{n: self._param(f'recovery.{n}') for n in local_recovery.DEFAULTS})
            self.get_logger().info(f"Blocked-route recovery ON (look={self._param('recovery.look')}, "
                                   f"explore={self._param('recovery.explore')}).")
        self._publish_path(self._global_route_pub, pts)
        last_map_publish = 0.0
        lookahead = float(self._param('carrot_distance_m'))
        period = 1.0 / float(self._param('carrot_rate_hz'))
        total = float(cum[-1])
        s_proj = 0.0
        started = False
        last_publish = 0.0
        reported_quarter = 0
        with self._gps_condition:
            anchor_epoch = self._anchor_epoch
            try:
                while not goal_handle.is_cancel_requested:
                    if self._reenable_at is not None and time.monotonic() >= self._reenable_at:
                        self._reenable_at = None
                        self._enable_pub.publish(Bool(data=True))
                    if self._anchor_epoch != anchor_epoch:
                        anchor_epoch = self._anchor_epoch
                        if replanner is not None:
                            # everything in it was placed with the heading before the jump
                            replanner = local_planner.LocalReplanner(
                                pts, **{n: self._param(f'local.{n}') for n in local_planner.DEFAULTS})
                            self._mission_map = (replanner, frame)
                            self._scans.clear()
                            self._grids.clear()
                            self.get_logger().warn('Heading (re-)anchored mid-leg: local map cleared.')
                    if self._current_lat is not None and self._current_lon is not None:
                        east, north = latlon_to_local(frame, self._current_lat, self._current_lon)
                        remaining = math.hypot(goal_e - east, goal_n - north)
                        self._current_distance_m = remaining
                        if remaining <= arrival_threshold_m:
                            return True
                        # the GPS says how far the checkpoint is (above); the map's pose says where the rover
                        # and the checkpoint are for everything else (local_map_pose)
                        mx, my, gx, gy = east, north, goal_e, goal_n
                        if odom:
                            mx, my = self._odom_pose.x, self._odom_pose.y
                            gx, gy = self._odom_pose.to_map(goal_e, goal_n)
                            if math.hypot(gx - pts[-1][0], gy - pts[-1][1]) > 0.5:
                                # the GPS's view of the checkpoint moved: so does the route's end
                                pts = np.array(pts, float)
                                pts[-1] = (gx, gy)
                                cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                                total = float(cum[-1])
                                self._publish_local_route(pts)
                        self._map_xy = (mx, my)
                        s_proj = project_forward(pts, cum, mx, my, s_proj)
                        now = time.monotonic()
                        self._publish_rover_leg(mx, my)
                        if replanner is not None:
                            new_pts, note = self._local_step(replanner, now, mx, my, pts, cum, s_proj,
                                                             extra_lethal,
                                                             check=recovery is None or not recovery.active)
                            if new_pts is not None:
                                pts = new_pts
                                cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                                total, s_proj, reported_quarter = float(cum[-1]), 0.0, 0
                                self._publish_local_route(pts)
                                if recovery is not None and self._heading_deg is not None:
                                    dnote = recovery.detour_look(now, mx, my, math.radians(90.0 - self._heading_deg),
                                                                 (gx, gy), new_pts)
                                    if dnote:
                                        self.get_logger().info(dnote)
                            if recovery is not None and self._heading_deg is not None:
                                new_pts = self._recovery_step(recovery, note, now, mx, my, gx, gy,
                                                              replanner, pts, cum, s_proj, extra_lethal)
                                if new_pts is not None:
                                    pts = new_pts
                                    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                                    total, s_proj, reported_quarter = float(cum[-1]), 0.0, 0
                                    self._publish_local_route(pts)
                            if now - last_map_publish >= 1.0 / float(self._param('local_costmap_rate_hz')):
                                last_map_publish = now
                                self._publish_local_map(replanner.map)
                                if extra_lethal is not None:
                                    self._publish_static_layer(replanner.map, extra_lethal)
                        if now - last_publish >= period:
                            last_publish = now
                            carrot_e, carrot_n, carrot_bearing = point_at(pts, cum, s_proj + lookahead)
                            self._publish_carrot_point(carrot_e, carrot_n)
                            # the carrot controller places /goal_gps against the GPS: hand it the carrot where
                            # it is from the rover in the map, put next to where the GPS has the rover now
                            self._publish_carrot(*local_to_latlon(frame, east + carrot_e - mx, north + carrot_n - my),
                                                 carrot_bearing)
                            if not started:
                                # Only once a goal is out: the inference node will
                                # not drive a pose goal it has not received.
                                self._start_motion(checkpoint.sequence)
                                started = True
                            self._publish_feedback(goal_handle, checkpoint.sequence, remaining, 'navigating')
                        quarter = int(4 * s_proj / total) if total > 0.0 else 0
                        if quarter > reported_quarter:
                            reported_quarter = quarter
                            self.get_logger().info(
                                f'  {100 * s_proj / total:.0f}% of the route ({s_proj:.1f}/{total:.1f} m), '
                                f'{remaining:.1f} m to the checkpoint')
                    self._gps_condition.wait(timeout=period)
                return False
            finally:
                # a leg never ends with the rover held by a recovery or the carrot left disabled
                self._recovery_cmd = None
                if self._reenable_at is not None:
                    self._reenable_at = None
                    self._enable_pub.publish(Bool(data=True))

    def _within(self, checkpoint: Checkpoint, radius_m: float) -> bool:
        with self._lock:
            if self._current_lat is None:
                return False
            frame, _pts, _cum = route_to_local([(self._current_lat, self._current_lon)])
        east, north = latlon_to_local(frame, checkpoint.latitude, checkpoint.longitude)
        return math.hypot(east, north) <= radius_m

    def _anchor_drive(self, goal_handle, checkpoint: Checkpoint) -> bool:
        """Drive straight ahead until heading_node's gyro_gps heading is anchored.

        The goal is dead ahead by the provisional heading, so the carrot drives straight
        whatever that heading's error; its side-step and obstacle stop stay active. Ends
        when anchored, after anchor_drive_max_m or anchor_drive_timeout_s -- then the leg
        goes on with the provisional heading and heading_node keeps trying on the way.
        Returns False only if the mission was canceled.
        """
        max_m = float(self._param('anchor_drive_max_m'))
        timeout = float(self._param('anchor_drive_timeout_s'))
        with self._gps_condition:
            t0 = time.monotonic()
            while self._current_lat is None or self._heading_deg is None:
                if goal_handle.is_cancel_requested or time.monotonic() - t0 > 10.0:
                    self.get_logger().warn('Anchor drive skipped: no position or heading yet.')
                    return not goal_handle.is_cancel_requested
                self._gps_condition.wait(timeout=0.5)
            frame, _pts, _cum = route_to_local([(self._current_lat, self._current_lon)])
            heading = self._heading_deg
        yaw = math.radians(90.0 - heading)
        # well past the end, so the carrot never slows down for it
        ahead = max_m + 10.0
        goal = local_to_latlon(frame, ahead * math.cos(yaw), ahead * math.sin(yaw))
        self.get_logger().warn(
            f'Heading not anchored yet (heading_node gyro_gps): driving straight ahead, up to '
            f'{max_m:.0f} m, so the GPS can anchor it.')
        self._publish_carrot(goal[0], goal[1], heading)
        self._start_motion(checkpoint.sequence)
        t0 = time.monotonic()
        last_feedback = 0.0
        with self._gps_condition:
            while not goal_handle.is_cancel_requested:
                east, north = latlon_to_local(frame, self._current_lat, self._current_lon)
                driven = math.hypot(east, north)
                if self._heading_anchored:
                    self.get_logger().info(f'Heading anchored after {driven:.1f} m of anchor drive.')
                    break
                if driven >= max_m or time.monotonic() - t0 > timeout:
                    self.get_logger().warn(
                        f'Heading still not anchored after {driven:.1f} m / {time.monotonic() - t0:.0f} s: '
                        f'going on with the provisional heading; heading_node keeps trying on the way.')
                    break
                if time.monotonic() - last_feedback > 1.0:
                    last_feedback = time.monotonic()
                    self._publish_feedback(goal_handle, checkpoint.sequence, self._current_distance_m,
                                           'anchoring_heading')
                self._gps_condition.wait(timeout=0.3)
        self._request_stop()
        return not goal_handle.is_cancel_requested

    def _recovery_step(self, recovery, note, now, east, north, goal_e, goal_n, replanner, pts, cum, s_proj,
                       extra_lethal=None):
        """Blocked-route recovery (local_recovery.py). -> new route pts or None. Lock held."""
        yaw = math.radians(90.0 - self._heading_deg)
        if note.startswith('[local-plan] blocked'):
            gb = math.atan2(goal_n - north, goal_e - east) - yaw
            gb = (gb + math.pi) % (2 * math.pi) - math.pi
            idle = now - self._reflex_busy_t > 1.0
            if recovery.trigger(now, yaw, gb, reflex_idle=idle, no_path='no path' in note):
                self.get_logger().info('[recover] route blocked: taking the rover '
                                       + ('(look)' if recovery.p['look'] else '(explore)'))
        was_active = recovery.active
        cmd, new_pts, rnote = recovery.step(now, east, north, yaw, replanner, pts, cum, s_proj,
                                            (goal_e, goal_n), extra_lethal)
        if rnote:
            self.get_logger().info(rnote)
        self._recovery_cmd = cmd if recovery.active else None
        if was_active and not recovery.active:
            # back to the carrot: toggling enable resets its controller (whose delay
            # compensation recorded commands that never reached the rover) and its side-step.
            # 0.3 s apart: the topic is latched with depth 1, and false+true published together
            # can reach the carrot as a single true -- no transition, no reset
            self._enable_pub.publish(Bool(data=False))
            self._reenable_at = now + 0.3
        return new_pts

    def _local_step(self, replanner, now, east, north, pts, cum, s_proj, extra_lethal, check=True):
        """Fold pending scans into the map, then maybe replan. Called with the lock held.
        -> (new route pts or None, the planner's note)."""
        scans, self._scans = self._scans, []
        grids, self._grids = self._grids, []
        for _t, stamp, cx, cy, obstacle, heading_deg in grids:
            if heading_deg is None:
                continue
            yaw = math.radians(90.0 - heading_deg)
            keep = self._people_mask.filter_cells(self._frame_time(stamp), yaw, cx, cy)
            replanner.observe_cells(_t, east, north, yaw, cx[keep], cy[keep], obstacle[keep])
        for _t, scan, heading_deg in scans:
            if heading_deg is None or self._param('map_source') == 'cells':
                continue
            r = np.asarray(scan.ranges, float)
            bearings = np.degrees(scan.angle_min + np.arange(len(r)) * scan.angle_increment)
            # the profile reports range_max where it found nothing: free, not a hit
            hit = np.isfinite(r) & (r < scan.range_max - 0.05)
            r = np.where(np.isfinite(r), r, scan.range_max)
            yaw = math.radians(90.0 - heading_deg)
            r, hit = self._people_mask.filter(self._frame_time(scan.header.stamp), yaw, bearings, r, hit)
            replanner.observe(_t, east, north, yaw, bearings, r, hit)
        if self._tilt_mark and self._heading_deg is not None:
            # what tipped the rover is ahead of it: an obstacle, so the route goes round it
            self._tilt_mark = False
            yaw = math.radians(90.0 - self._heading_deg)
            m = replanner.map
            d = float(self._param('tilt.mark_m'))
            for along in (0.5 * d, d):
                for side in (-0.3, 0.0, 0.3):
                    x = east + along * math.cos(yaw) - side * math.sin(yaw)
                    y = north + along * math.sin(yaw) + side * math.cos(yaw)
                    row, col = (int(v) for v in m.cell(x, y))
                    if 0 <= row < m.h and 0 <= col < m.w:
                        m.L[row, col] = m.p['max_logodds']
                        m.seen[row, col] = True
            m._dist = None
        if not check:
            return None, ''
        new_pts, note = replanner.check(now, east, north, pts, cum, s_proj, extra_lethal)
        # two call sites: rclpy raises if one call site changes severity
        if note and new_pts is not None:
            self.get_logger().info(note)
        elif note:
            self.get_logger().warn(note)
        return new_pts, note

    def _static_lethal(self, frame, shift=None):
        """xs, ys in the leg frame -> lethal in this leg's OSM costmap (building
        footprints), so a local detour cannot go through a building. None if
        the leg has no costmap (straight-line fallback). shift: OdomPose.corr, read at
        each call (map + corr = the GPS's frame, which OSM is in)."""
        if self._static_map is None:
            return None
        import pyproj
        occ, res, ox, oy, utm_crs, origin_x, origin_y = self._static_map
        to_utm = pyproj.Transformer.from_crs('EPSG:4326', utm_crs, always_xy=True)
        h, w = occ.shape

        def lethal(xs, ys):
            xs, ys = np.asarray(xs, float), np.asarray(ys, float)
            if shift is not None:
                xs, ys = xs + float(shift[0]), ys + float(shift[1])
            lat, lon = local_to_latlon(frame, xs, ys)
            ux, uy = to_utm.transform(lon, lat)
            c = np.floor((np.asarray(ux) - origin_x - ox) / res).astype(int)
            r = np.floor((np.asarray(uy) - origin_y - oy) / res).astype(int)
            inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            out = np.zeros(np.shape(xs), bool)
            out[inside] = occ[r[inside], c[inside]]
            return out
        return lethal

    def _publish_local_map(self, cmap):
        """The local map as an OccupancyGrid in the leg frame ('leg_local', east/north
        metres from the leg origin logged at leg start): -1 unseen, 0-100 from log-odds."""
        g = OccupancyGrid()
        g.header.stamp = self.get_clock().now().to_msg()
        g.header.frame_id = 'leg_local'
        g.info.resolution = float(cmap.p['resolution_m'])
        g.info.width, g.info.height = cmap.w, cmap.h
        g.info.origin.position.x, g.info.origin.position.y = float(cmap.ox), float(cmap.oy)
        prob = 100.0 / (1.0 + np.exp(-cmap.L))
        data = np.where(cmap.seen, np.clip(prob, 0, 100), -1).astype(np.int8)
        g.data = data.ravel().tolist()
        self._local_map_pub.publish(g)

    def _publish_static_layer(self, cmap, lethal):
        """The OSM layer (buildings) on the local map's grid, as A* sees it: 100 lethal, 0 not."""
        rr, cc = np.mgrid[0:cmap.h, 0:cmap.w]
        xs, ys = cmap.centre(rr, cc)
        g = OccupancyGrid()
        g.header.stamp = self.get_clock().now().to_msg()
        g.header.frame_id = 'leg_local'
        g.info.resolution = float(cmap.p['resolution_m'])
        g.info.width, g.info.height = cmap.w, cmap.h
        g.info.origin.position.x, g.info.origin.position.y = float(cmap.ox), float(cmap.oy)
        g.data = np.where(lethal(xs.ravel(), ys.ravel()), 100, 0).astype(np.int8).tolist()
        self._static_layer_pub.publish(g)

    def _publish_rover_leg(self, east, north):
        """leg_local -> rover_leg: the position the carrot projects, the compass yaw."""
        if self._heading_deg is None:
            return
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = 'leg_local', 'rover_leg'
        t.transform.translation.x, t.transform.translation.y = float(east), float(north)
        yaw = math.radians(90.0 - self._heading_deg)
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        out = [t]
        parent = self._param('leg_tf_parent')
        if parent and self._odom_last is not None:
            # parent -> leg_local such that rover_leg lands on base_link: the local map, its route and the
            # carrot then show in any display frame of the map -> odom -> base_link tree
            ox, oy, oyaw = self._odom_last
            th = oyaw - yaw
            p = TransformStamped()
            p.header.stamp = t.header.stamp
            p.header.frame_id, p.child_frame_id = parent, 'leg_local'
            p.transform.translation.x = ox - (math.cos(th) * east - math.sin(th) * north)
            p.transform.translation.y = oy - (math.sin(th) * east + math.cos(th) * north)
            p.transform.rotation.z, p.transform.rotation.w = math.sin(th / 2.0), math.cos(th / 2.0)
            out.append(p)
        self._tf.sendTransform(out)

    def _publish_carrot_point(self, east, north):
        p = PointStamped()
        p.header.stamp = self.get_clock().now().to_msg()
        p.header.frame_id = 'leg_local'
        p.point.x, p.point.y = float(east), float(north)
        self._carrot_pub.publish(p)

    def _publish_local_route(self, pts):
        self._publish_path(self._local_route_pub, pts)

    def _publish_path(self, pub, pts):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'leg_local'
        for x, y in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            path.poses.append(ps)
        pub.publish(path)

    def _publish_feedback(self, goal_handle, sequence: int, distance: float, state: str):
        feedback = StartMission.Feedback()
        feedback.current_checkpoint_sequence = sequence
        feedback.distance_m = distance
        feedback.state = state
        goal_handle.publish_feedback(feedback)

    def _verification_loop(self, goal_handle, checkpoint: Checkpoint):
        while not goal_handle.is_cancel_requested:
            status, payload = self._post_checkpoint_reached()
            if status == 200:
                return True, bool(payload.get('mission_completed', False)), payload
            if status == 400:
                self.get_logger().warn('Checkpoint endpoint rejected the checkpoint; resuming approach.')
                self._resume_motion()
                return False, False, payload
            if status == 503:
                self.get_logger().warn('Final stop was not confirmed; holding zero and retrying.')
                self._request_stop()
                self._publish_feedback(goal_handle, checkpoint.sequence, 0.0, 'confirming_stop')
                with self._gps_condition:
                    self._gps_condition.wait(timeout=float(self._param('verification_retry_s')))
                continue
            raise RuntimeError(f'checkpoint-reached returned HTTP {status}')
        return False, False, {}

    def _execute_callback(self, goal_handle):
        result = StartMission.Result()
        try:
            checkpoints, latest_scanned = self._fetch_checkpoints()
            start_sequence = latest_scanned + 1 if goal_handle.request.resume_from_latest_scanned else 1
            self._mission_map = None            # local.keep_map: a new mission starts with an empty map
            self._odom_frame = None             # local_map_pose odom: a new mission, a new frame
            checkpoint_index = next(
                (index for index, item in enumerate(checkpoints) if item.sequence >= start_sequence),
                len(checkpoints),
            )
            if checkpoint_index >= len(checkpoints):
                goal_handle.succeed()
                result.success = True
                result.mission_completed = True
                result.last_checkpoint_sequence = latest_scanned
                result.message = 'Mission already completed according to checkpoint-list.'
                return result

            with self._lock:
                self._mission_active = True
                self._motion_allowed = False
                self._stop_requested = True
                self._envelope.arm()          # the attitude now is "level": the tilt stop counts from it
                self._was_tilted, self._tilt_back_until = False, None

            arrival_for_sequence = None
            arrival_threshold_m = float(self._param('checkpoint_proximity_m'))
            while checkpoint_index < len(checkpoints):
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    result.message = 'Mission canceled.'
                    return result

                checkpoint = checkpoints[checkpoint_index]
                if arrival_for_sequence != checkpoint.sequence:
                    arrival_for_sequence = checkpoint.sequence
                    arrival_threshold_m = float(self._param('checkpoint_proximity_m'))
                # heading_node gyro_gps not anchored yet: drive straight ahead first -- unless this
                # checkpoint is already within reach (the start one, mission_botswana), which needs
                # no heading; the next leg anchors then
                if self._heading_anchored is False and float(self._param('anchor_drive_max_m')) > 0.0 \
                        and not self._within(checkpoint, arrival_threshold_m):
                    if not self._anchor_drive(goal_handle, checkpoint):
                        goal_handle.canceled()
                        result.message = 'Mission canceled.'
                        return result
                with self._lock:
                    start_lat = self._current_lat if self._current_lat is not None else checkpoint.latitude
                    start_lon = self._current_lon if self._current_lon is not None else checkpoint.longitude

                route = self._generate_route(start_lat, start_lon, checkpoint.latitude, checkpoint.longitude)
                self.get_logger().info(
                    f'Navigating to checkpoint sequence {checkpoint.sequence} '
                    f'({checkpoint.latitude:.8f}, {checkpoint.longitude:.8f}) along a {len(route)}-point '
                    f'route, carrot {float(self._param("carrot_distance_m")):.1f} m ahead, '
                    f'arrival within {arrival_threshold_m:.1f} m.'
                )
                if not self._follow_route(goal_handle, checkpoint, route, arrival_threshold_m):
                    goal_handle.canceled()
                    result.message = 'Mission canceled.'
                    return result

                self._request_stop()
                self._publish_feedback(goal_handle, checkpoint.sequence, self._current_distance_m,
                                       'confirming_checkpoint')
                self.get_logger().info(
                    f'Within {arrival_threshold_m:.1f} m of checkpoint {checkpoint.sequence} '
                    f'({self._current_distance_m:.1f} m); asking the SDK to confirm.')
                reached, mission_completed, payload = self._verification_loop(goal_handle, checkpoint)
                if not reached:
                    if goal_handle.is_cancel_requested:
                        goal_handle.canceled()
                        result.message = 'Mission canceled.'
                        return result
                    # Rejected, so the SDK's radius is tighter than ours. The
                    # rover is already inside our radius, so re-approaching with
                    # it would re-post from the same spot forever: close in first.
                    tighter = max(float(self._param('min_checkpoint_proximity_m')), 0.5 * arrival_threshold_m)
                    self.get_logger().warn(
                        f'Checkpoint {checkpoint.sequence} rejected at {self._current_distance_m:.1f} m; '
                        f'approaching again until within {tighter:.1f} m.')
                    arrival_threshold_m = tighter
                    continue

                result.last_checkpoint_sequence = checkpoint.sequence
                last_sequence = max(item.sequence for item in checkpoints)
                self.get_logger().info(
                    f'Checkpoint {checkpoint.sequence} CONFIRMED by the SDK ({checkpoint.sequence}/{last_sequence})'
                    + (': mission completed.' if mission_completed else '.'))
                if mission_completed:
                    goal_handle.succeed()
                    result.success = True
                    result.mission_completed = True
                    result.message = payload.get('message', 'Mission completed.')
                    return result

                next_sequence = int(payload.get('next_checkpoint_sequence', checkpoint.sequence + 1))
                checkpoint_index = next(
                    (index for index, item in enumerate(checkpoints) if item.sequence >= next_sequence),
                    len(checkpoints),
                )

            goal_handle.succeed()
            result.success = True
            result.mission_completed = True
            result.message = 'All checkpoints processed.'
            return result
        except Exception as exc:
            self.get_logger().error(f'Mission failed: {exc}')
            goal_handle.abort()
            result.success = False
            result.message = str(exc)
            return result
        finally:
            self._enable_pub.publish(Bool(data=False))
            with self._lock:
                self._mission_active = False
                self._motion_allowed = False
                self._stop_requested = True
            self._publish_zero()

    def destroy_node(self):
        self._action_server.destroy()
        self._publish_zero()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CheckpointControllerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
