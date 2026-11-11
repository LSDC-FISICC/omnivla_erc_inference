"""The outdoor GPS mission with carrot_controller_node's drive_mode reactive, against today's polar
drive, in controller_sim's obstacle worlds -- on the team's own Mini+ plant and on the competition one.

    PY=~/lsdc/erc-omni-vla/.venv/bin/python3
    $PY reactive_check.py --seeds 6                       # table
    $PY reactive_check.py --seeds 6 --plants mini --fails

Configurations (what the launch would run):
    polar          polar law + obstacle_sidestep + local_replan + recovery.explore: the
                   recommended outdoor setting of 28-sept (84/84, 0 hits on the competition plant)
    reactive       ReactiveDrive on the carrot's bearing, no local map
    reactive+lp    + local_replan + recovery.explore (the A* detour gives the carrot)
    reactive+lp-corr  the same with the corridor rule (local.unseen_extend_m 0.1)
    reactive+goal  reactive drive, A* to the checkpoint over a map kept for the whole mission (goal_mode,
                   keep_map), corridor rule, recovery.explore: for routes nobody knows beforehand
    reactive-c4    reactive alone with the carrot 4 m ahead (instead of replanning, aim further
                   along the route)
    <config>+odom  the same with the local map on dead reckoning (local_map_pose odom, OdomPose):
                   e.g. reactive+goal+odom
    <config>+fix   ... + recovery.detour_look and the backoff reflex (30-oct): e.g. reactive+goal+odom+fix
                   (+look / +back: one of the two)
    <config>+wide  local.inflate_m 0.30 and local.map_fov_deg 80 (LP_WIDE); flags combine in any order
    <config>+turn  recovery.turnback_look; +trail local.trail_m 0.15 (30-oct evening); +i30 inflate_m 0.30
    <config>+drift the heading drifts with turning (RoverModel turn_scale_err 0.09, turn_sigma_deg 0.5: 3-nov)
    <config>+keep  local.forget_turn_deg and the route's turn hysteresis (LP_KEEP, 3-nov)
    <config>+cells the local map fed the 2.5D grid of erc_perception.height_grid (map_source cells, 3-nov)
    <config>+jump  +drift, harder (turn_scale_err 0.15, turn_sigma_deg 1.5): the 10-80 deg heading steps of 6-nov
    <config>+slew  the GPS's correction of the drift taken back at 5 deg/s instead of at once (heading_node
                   correction_slew_dps, 11-nov)
    <config>+piv   ReactiveDrive pivot_exit_deg 20 (finish a turn in place); +bsw blocked_switch_m 0.5;
                   +kw k_w_moving 0.45 (Galileo, 6-nov); +turns all three (11-nov)
--plants galileo: mini with the turn measured on the Galileo plaza (6-nov): 0.45 moving, ~1.05 in place.
Columns pivots/min and pdp/min (pivot -> drive under 3 s -> pivot) and wflips/min (sign changes of the commanded
turn), means over the runs, measure the jerky turning of 6-nov.
--gps-sigma/--gps-tau set the position estimate's error (Gauss-Markov; the plants' default 0.2 m / 3 s
is a good RTK-less fix; the Galileo plaza's wandered metres over tens of seconds, 30-oct).
The reactive drive is the robot's own code (erc_controller/reactive_drive.py) through the same
inputs carrot_controller_node gives it; the profile here is instantaneous (no 0.5 s image lag).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import cs, obs  # noqa: E402
from erc_controller.reactive_drive import ReactiveDrive  # noqa: E402

SCENARIOS = 'hedge,planter,wall,kerb,chicane,post,straight,zigzag,mission_16sept'
UNKNOWN = 'walkway,walkway_back,wall_long,dead_end,ramp_left'
PROXIMITY = 4.0             # checkpoint_proximity_m as in the field (the node's default 8 m reaches through walls)
# recommended 28-sept: rejoin with A*'s own unseen rule, explore when there is no path
LP = dict(rejoin_respects_unseen=True, unseen_extend_m=2.5)
# corridor rule (loop_patrol.LOCAL_INDOOR): in a 2 m walkway every unseen cell is near a wall; with 2.5 m all of
# them are lethal and A* answers "no path" (Galileo plaza, 29-oct)
LP_CORRIDOR = dict(rejoin_respects_unseen=True, unseen_extend_m=0.1)
# unknown routes: plan to the checkpoint over a map kept for the whole mission (local_planner goal_mode)
LP_GOAL = dict(rejoin_respects_unseen=True, unseen_extend_m=0.1, goal_mode=True, keep_map=True)
LP_GOAL_U5 = dict(LP_GOAL, unseen_weight=5.0)     # seen-free ground preferred more strongly over unseen
REC = dict(explore=True, look=False)
# 3-nov: forget what was seen more than 360 deg of turning ago; keep a route that is blocked further than
# keep_route_m ahead rather than switch to one turning more than switch_turn_deg away from it
LP_KEEP = dict(forget_turn_deg=360.0, switch_turn_deg=90.0, keep_route_m=2.0)
# 30-oct (Galileo): the planter-plaza exit (~1 m) and the gap at the ramp's top closed in the map with
# inflate_m 0.45 and the +-20 deg map; 0.30 and +-40 deg kept both open (map_pose_replay over the bags)
LP_WIDE = dict(inflate_m=0.30, map_fov_deg=80.0)

PLANTS = {
    # config/rover_dynamics.yaml (12-oct): dead time 0.65 s, tau 0.74 / 0.62 s, k_v 1.07, moves from
    # 0.10 m/s; moving k_w = 1.03 + 0.40 v (~1.1 at 0.2 m/s); in place 1.7 (|w| - 0.10) ~ 1.13 at 0.3
    'mini': dict(delay_s=0.65, tau_v=0.74, tau_w=0.62, k_v=1.07, k_w_moving=1.11, k_w_in_place=1.13,
                 v_breakaway=0.08, w_breakaway=0.12),
    'competition': {},
    # mission_galileo_1106_*: steady commands, gyro 1 s later -- moving 0.39-0.53 (LS 0.51-0.53), in place at
    # 0.30 0.97-1.10
    'galileo': dict(delay_s=0.65, tau_v=0.74, tau_w=0.62, k_v=1.07, k_w_moving=0.45, k_w_in_place=1.05,
                    v_breakaway=0.08, w_breakaway=0.12),
}
TURNS = dict(pivot_exit_deg=20.0, blocked_switch_m=0.5, k_w_moving=0.45)


class ReactiveOverride:
    """controller_sim's override hook -> ReactiveDrive, as carrot_controller_node feeds it."""
    drives = True

    def __init__(self, **kw):
        self.kw = kw
        self.d = ReactiveDrive(**kw)
        # 'follow': never mid-manoeuvre, as carrot_controller_node reports it in reactive mode (no side-step):
        # the blocked-route recovery may take the rover
        self.state = 'follow'
        self.modes = []                 # (t, mode) on every change, across resets

    def reset(self):
        self.d = ReactiveDrive(**self.kw)

    def step(self, t, yaw, cur, bearings, free, v, w, bearing):
        caps = obs._range_cap(np.asarray(bearings, float))
        hit = np.asarray(free, float) < caps - 1e-3
        v, w = self.d.step(t, yaw, (bearings, free, hit), yaw, np.degrees(bearing))
        mode = self.d.info.get('mode', '')
        if not self.modes or self.modes[-1][1] != mode:
            self.modes.append((t, mode))
        return v, w, '', False


def turning(res, modes):
    """(pivots a minute, pivot -> drive (<3 s) -> pivot a minute, sign changes of the commanded turn a minute)."""
    minutes = max(res.time_s, 1.0) / 60.0
    pivots = sum(m == 'pivot' for _t, m in modes)
    pdp = sum(1 for a, b, c in zip(modes, modes[1:], modes[2:])
              if a[1] == 'pivot' and b[1] == 'drive' and c[1] == 'pivot' and c[0] - b[0] < 3.0)
    w = res.trace['out'][:, 1]
    s = np.sign(w[np.abs(w) > 0.05])
    return pivots / minutes, pdp / minutes, int(np.sum(s[1:] != s[:-1])) / minutes


def smoothness(res):
    """(share of the mission time the rover really moves, stops per minute) from the recorded truth."""
    v = np.abs(res.trace['true'][:, 0])
    moving = v > 0.05
    stops = int(np.sum(moving[:-1] & ~moving[1:]))
    minutes = max(res.time_s, 1.0) / 60.0
    return float(moving.mean()), stops / minutes


def run(job):
    config, plant, scenario, seed, gps = job
    drift = dict(turn_scale_err=0.09, turn_sigma_deg=0.5) if '+drift' in config else {}
    if '+jump' in config:
        drift = dict(turn_scale_err=0.15, turn_sigma_deg=1.5)
    if '+slew' in config:
        drift['reanchor_slew_dps'] = 5.0
    model = cs.RoverModel(**PLANTS[plant], **gps, **drift)
    # longest first: '+turn' is a prefix of '+turns'
    flags = set()
    for f in ('+turns', '+fix', '+look', '+back', '+wide', '+turn', '+trail', '+i30', '+cells', '+drift', '+keep',
              '+forget', '+hyst', '+jump', '+slew', '+piv', '+bsw', '+kw'):
        if f in config:
            flags.add(f)
            config = config.replace(f, '')
    drive = {}
    for f, k in (('+piv', 'pivot_exit_deg'), ('+bsw', 'blocked_switch_m'), ('+kw', 'k_w_moving')):
        if f in flags or '+turns' in flags:
            drive[k] = TURNS[k]
    look = bool(flags & {'+fix', '+look'})
    back = bool(flags & {'+fix', '+back'})
    wide = '+wide' in flags
    map_pose = 'odom' if config.endswith('+odom') else 'gps'
    config = config[:-len('+odom')] if config.endswith('+odom') else config
    rec = dict(REC, detour_look=look, turnback_look='+turn' in flags)
    backoff = {} if back else None
    if config == 'polar':
        res, _ = common.run(scenario, seed, 'lp+ss', 1.5, lp=LP, model=model, recovery=REC, record=True,
                            proximity_m=PROXIMITY, map_pose=map_pose)
    else:
        override = ReactiveOverride(**drive)
        lp = LP_GOAL_U5 if config.endswith('+goal-u5') else LP_GOAL if config.endswith('+goal') else LP_CORRIDOR if config.endswith('-corr') else LP
        if wide:
            lp = dict(lp, **LP_WIDE)
        if '+i30' in flags:
            lp = dict(lp, inflate_m=0.30)
        if '+trail' in flags:
            lp = dict(lp, trail_m=0.15)
        if '+keep' in flags:
            lp = dict(lp, **LP_KEEP)
        if '+forget' in flags:
            lp = dict(lp, forget_turn_deg=LP_KEEP['forget_turn_deg'])
        if '+hyst' in flags:
            lp = dict(lp, switch_turn_deg=LP_KEEP['switch_turn_deg'], keep_route_m=LP_KEEP['keep_route_m'])
        uses_lp = 'lp' in config or '+goal' in config
        res, _ = common.run(scenario, seed, 'lp' if uses_lp else 'carrot',
                            4.0 if config.endswith('c4') else 1.5,
                            lp=lp, model=model, override=override,
                            recovery=rec if uses_lp else None, record=True,
                            proximity_m=PROXIMITY, map_pose=map_pose, backoff=backoff,
                            map_source='cells' if '+cells' in flags else 'profile')
    res.moving, res.stops_min = smoothness(res)
    res.pivots_min, res.pdp_min, res.wflips_min = (turning(res, override.modes) if config != 'polar'
                                                   else (np.nan, np.nan, np.nan))
    res.trace = None                                  # not picklable back through the pool, not needed
    return job[0], plant, scenario, seed, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--scenarios', default=SCENARIOS)
    ap.add_argument('--configs', default='polar,reactive,reactive-c4,reactive+lp')
    ap.add_argument('--plants', default='mini,competition')
    ap.add_argument('--processes', type=int, default=16)
    ap.add_argument('--fails', action='store_true')
    ap.add_argument('--json', default='')
    ap.add_argument('--gps-sigma', type=float, default=None)
    ap.add_argument('--gps-tau', type=float, default=None)
    a = ap.parse_args()
    gps = {k: v for k, v in (('position_sigma_m', a.gps_sigma), ('position_tau_s', a.gps_tau)) if v is not None}
    jobs = [(c, p, s, i, gps) for c in a.configs.split(',') for p in a.plants.split(',')
            for s in a.scenarios.split(',') for i in range(a.seeds)]
    with mp.Pool(a.processes) as pool:
        out = pool.map(run, jobs)
    rows = []
    print(f"{'config':12s} {'plant':12s} {'done':>7s} {'hits':>5s} {'t_p50':>6s} {'xtrack_p95':>10s} "
          f"{'clear_min':>9s} {'stalled':>7s} {'replans':>7s} {'moving':>6s} {'stops/min':>9s} "
          f"{'pivots/min':>10s} {'pdp/min':>7s} {'wflips/min':>10s}")
    for c in a.configs.split(','):
        for p in a.plants.split(','):
            rs = [r for (cc, pp, _s, _i, r) in out if cc == c and pp == p]
            done = sum(r.completed for r in rs)
            hits = sum(r.hit for r in rs)
            t50 = np.median([r.time_s for r in rs if r.completed]) if done else float('nan')
            x95 = np.nanmedian([r.cross_track_p95 for r in rs])
            cmin = np.min([r.min_clearance_m for r in rs])
            st = np.median([r.stalled_s for r in rs])
            rp = sum(r.replans for r in rs)
            mv = np.median([r.moving for r in rs])
            sm = np.median([r.stops_min for r in rs])
            # means: only the scenarios that turn back pivot at all, the median is 0
            pv, pdp, wf = (np.mean([getattr(r, k) for r in rs]) for k in ('pivots_min', 'pdp_min', 'wflips_min'))
            print(f'{c:12s} {p:12s} {done:3d}/{len(rs):<3d} {hits:5d} {t50:6.0f} {x95:10.2f} {cmin:9.2f} '
                  f'{st:7.1f} {rp:7d} {100 * mv:5.0f}% {sm:9.1f} {pv:10.1f} {pdp:7.1f} {wf:10.1f}')
            rows.append(dict(config=c, plant=p, done=done, n=len(rs), hits=hits, t_p50=t50, xtrack_p95=x95,
                             clearance_min=cmin, stalled_p50=st, replans=rp, moving=mv, stops_per_min=sm,
                             pivots_per_min=pv, pdp_per_min=pdp, wflips_per_min=wf))
    if a.fails:
        for c, p, s, i, r in out:
            if not r.completed or r.hit:
                print(f'  {c} {p} {s} seed {i}: completed={r.completed} hit={r.hit} '
                      f'clear={r.min_clearance_m:.2f} t={r.time_s:.0f}')
    if a.json:
        json.dump(dict(rows=rows, per_run=[dict(config=c, plant=p, scenario=s, seed=i, completed=r.completed,
                                                hit=r.hit, time_s=r.time_s, clearance=r.min_clearance_m)
                                           for c, p, s, i, r in out]),
                  open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
