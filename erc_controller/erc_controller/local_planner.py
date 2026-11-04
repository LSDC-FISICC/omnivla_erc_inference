"""Local obstacle map from /erc/free_space, and local replanning onto the global route.

Why. The first field runs of obstacle_sidestep (mission_carrot_sidestep*,
2026-09-22) braked 23 times, every one of the nine checked on camera a real
obstacle -- planter walls and stairs OSM does not have. But they came in runs:
five times against the same hedge, four against the same stairs, 2-2.5 m apart.
The profile has no memory and the carrot keeps pointing at the global route, so
after each side-step the rover was pulled straight back into the wall: 90 m
driven for 15 m of progress in 6 minutes. controller_sim's chicane shows the
same saw-tooth, and ends in a collision at the wall's end.

What this does:
  LocalCostmap   log-odds grid in the leg's own local frame (the east/north
                 metres checkpoint_controller_node already drives the carrot
                 in). Each profile adds hit evidence at the reported range and
                 free evidence along the ray before it. Bins that report
                 nothing (range at the sensor's cap) add free evidence only.
  LocalReplanner when the route ahead crosses an inflated obstacle, plans A*
                 from the rover to the first point of the GLOBAL route past
                 the blockage -- the waypoint it could not reach -- and splices
                 that path in front of the rest of the route. The carrot then
                 follows the spliced route exactly as it follows any route.

What it does not do: it never commands the rover. Side-step/stop in
carrot_controller_node stay as the reflex for what the map has not caught.

Known limits, open:
  * The map is only as good as position and heading. The compass lags ~0.7-1.2 s
    (Mission17sept 4, and the 2.7 s turn onset of 22-sept); during a turn a
    lagged heading smears every hit sideways, so scans are NOT integrated while
    the heading moves faster than max_turn_rate_dps. With the GPS as the position, a GPS
    jump moves the rover relative to everything already mapped; nothing here detects that --
    OdomPose (checkpoint_controller_node local_map_pose odom) keeps the GPS out of the map.
  * The profile's range comes from DA3 with a per-frame scale fit. Its
    distances have never been checked against a tape in the field.

No ROS, no torch: checkpoint_controller_node and controller_sim import it.
"""
import heapq
import math

import numpy as np
from scipy import ndimage

DEFAULTS = dict(
    resolution_m=0.2,
    margin_m=12.0,            # map extends this far around the route's bounding box
    hit_logodds=0.9,
    free_logodds=-0.4,
    min_logodds=-2.0,
    max_logodds=3.5,
    occupied_logodds=1.5,     # two consistent hits
    free_stop_before_hit_m=0.3,   # do not clear the cells right in front of a hit
    max_free_m=2.5,           # beyond this the profile is not trusted to call ground free
    max_turn_rate_dps=12.0,   # skip scans while the compass turns faster
    map_fov_deg=40.0,         # only bins within this bearing enter the map: the
                              # periphery reads ~1.7 m with nothing there (TAREA5 6c.4)
    inflate_m=0.45,           # lethal: robot half-length + margin (footprint 0.25 m wide).
    soft_m=1.2,               # extra cost fades out to this distance. 0.35/1.0 planned
                              # paths 0.5 m past wall ends -- inside the side-step's
                              # +-20 deg x 1.2 m brake sector, so the reflex fought the
                              # plan (controller_sim chicane: 5 side-steps, give-up)
    soft_weight=4.0,
    unseen_weight=2.0,        # extra cost of a cell the camera has never looked at:
                              # a path around a planter must not assume its unseen
                              # sides are open (controller_sim 'planter')
    unseen_extend_m=0.8,      # unseen cells this much beyond inflate_m of an obstacle
                              # are lethal: a wall seen in part probably continues
                              # where the camera has not looked (the +-40 deg map
                              # FOV misses a wall's end as the rover turns off it)
    check_ahead_m=5.0,        # route length ahead checked for obstacles
    check_period_s=0.5,
    min_replan_interval_s=1.0,
    search_beyond_m=30.0,     # how far along the route to look for a free rejoin point
    rejoin_beyond_m=3.0,      # target this far past the end of the blockage: 1.0
                              # put it inside a planter whose back was not yet seen
    window_margin_m=8.0,      # A* window around rover + target
    ignore_within_m=0.6,      # a block nearer than this is the reflex's business
    # Goal mode (unknown routes, 29-oct): instead of rejoining OSM's route past a blockage, plan from the rover
    # to the leg's END (the checkpoint) over the whole map every goal_replan_s, unseen ground passable at the
    # unseen_weight cost (the free-space assumption: the plan slides along the walls seen so far, and tries
    # the other side when one closes). The new path replaces the route when the route ahead is blocked or the
    # path is shorter than what is left of the route by more than goal_switch_m. With keep_map the next leg's
    # map takes this one's evidence along (LocalReplanner(previous=...)): walls seen stay known.
    goal_mode=False,
    goal_replan_s=1.0,
    goal_switch_m=1.5,
    keep_map=False,
    # no progress (goal mode): moved less than stuck_dist_m in stuck_window_s -> what is straight ahead is marked
    # blocked (stuck_mark_m deep, the rover's width) and the plan redone. Behind a wall the map can hold
    # free cells that are not (a ray past the wall's end, a heading error), and A* keeps aiming through them
    # while the rover, pushed against the wall, sees nothing new (controller_sim walkway / dead_end, 29-oct).
    stuck_window_s=12.0,
    stuck_dist_m=0.4,
    stuck_mark_m=0.8,
    # The rover's own trail (30-oct evening, mission_galileo_30oct_drop): cells within trail_m of where the map
    # put the rover, if not occupied then, stay free -- later hits there are ignored. Up on a raised area, the
    # way it came up read as a drop from above and the route back was closed. 0: off.
    trail_m=0.0,
    rejoin_respects_unseen=False,  # choose the rejoin point with A*'s own rule: unseen ground
                              # within inflate_m + unseen_extend_m of a seen wall is not a
                              # rejoin point either. Without it the target landed inside the
                              # unseen part of a flower bed and A* answered "no path" over and
                              # over (controller_sim gardens, 28-sept: np up to 42 per run)
    # The 2.5D grid (update_cells, erc_perception.height_grid): the floor just ahead, well inside the camera's
    # view, that the grid does not show is not there -- it dropped away (stairs down, a ledge) or crests. Each
    # grid that misses a cell of that wedge adds void_logodds to it; seen floor takes it back off.
    void_near_m=0.35,
    void_far_m=1.5,           # within this the floor always has pixels enough (3-nov frames: >= 24 per cell at 2 m)
    void_half_fov_deg=35.0,
    void_logodds=0.9,         # two grids in a row make it occupied (occupied_logodds 1.5), as two hits do
    # The heading drifts while the rover turns and nothing corrects it until it drives a GPS window
    # (mission_galileo_1103_1707: 32 deg over ~600 deg of turning in place). What was mapped that many
    # degrees of turning ago is drawn rotated against what is seen now: walls across the way. Cells last
    # seen more than forget_turn_deg of turning ago go back to unseen. 0: never.
    forget_turn_deg=0.0,
    # Route hysteresis (goal mode): a new route that leaves in a direction more than switch_turn_deg from the
    # current one's is only taken when the current is blocked within keep_route_m (or the rover is stuck);
    # further away a block may be a wall drawn with a stale heading, and the next look settles it. Each
    # switch of side was a sharp turn. 0: off.
    switch_turn_deg=0.0,
    keep_route_m=1.5,
)


class LocalCostmap:
    def __init__(self, xmin, ymin, xmax, ymax, **kw):
        self.p = dict(DEFAULTS)
        self.p.update(kw)
        r = self.p['resolution_m']
        m = self.p['margin_m']
        self.ox, self.oy = xmin - m, ymin - m
        self.w = int(math.ceil((xmax - xmin + 2 * m) / r))
        self.h = int(math.ceil((ymax - ymin + 2 * m) / r))
        self.L = np.zeros((self.h, self.w), np.float32)
        self.seen = np.zeros((self.h, self.w), bool)
        self._dist = None      # distance to the nearest occupied cell, m (cached)
        # For a map kept while the rover travels far (explore_search, local_map_node): how far the
        # rover had travelled when each cell was last looked at. The owner keeps `odometer` (m) up
        # to date; forget() then drops what was seen too long ago, and recenter() moves the grid
        # along with the rover. Nothing else here reads them.
        self.travel = np.full((self.h, self.w), -np.inf, np.float32)
        self.odometer = 0.0
        self.trail = np.zeros((self.h, self.w), bool)   # driven over (LocalReplanner trail_m)
        # the same for turning: degrees the rover had turned (|d yaw| summed) when each cell was last looked
        # at, the owner keeping `rotation` up to date (LocalReplanner, forget_turn_deg)
        self.turned = np.full((self.h, self.w), -np.inf, np.float32)
        self.rotation = 0.0

    # -- geometry ----------------------------------------------------------
    def cell(self, x, y):
        r = self.p['resolution_m']
        return (np.floor((np.asarray(y) - self.oy) / r).astype(int),
                np.floor((np.asarray(x) - self.ox) / r).astype(int))

    def centre(self, row, col):
        r = self.p['resolution_m']
        return self.ox + (col + 0.5) * r, self.oy + (row + 0.5) * r

    def _inside(self, rows, cols):
        return (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)

    # -- evidence ----------------------------------------------------------
    def update(self, x, y, yaw, bearings_deg, ranges, hit):
        """One profile seen from (x, y) with ENU yaw (rad, CCW from east).

        bearings_deg left-positive, ranges in m, hit[i] True where the bin
        reports an obstacle (False: nothing within the sensor's reach).
        """
        p = self.p
        res = p['resolution_m']
        b = np.asarray(bearings_deg, float)
        k = np.abs(b) <= p['map_fov_deg']
        ang = yaw + np.radians(b[k])
        rng = np.asarray(ranges, float)[k]
        hit = np.asarray(hit, bool)[k] & np.isfinite(rng)
        free_to = np.where(hit, rng - p['free_stop_before_hit_m'], rng)
        free_to = np.clip(free_to, 0.0, p['max_free_m'])
        # free evidence: every cell a ray crosses, once per scan
        steps = np.arange(0.0, p['max_free_m'] + 1e-9, res * 0.5)
        fx = x + np.cos(ang)[:, None] * steps[None, :]
        fy = y + np.sin(ang)[:, None] * steps[None, :]
        keep = steps[None, :] <= free_to[:, None]
        rows, cols = self.cell(fx[keep], fy[keep])
        ok = self._inside(rows, cols)
        idx = np.unique(rows[ok] * self.w + cols[ok])
        self.L.flat[idx] += p['free_logodds']
        self.seen.flat[idx] = True
        self.travel.flat[idx] = self.odometer
        self.turned.flat[idx] = self.rotation
        # hit evidence (never on the rover's own trail: it has been there)
        hx = x + np.cos(ang[hit]) * rng[hit]
        hy = y + np.sin(ang[hit]) * rng[hit]
        rows, cols = self.cell(hx, hy)
        ok = self._inside(rows, cols)
        idx = np.unique(rows[ok] * self.w + cols[ok])
        idx = idx[~self.trail.flat[idx]]
        self.L.flat[idx] += p['hit_logodds']
        self.seen.flat[idx] = True
        self.travel.flat[idx] = self.odometer
        self.turned.flat[idx] = self.rotation
        np.clip(self.L, p['min_logodds'], p['max_logodds'], out=self.L)
        self._dist = None

    def update_cells(self, x, y, yaw, cx, cy, obstacle):
        """One 2.5D grid (erc_perception.height_grid) seen from (x, y) with ENU yaw (rad): cell centres cx
        forward, cy left of the rover (m), obstacle[i] True for a step or a raised cell.

        Obstacle cells add hit evidence, ground cells free evidence (a map cell with both in the same grid
        counts the hit only), and the floor just ahead that the grid left out adds void evidence (DEFAULTS
        void_*). Nothing else changes: what the camera did not look at stays as it was."""
        p = self.p
        res = p['resolution_m']
        cx, cy = np.asarray(cx, float), np.asarray(cy, float)
        obstacle = np.asarray(obstacle, bool)
        c, s = math.cos(yaw), math.sin(yaw)

        def flat(fx, fy):
            """Rover-frame points -> flat map indices (those inside the map)."""
            rows, cols = self.cell(x + c * fx - s * fy, y + s * fx + c * fy)
            ok = self._inside(rows, cols)
            return rows[ok] * self.w + cols[ok], ok

        idx, ok = flat(cx, cy)
        hit = np.unique(idx[obstacle[ok]])
        free = np.setdiff1d(np.unique(idx[~obstacle[ok]]), hit, assume_unique=True)
        # the wedge just ahead that the camera always shows, sampled finer than the map -- along each bearing
        # only up to the first obstacle: what a wall hides is not a drop
        step = 2.0
        r = np.arange(p['void_near_m'], p['void_far_m'] + 1e-9, 0.25 * res)
        deg = np.arange(-p['void_half_fov_deg'], p['void_half_fov_deg'] + 1e-9, step)
        first = np.full(len(deg), np.inf)
        if obstacle.any():
            k = np.round((np.degrees(np.arctan2(cy[obstacle], cx[obstacle])) + p['void_half_fov_deg']) / step)
            k = k.astype(int)
            ok_k = (k >= 0) & (k < len(deg))
            np.minimum.at(first, k[ok_k], np.hypot(cx[obstacle], cy[obstacle])[ok_k] - 0.5 * res)
        a = np.radians(deg)
        R, A = np.meshgrid(r, a, indexing='ij')
        open_ = R < first[None, :]
        wedge, _ = flat((R * np.cos(A))[open_], (R * np.sin(A))[open_])
        void = np.setdiff1d(np.unique(wedge), idx)
        self.L.flat[free] += p['free_logodds']
        self.L.flat[hit] += p['hit_logodds']
        self.L.flat[void] += p['void_logodds']
        both = np.concatenate([free, hit, void])
        self.seen.flat[both] = True
        self.travel.flat[both] = self.odometer
        self.turned.flat[both] = self.rotation
        np.clip(self.L, p['min_logodds'], p['max_logodds'], out=self.L)
        self._dist = None
        return len(void)

    def drive(self, x, y, radius):
        """The rover is at (x, y): the cells within radius that are not occupied become its trail (free,
        and kept free)."""
        r = self.p['resolution_m']
        k = int(math.ceil(radius / r))
        (rc, cc) = (int(v) for v in self.cell(x, y))
        r0, r1, c0, c1 = max(rc - k, 0), min(rc + k + 1, self.h), max(cc - k, 0), min(cc + k + 1, self.w)
        if r1 <= r0 or c1 <= c0:
            return
        rows, cols = np.ogrid[r0:r1, c0:c1]
        near = ((self.ox + (cols + 0.5) * r - x) ** 2 + (self.oy + (rows + 0.5) * r - y) ** 2) <= radius * radius
        free = near & (self.L[r0:r1, c0:c1] < self.p['occupied_logodds'])
        if not free.any():
            return
        self.trail[r0:r1, c0:c1] |= free
        self.L[r0:r1, c0:c1][free] = self.p['min_logodds']
        self.seen[r0:r1, c0:c1][free] = True
        self._dist = None

    def forget(self, before):
        """Cells last looked at before the rover had travelled `before` metres go back to unseen.
        -> how many. The pose the map is drawn with drifts (wheels + gyro, nothing absolute), so
        what was mapped 30 m of driving ago is no longer where the map says; kept, it is drawn a
        second time, displaced, when the rover comes back."""
        old = self.seen & (self.travel < before)
        n = int(old.sum())
        if n:
            self.L[old] = 0.0
            self.seen[old] = False
            self.trail[old] = False
            self._dist = None
        return n

    def forget_turned(self, limit_deg):
        """Cells last looked at more than limit_deg of turning ago go back to unseen -> how many."""
        old = self.seen & (self.turned < self.rotation - limit_deg)
        n = int(old.sum())
        if n:
            self.L[old] = 0.0
            self.seen[old] = False
            self.trail[old] = False
            self._dist = None
        return n

    def forget_beyond(self, x, y, radius):
        """Cells further than radius from (x, y) go back to unseen -> how many. A local map: what is
        far was drawn from a pose that has drifted since, and its leftovers -- a wall a metre off,
        a free strip through it -- drew routes to places that are not there (14-oct)."""
        r = self.p['resolution_m']
        rows, cols = np.ogrid[0:self.h, 0:self.w]
        far = ((self.ox + (cols + 0.5) * r - x) ** 2 + (self.oy + (rows + 0.5) * r - y) ** 2) > radius * radius
        old = self.seen & far
        n = int(old.sum())
        if n:
            self.L[old] = 0.0
            self.seen[old] = False
            self.trail[old] = False
            self._dist = None
        return n

    def recenter(self, x, y):
        """Shift the grid by whole cells so that (x, y) is at its centre; what falls off is lost."""
        res = self.p['resolution_m']
        dc = int(round((x - (self.ox + 0.5 * self.w * res)) / res))
        dr = int(round((y - (self.oy + 0.5 * self.h * res)) / res))
        if dc == 0 and dr == 0:
            return
        r0, r1 = max(0, -dr), min(self.h, self.h - dr)          # rows of the new grid that keep data
        c0, c1 = max(0, -dc), min(self.w, self.w - dc)
        for name, fill in (('L', 0.0), ('seen', False), ('travel', -np.inf), ('trail', False),
                           ('turned', -np.inf)):
            old = getattr(self, name)
            new = np.full_like(old, fill)
            if r1 > r0 and c1 > c0:
                new[r0:r1, c0:c1] = old[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            setattr(self, name, new)
        self.ox += dc * res
        self.oy += dr * res
        self._dist = None

    def occupied(self):
        return self.L >= self.p['occupied_logodds']

    def distance(self):
        """Metres from every cell to the nearest occupied one (inf if none)."""
        if self._dist is None:
            occ = self.occupied()
            if not occ.any():
                self._dist = np.full(occ.shape, np.inf, np.float32)
            else:
                self._dist = (ndimage.distance_transform_edt(~occ)
                              * self.p['resolution_m']).astype(np.float32)
        return self._dist

    def clearance_at(self, x, y):
        rows, cols = self.cell(x, y)
        rows, cols = np.atleast_1d(rows), np.atleast_1d(cols)
        out = np.full(rows.shape, np.inf, np.float32)
        ok = self._inside(rows, cols)
        out[ok] = self.distance()[rows[ok], cols[ok]]
        return out

    def unseen_near_wall(self, x, y):
        """True where A* treats the cell as lethal for being unseen next to a seen wall."""
        rows, cols = self.cell(x, y)
        rows, cols = np.atleast_1d(rows), np.atleast_1d(cols)
        ok = self._inside(rows, cols)
        seen = np.ones(rows.shape, bool)
        seen[ok] = self.seen[rows[ok], cols[ok]]
        return ~seen & (self.clearance_at(x, y) <= self.p['inflate_m'] + self.p['unseen_extend_m'])

    # -- planning ----------------------------------------------------------
    def plan(self, start, goal, extra_lethal=None):
        """A* from start to goal (x, y). -> list of (x, y) or None.

        8-connected, lethal within inflate_m, cost rising towards obstacles out
        to soft_m. Unknown cells cost as free. The start is cleared of
        inflation (the rover may already stand inside it; it has to get out).
        extra_lethal(xs, ys) -> bool array marks cells lethal for other
        reasons (the static OSM costmap).
        """
        p = self.p
        res = p['resolution_m']
        wm = 1e6 if p.get('goal_mode') else p['window_margin_m']      # goal mode: the whole map
        x0, x1 = min(start[0], goal[0]) - wm, max(start[0], goal[0]) + wm
        y0, y1 = min(start[1], goal[1]) - wm, max(start[1], goal[1]) + wm
        (r0, r1), (c0, c1) = self.cell([x0, x1], [y0, y1])
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, self.h - 1), min(c1, self.w - 1)
        if r1 <= r0 or c1 <= c0:
            return None
        dist = self.distance()[r0:r1 + 1, c0:c1 + 1]
        unseen = ~self.seen[r0:r1 + 1, c0:c1 + 1]
        lethal = (dist <= p['inflate_m']) | (unseen & (dist <= p['inflate_m'] + p['unseen_extend_m']))
        cost = 1.0 + p['soft_weight'] * np.clip(
            (p['soft_m'] - dist) / max(p['soft_m'] - p['inflate_m'], 1e-6), 0.0, 1.0)
        cost = cost + p['unseen_weight'] * unseen
        if extra_lethal is not None:
            rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            xs, ys = self.centre(rr, cc)
            lethal |= np.asarray(extra_lethal(xs, ys), bool)
        H, W = lethal.shape
        (sr, sc), (gr, gc) = self.cell(*start), self.cell(*goal)
        sr, sc, gr, gc = int(sr) - r0, int(sc) - c0, int(gr) - r0, int(gc) - c0
        if not (0 <= sr < H and 0 <= sc < W and 0 <= gr < H and 0 <= gc < W):
            return None
        # let the rover out of the inflation it stands in, never through a hit
        k = int(math.ceil(p['inflate_m'] / res)) + 1
        rr, cc = np.ogrid[-sr:H - sr, -sc:W - sc]
        near_start = rr * rr + cc * cc <= k * k
        lethal = lethal & ~(near_start & (dist > res))
        if lethal[gr, gc]:
            return None

        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                 (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
        g = np.full((H, W), np.inf)
        parent = np.full((H, W), -1, np.int64)
        g[sr, sc] = 0.0
        heap = [(math.hypot(gr - sr, gc - sc), sr, sc)]
        closed = np.zeros((H, W), bool)
        while heap:
            _f, r, c = heapq.heappop(heap)
            if closed[r, c]:
                continue
            if (r, c) == (gr, gc):
                break
            closed[r, c] = True
            for dr, dc, step in moves:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W) or lethal[nr, nc] or closed[nr, nc]:
                    continue
                ng = g[r, c] + step * 0.5 * (cost[r, c] + cost[nr, nc])
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    parent[nr, nc] = r * W + c
                    heapq.heappush(heap, (ng + math.hypot(gr - nr, gc - nc), nr, nc))
        if not np.isfinite(g[gr, gc]):
            return None
        cells = [(gr, gc)]
        while cells[-1] != (sr, sc):
            i = parent[cells[-1]]
            cells.append((int(i // W), int(i % W)))
        cells.reverse()
        path = [self.centre(r + r0, c + c0) for r, c in cells]
        path[0], path[-1] = tuple(start), tuple(goal)
        return self._shortcut(path)

    def absorb(self, old, dx, dy):
        """Copy the evidence of `old` (another map; a point (x, y) here is (x + dx, y + dy) there) into the
        cells both cover: the next leg keeps what this one saw."""
        rr, cc = np.mgrid[0:self.h, 0:self.w]
        xs, ys = self.centre(rr, cc)
        orow, ocol = old.cell(xs + dx, ys + dy)
        ok = old._inside(orow, ocol)
        self.L[ok] = old.L[orow[ok], ocol[ok]]
        self.seen[ok] = old.seen[orow[ok], ocol[ok]]
        self.travel[ok] = old.travel[orow[ok], ocol[ok]]
        self.trail[ok] = old.trail[orow[ok], ocol[ok]]
        self.turned[ok] = old.turned[orow[ok], ocol[ok]]
        self.odometer = old.odometer
        self.rotation = old.rotation
        self._dist = None

    def _clear_segment(self, a, b, need):
        n = max(2, int(math.ceil(math.dist(a, b) / (0.4 * self.p['resolution_m']))))
        t = np.linspace(0.0, 1.0, n)
        xs, ys = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        clear = self.clearance_at(xs, ys)
        rows, cols = self.cell(xs, ys)
        ok = self._inside(rows, cols)
        seen = np.zeros(len(xs), bool)
        seen[ok] = self.seen[rows[ok], cols[ok]]
        # the same rule A* followed: unseen ground next to a wall is not free
        far = clear > self.p['inflate_m'] + self.p['unseen_extend_m']
        return bool(np.all((clear > need) & (seen | far)))

    def _shortcut(self, path):
        """Fewest points such that each straight segment keeps soft_m clearance
        where the A* path itself did, and at least inflate_m everywhere."""
        if len(path) <= 2:
            return path
        clear = self.clearance_at(np.array([q[0] for q in path]), np.array([q[1] for q in path]))
        out, i = [path[0]], 0
        while i < len(path) - 1:
            j_best = i + 1
            for j in range(i + 2, len(path)):
                need = min(self.p['soft_m'], float(clear[i:j + 1].min())) - 1e-3
                need = max(need, self.p['inflate_m'])
                if i == 0 and float(clear[0]) <= need:
                    need = self.p['inflate_m'] * 0.5   # leaving the start's inflation
                if not self._clear_segment(path[i], path[j], need):
                    break
                j_best = j
            out.append(path[j_best])
            i = j_best
        return out


class OdomPose:
    """The rover's position for the local map by dead reckoning; the GPS only says where the goal is.

    Why. Outdoors the map was pinned to /erc/gps/filtered, which wanders while the rover stands still
    (mission_galileo_30oct_b, 30-oct: 8.6 m of pose motion with the wheels stopped, 31 m of pose path for 16 m
    of wheel travel). Every profile was pasted where the GPS said, so a 2 m walkway's walls were painted
    several times 0.3-1 m apart and closed it: "route blocked" for minutes on a ramp the rover had climbed the
    day before. Indoors the map was built on odometry and held.

    How. Each odometry message moves the position by its signed forward step (the odometry pose's own
    displacement along its own yaw) along the ENU heading the map uses -- so the map, the position and the
    heading agree, whatever the odometry's yaw drifted to. `corr` is a slow estimate of GPS - position (the
    odometry's drift plus the GPS's slowly moving bias): goal positions are moved by -corr, and nothing
    already in the map ever moves.
    """

    def __init__(self, gps_tau_s=20.0):
        self.tau = float(gps_tau_s)
        self.x = self.y = None           # ENU m, in the frame the caller works in
        self.corr = np.zeros(2)          # GPS minus position, low-passed
        self._odom = None                # last (x, y, yaw) of the odometry
        self._t_gps = None

    @property
    def ready(self):
        return self.x is not None

    def reset(self, x, y):
        """Start here (the GPS position at the start of a mission): position = GPS, no correction."""
        self.x, self.y = float(x), float(y)
        self.corr[:] = 0.0
        self._t_gps = None

    def odom(self, ox, oy, oyaw, yaw_enu):
        """One odometry pose (its own frame) and the map's ENU yaw now (rad)."""
        if self._odom is not None and self.x is not None:
            px, py, pyaw = self._odom
            mid = pyaw + 0.5 * ((oyaw - pyaw + math.pi) % (2 * math.pi) - math.pi)
            ds = (ox - px) * math.cos(mid) + (oy - py) * math.sin(mid)
            if abs(ds) < 1.0:            # an odometry reset is not a 1 m step at 30 Hz
                self.x += ds * math.cos(yaw_enu)
                self.y += ds * math.sin(yaw_enu)
        self._odom = (ox, oy, oyaw)

    def gps(self, t, gx, gy):
        """One GPS position (same frame as reset's)."""
        if self.x is None:
            return
        r = np.array([gx - self.x, gy - self.y])
        if self._t_gps is not None and t > self._t_gps:
            a = 1.0 - math.exp(-(t - self._t_gps) / self.tau) if self.tau > 0 else 1.0
            self.corr += a * (r - self.corr)
        self._t_gps = t

    def to_map(self, x, y):
        """A GPS-frame position (a checkpoint) -> where it is in the map."""
        return x - float(self.corr[0]), y - float(self.corr[1])


def _leaving_angle(new, pts, cum, s_proj, look_m=1.0):
    """Degrees between where a new route heads over its first look_m and where the current one does from
    s_proj (None if either is too short to tell)."""
    a, _ = route_points(np.asarray(new, float), np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(new, axis=0).T))]),
                        0.0, look_m, look_m)
    b, _ = route_points(np.asarray(pts, float), cum, s_proj, s_proj + look_m, look_m)
    if len(a) < 2 or len(b) < 2:
        return None
    da, db = a[-1] - a[0], b[-1] - b[0]
    if np.hypot(*da) < 0.3 or np.hypot(*db) < 0.3:
        return None
    d = math.atan2(da[1], da[0]) - math.atan2(db[1], db[0])
    return abs(math.degrees((d + math.pi) % (2 * math.pi) - math.pi))


def route_points(pts, cum, s0, s1, step):
    """Route positions (N, 2) and their arc lengths from s0 to s1."""
    s = np.arange(s0, min(s1, float(cum[-1])) + 1e-9, step)
    if len(s) == 0:
        s = np.array([min(s0, float(cum[-1]))])
    x = np.interp(s, cum, pts[:, 0])
    y = np.interp(s, cum, pts[:, 1])
    return np.stack([x, y], axis=1), s


class LocalReplanner:
    """The policy around LocalCostmap: when to integrate, when and where to replan."""

    def __init__(self, pts, previous=None, offset=(0.0, 0.0), **kw):
        """previous: the last leg's LocalReplanner, whose map is carried over (keep_map); offset: where this
        leg's origin is in previous's frame (east, north m)."""
        self.p = dict(DEFAULTS)
        self.p.update(kw)
        pts = np.asarray(pts, float)
        x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
        if previous is not None:
            # cover what the last map covered too, so nothing seen is cut off
            om = previous.map
            dx, dy = offset
            x0, y0 = min(x0, om.ox - dx + om.p['margin_m']), min(y0, om.oy - dy + om.p['margin_m'])
            x1 = max(x1, om.ox - dx + om.w * om.p['resolution_m'] - om.p['margin_m'])
            y1 = max(y1, om.oy - dy + om.h * om.p['resolution_m'] - om.p['margin_m'])
        self.map = LocalCostmap(x0, y0, x1, y1, **self.p)
        if previous is not None:
            self.map.absorb(previous.map, *offset)
        self._yaws = []            # (t, yaw) for the turn-rate gate
        self._progress = []        # (t, x, y) for the no-progress check (goal mode)
        self.stuck_marks = 0
        self._keeping = False      # a turning route was refused (switch_turn_deg) since the last switch
        self._last_check = -math.inf
        self._last_plan = -math.inf
        self.replans = 0
        self.skipped_scans = 0
        self.scans = 0

    def observe(self, t, x, y, yaw, bearings_deg, ranges, hit):
        """Integrate one profile unless the heading is moving too fast to trust."""
        if not self._turn_ok(t, yaw):
            self.skipped_scans += 1
            return False
        if self.p['trail_m'] > 0.0:
            self.map.drive(x, y, self.p['trail_m'])
        self.map.update(x, y, yaw, bearings_deg, ranges, hit)
        self.scans += 1
        return True

    def observe_cells(self, t, x, y, yaw, cx, cy, obstacle):
        """Integrate one 2.5D grid (LocalCostmap.update_cells) unless the heading moves too fast to trust.

        No trail here (trail_m is the profile's): it kept the way back down from a raised area open when the
        profile read it as a drop from above. The grid never reports a drop as a hit, and a trail drawn on a
        drifting dead-reckoned pose cut a permanent hole in a wall the rover had brushed (controller_sim
        walkway, 3-nov)."""
        if not self._turn_ok(t, yaw):
            self.skipped_scans += 1
            return False
        self.map.update_cells(x, y, yaw, cx, cy, obstacle)
        self.scans += 1
        return True

    def _turn_ok(self, t, yaw):
        """False while the heading turns faster than max_turn_rate_dps (a lagged heading smears the scan).
        Also keeps the map's `rotation` (degrees turned) and forgets by it (forget_turn_deg)."""
        if self._yaws:
            self.map.rotation += abs(math.degrees((yaw - self._yaws[-1][1] + math.pi) % (2 * math.pi) - math.pi))
            if self.p['forget_turn_deg'] > 0.0:
                self.map.forget_turned(self.p['forget_turn_deg'])
        self._yaws = [(tt, a) for tt, a in self._yaws if t - tt <= 1.0] + [(t, yaw)]
        if len(self._yaws) >= 2 and self._yaws[-1][0] - self._yaws[0][0] > 0.3:
            (ta, a), (tb, b) = self._yaws[0], self._yaws[-1]
            d = (b - a + math.pi) % (2 * math.pi) - math.pi
            if abs(math.degrees(d)) / (tb - ta) > self.p['max_turn_rate_dps']:
                return False
        return True

    def check(self, t, x, y, pts, cum, s_proj, extra_lethal=None):
        """-> (new_pts or None, note). new_pts starts at (x, y); arc length restarts at 0."""
        p = self.p
        if p['goal_mode']:
            return self._check_goal(t, x, y, pts, cum, s_proj, extra_lethal)
        if t - self._last_check < p['check_period_s']:
            return None, ''
        self._last_check = t
        pts = np.asarray(pts, float)
        ahead, s = route_points(pts, cum, s_proj, s_proj + p['check_ahead_m'], 0.1)
        blocked = self.map.clearance_at(ahead[:, 0], ahead[:, 1]) <= p['inflate_m']
        if not blocked.any():
            return None, ''
        first = int(np.argmax(blocked))
        if math.hypot(ahead[first, 0] - x, ahead[first, 1] - y) < p['ignore_within_m']:
            return None, ''
        if t - self._last_plan < p['min_replan_interval_s']:
            return None, ''
        self._last_plan = t
        # the first route point past the blockage that is itself clear
        far, s_far = route_points(pts, cum, s[first], s_proj + p['search_beyond_m'], 0.1)
        clear = self.map.clearance_at(far[:, 0], far[:, 1]) > p['soft_m']
        if p['rejoin_respects_unseen']:
            clear &= ~self.map.unseen_near_wall(far[:, 0], far[:, 1])
        k = None
        for i in range(len(clear)):
            if not clear[i]:
                continue
            j = int(np.searchsorted(s_far, s_far[i] + p['rejoin_beyond_m']))
            if j < len(clear) and clear[i:j + 1].all():
                k = j
                break
        if k is None:
            k = len(s_far) - 1          # route end within the search: aim there
        target, s_t = far[k], float(s_far[k])
        path = self.map.plan((x, y), tuple(target), extra_lethal)
        if path is None:
            return None, (f'[local-plan] blocked {s[first] - s_proj:.1f} m ahead; '
                          f'no path to route s={s_t:.1f} m')
        rest = pts[cum > s_t + 1e-6]
        new = np.vstack([np.asarray(path, float), rest]) if len(rest) else np.asarray(path, float)
        # drop zero-length steps (path ends exactly on a route vertex)
        keep = np.concatenate([[True], np.hypot(*np.diff(new, axis=0).T) > 1e-3])
        new = new[keep]
        self.replans += 1
        return new, (f'[local-plan] blocked {s[first] - s_proj:.1f} m ahead; rejoin route '
                     f'{s_t - s_proj:.1f} m ahead via {len(path)} points '
                     f'({sum(math.dist(a, b) for a, b in zip(path, path[1:])):.1f} m)')

    def mark_ahead(self, x, y, yaw, depth):
        """Mark the ground straight ahead of the rover as an obstacle (it cannot go there)."""
        m = self.map
        for along in np.arange(0.3, depth + 1e-6, m.p['resolution_m']):
            for side in (-0.3, -0.15, 0.0, 0.15, 0.3):
                row, col = (int(v) for v in m.cell(x + along * math.cos(yaw) - side * math.sin(yaw),
                                                   y + along * math.sin(yaw) + side * math.cos(yaw)))
                if 0 <= row < m.h and 0 <= col < m.w:
                    m.L[row, col] = m.p['max_logodds']
                    m.seen[row, col] = True
        m._dist = None

    def _check_goal(self, t, x, y, pts, cum, s_proj, extra_lethal=None):
        """Goal mode: A* to the leg's end over the whole map. -> (new_pts or None, note)."""
        p = self.p
        self._progress = [q for q in self._progress if t - q[0] <= p['stuck_window_s']] + [(t, x, y)]
        stuck = ''
        if self._progress[-1][0] - self._progress[0][0] >= 0.9 * p['stuck_window_s'] and self._yaws and \
                max(math.hypot(qx - x, qy - y) for _t, qx, qy in self._progress) < p['stuck_dist_m']:
            self.mark_ahead(x, y, self._yaws[-1][1], p['stuck_mark_m'])
            self.stuck_marks += 1
            self._progress = [(t, x, y)]
            self._last_plan = -math.inf
            stuck = f'no progress for {p["stuck_window_s"]:.0f} s, ahead marked blocked; '
        if t - self._last_plan < p['goal_replan_s']:
            return None, ''
        self._last_plan = t
        pts = np.asarray(pts, float)
        goal = tuple(pts[-1])
        ahead, s = route_points(pts, cum, s_proj, s_proj + p['check_ahead_m'], 0.1)
        blocked = self.map.clearance_at(ahead[:, 0], ahead[:, 1]) <= p['inflate_m']
        if blocked.any() and math.hypot(ahead[int(np.argmax(blocked)), 0] - x,
                                        ahead[int(np.argmax(blocked)), 1] - y) < p['ignore_within_m']:
            blocked[:] = False                    # the reflex's business
        path = self.map.plan((x, y), goal, extra_lethal)
        if path is None:
            if blocked.any() or stuck:
                return None, f'[local-plan] blocked; {stuck}no path to the checkpoint over the map'
            return None, ''
        new = np.asarray(path, float)
        length = float(np.hypot(*np.diff(new, axis=0).T).sum()) if len(new) > 1 else 0.0
        left = float(cum[-1]) - s_proj
        if not blocked.any() and not stuck and length > left - p['goal_switch_m']:
            return None, ''
        if p['switch_turn_deg'] > 0.0 and not stuck:
            near_block = blocked.any() and float(s[int(np.argmax(blocked))] - s_proj) <= p['keep_route_m']
            turn = _leaving_angle(new, pts, cum, s_proj)
            if not near_block and turn is not None and turn > p['switch_turn_deg']:
                if self._keeping:
                    return None, ''                   # said once per route
                self._keeping = True
                where = f'blocked {s[int(np.argmax(blocked))] - s_proj:.1f} m ahead' if blocked.any() else 'clear'
                return None, (f'[local-plan] keeping the route ({where}): the new one leaves {turn:.0f} deg '
                              f'off it')
        self._keeping = False
        keep = np.concatenate([[True], np.hypot(*np.diff(new, axis=0).T) > 1e-3])
        new = new[keep]
        if len(new) < 2:
            return None, ''
        self.replans += 1
        why = stuck + ('route blocked' if blocked.any() else f'{left - length:.1f} m shorter')
        return new, f'[local-plan] goal: {why}; {len(new)} points, {length:.1f} m to the checkpoint'
