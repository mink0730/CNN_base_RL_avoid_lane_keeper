"""Lane geometry and ground-truth lane metrics for rewards and termination.

These values come from the simulator state and are never given to the policy: the real car
has no way to measure them.

Geometry. The course has three painted loops, all rounded rectangles sharing one center:
outer white line, yellow center line, inner white line. Their straight edges and corner
radii were measured on assets/course.png (line centers, in pixels) and mapped to the world
with the same transform as the floor texture, so the geometry matches what the camera sees.
Art pixels are not square in the world (x and y scales differ by about 6%), so corners are
slightly elliptical; that is reproduced too. The corners are NOT concentric (white corners
are rounder than an offset of the yellow line), so lane width varies around corners.

Lanes and directions. The 'outer' lane lies between yellow and outer white, the 'inner' lane
between inner white and yellow. Driving direction is 'ccw' (counterclockwise, left curves)
or 'cw' (clockwise, right curves). The real car drives the OUTER lane in both directions
(the default): ccw has yellow on the left and outer white on the right, cw the reverse.

Conventions (all relative to the driving direction):
- station: distance along the lane center in the driving direction.
- cte: signed lateral offset from the lane center, + = LEFT. It is computed from the two
  boundary lines, cte = (offset_from_left_line + offset_from_right_line)/2, so it is exact
  where the lane widens; cte = +half_width on the left line, -half_width on the right line.
- left_margin / right_margin: distance from the chassis center to each boundary line,
  positive while inside the lane (negative = the center has crossed that line).
- heading_error = car yaw - lane tangent yaw, wrapped to [-pi, pi]; + = pointing left.
- curvature: 1/m, + = left turn (ccw lanes), - = right turn (cw lanes).
"""
import math

import numpy as np

from simulator import scene
# Painted line centers on assets/course.png: x_left, x_right, y_top, y_bottom, corner radius (px).
LINES_PX = {
    'outer_white': (44.0, 1401.5, 47.5, 929.5, 274.0),
    'yellow': (171.0, 1274.0, 183.5, 795.0, 185.0),
    'inner_white': (304.5, 1144.0, 314.5, 662.5, 97.5),
}
LANES = {'outer': ('yellow', 'outer_white'), 'inner': ('inner_white', 'yellow')}  # (inside, outside)
DIRECTIONS = ('ccw', 'cw')
DEFAULT_LANE = 'outer'
SPACING_PX = 2.5


def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


def pixels_to_world(points):
    """Same transform as the floor texture in scene.scene()."""
    points = np.asarray(points, dtype=np.float64)
    return np.column_stack(((points[:, 0]-scene.OUTER_CENTER_PX[0])*scene.ART_SCALE[0],
                            (scene.OUTER_CENTER_PX[1]-points[:, 1])*scene.ART_SCALE[1]))


def rounded_rectangle(x0, x1, y0, y1, radius, spacing=SPACING_PX):
    """Closed counterclockwise (in the world) polyline of a rounded rectangle in pixels."""
    # Corner centers and start angles (pixel frame, y down), walked in one consistent order.
    corners = [(x1-radius, y1-radius, 0.), (x1-radius, y0+radius, -90.),
               (x0+radius, y0+radius, -180.), (x0+radius, y1-radius, -270.)]
    points = []
    for i, (cx, cy, start) in enumerate(corners):
        count = max(2, math.ceil(radius*math.pi/2/spacing))
        angles = np.radians(np.linspace(start+90, start, count, endpoint=False))
        points.extend(np.column_stack((cx+radius*np.cos(angles), cy+radius*np.sin(angles))))
        end = np.array([cx+radius*math.cos(math.radians(start)), cy+radius*math.sin(math.radians(start))])
        nx, ny, nstart = corners[(i+1) % 4]
        target = np.array([nx+radius*math.cos(math.radians(nstart+90)), ny+radius*math.sin(math.radians(nstart+90))])
        steps = max(1, math.ceil(np.linalg.norm(target-end)/spacing))
        points.extend(end+t*(target-end) for t in np.linspace(0, 1, steps, endpoint=False))
    world = pixels_to_world(points)
    area = .5*np.sum(world[:, 0]*np.roll(world[:, 1], -1)-np.roll(world[:, 0], -1)*world[:, 1])
    return world if area > 0 else world[::-1].copy()


class Polyline:
    """Closed polyline ordered in the driving direction."""

    def __init__(self, points):
        points = np.asarray(points, dtype=np.float64)
        keep = np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1) > 1e-9
        self.points = points[keep]
        self.segments = np.roll(self.points, -1, axis=0)-self.points
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.stations = np.r_[0., np.cumsum(self.lengths)]
        self.length = float(self.stations[-1])
        self.unit = self.segments/self.lengths[:, None]
        chord = np.roll(self.points, -1, axis=0)-np.roll(self.points, 1, axis=0)
        # Vertex tangents interpolated along segments: heading is continuous, not stepped.
        self.vertex_yaw = np.arctan2(chord[:, 1], chord[:, 0])
        segment_yaw = np.arctan2(self.segments[:, 1], self.segments[:, 0])
        turn = (np.roll(segment_yaw, -1)-segment_yaw+math.pi) % (2*math.pi)-math.pi
        self.curvature = turn/(.5*(self.lengths+np.roll(self.lengths, -1)))

    def project(self, point):
        """(index, fraction, station, signed offset + left of the polyline direction)."""
        offset = point-self.points
        fraction = np.clip((offset*self.segments).sum(axis=1)/self.lengths**2, 0, 1)
        distance = np.linalg.norm(offset-fraction[:, None]*self.segments, axis=1)
        i = int(np.argmin(distance))
        tx, ty = self.unit[i]
        dx, dy = offset[i]-fraction[i]*self.segments[i]
        return i, float(fraction[i]), float(self.stations[i]+fraction[i]*self.lengths[i]), float(tx*dy-ty*dx)

    def tangent_yaw(self, index, fraction):
        start = self.vertex_yaw[index]
        end = self.vertex_yaw[(index+1) % len(self.vertex_yaw)]
        return wrap(start+fraction*wrap(end-start))

    def locate(self, station):
        station %= self.length
        i = min(len(self.points)-1, int(np.searchsorted(self.stations, station, side='right')-1))
        return i, (station-self.stations[i])/self.lengths[i]


class Track:
    def __init__(self, direction='ccw', lane=DEFAULT_LANE):
        if direction not in DIRECTIONS:
            raise ValueError("direction must be 'ccw' or 'cw'")
        if lane not in LANES:
            raise ValueError("lane must be 'outer' or 'inner'")
        self.direction, self.lane = direction, lane
        self.lines = {name: rounded_rectangle(*params) for name, params in LINES_PX.items()}
        inside, outside = LANES[lane]
        middle = (np.array(LINES_PX[inside])+np.array(LINES_PX[outside]))/2
        order = (lambda p: p) if direction == 'ccw' else (lambda p: p[::-1].copy())
        self.center = Polyline(order(rounded_rectangle(*middle)))
        # Counterclockwise travel has the loop's inside on the left.
        left, right = (inside, outside) if direction == 'ccw' else (outside, inside)
        self.left_line_name, self.right_line_name = left, right
        self.left = Polyline(order(self.lines[left]))
        self.right = Polyline(order(self.lines[right]))
        self.length = self.center.length
        self.curvature = self.center.curvature
        widths = [self.metrics(*self.pose_at(s))['half_width'] for s in np.linspace(0, self.length, 200, endpoint=False)]
        self.half_width = float(np.mean(widths))
        self.half_width_range = (float(np.min(widths)), float(np.max(widths)))

    def metrics(self, x, y, yaw=0.):
        """Ground-truth lane state of a chassis pose (see module docstring)."""
        point = np.array([x, y])
        index, fraction, station, _ = self.center.project(point)
        left_offset = self.left.project(point)[3]     # negative inside the lane
        right_offset = self.right.project(point)[3]   # positive inside the lane
        return dict(station=station, cte=(left_offset+right_offset)/2,
                    left_margin=-left_offset, right_margin=right_offset,
                    half_width=(right_offset-left_offset)/2,
                    heading_error=wrap(yaw-self.center.tangent_yaw(index, fraction)),
                    curvature=float(self.center.curvature[index]), index=index)

    def station_delta(self, previous, current):
        """Signed forward progress between two stations, robust to the lap seam."""
        return (current-previous+self.length/2) % self.length-self.length/2

    def pose_at(self, station, lateral=0., heading_offset=0.):
        """World (x, y, yaw) at a station, lateral offset (+ left) and heading offset."""
        index, fraction = self.center.locate(station)
        yaw = self.center.tangent_yaw(index, fraction)
        x, y = (self.center.points[index]+fraction*self.center.segments[index]
                + lateral*np.array([-math.sin(yaw), math.cos(yaw)]))
        return float(x), float(y), wrap(yaw+heading_offset)
