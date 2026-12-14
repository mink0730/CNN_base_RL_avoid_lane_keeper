"""Obstacles on the floor: a fixed pool of mocap bodies moved and resized per episode.

The pool is part of the scene from the start (no recompiling per episode). Unused slots are
parked far under the floor, where nothing sees or touches them, so a scene with no active
obstacle renders and drives exactly like the obstacle-free scene.

An obstacle is a box, an upright cylinder, or a stopped model car (shape 'car': several parts,
CarParts, each in its own slot) standing on the floor. It is static (a mocap body cannot be
pushed) and collides with the car, so driving into it stops the car; collisions() reports such
contacts. The ultrasonic rays and the camera see it like any other geom.

Looks (O-6): every slot has one material per look (plain, checker, fine checker, noise,
gradient, framed; grayscale textures tinted by the geom rgba). A look is chosen by switching
the geom's material: the renderer copies texture assignments once, when its context is made,
so a material's texture cannot change later, but its specular/shininess can (read every
frame). The plain look renders like a geom without material (identical in a fresh renderer,
within 1 DN after textured looks were drawn).

The slots follow the car in the body list (the car stays body 1) and are massless (a mocap
body is fixed, so its mass never enters the dynamics).

Placement is in world coordinates; lane-relative sampling lives in rlenv/obstacle_course.py.
"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np

SHAPES = ('box', 'cylinder')
OBSTACLE_SHAPES = SHAPES+('car',)
SLOTS = {'box': 16, 'cylinder': 12}   # a model car takes 5 boxes and 4 wheels (cylinders)
SLOTS_PER_SHAPE = 3                    # plain boxes / cylinders per episode
# Looks: grayscale cube textures (one image per box face; cylinders get the side faces),
# tinted by the geom rgba. 'plain' = no texture. A builtin checker is 2x2 cells per face.
TEXTURES = {
    'plain': None,
    'checker': 'builtin="checker" rgb1="1 1 1" rgb2=".45 .45 .45" width="64" height="64"',
    'noise': 'builtin="flat" rgb1=".85 .85 .85" mark="random" random=".35" markrgb=".35 .35 .35" width="128" height="128"',
    'gradient': 'builtin="gradient" rgb1="1 1 1" rgb2=".35 .35 .35" width="64" height="64"',
    'framed': 'builtin="flat" rgb1=".9 .9 .9" mark="edge" markrgb=".2 .2 .2" width="64" height="64"',
}
LOOKS = tuple(TEXTURES)
PARK = (50., 50., -10.)          # far away and under the floor
HIDDEN_GROUP = 3                 # not rendered by default (mjvOption.geomgroup shows 0-2)
FLOOR_GAP_M = .0005              # lift off the floor plane to avoid z-fighting


@dataclass(frozen=True)
class Look:
    """Surface of an obstacle part: texture name (LOOKS), specular and shininess.
    Look() is the plain default look (MuJoCo's default material values)."""
    texture: str = 'plain'
    specular: float = .5
    shininess: float = .5

    def __post_init__(self):
        if self.texture not in TEXTURES:
            raise ValueError(f'texture must be one of {LOOKS}')
        if not (0 <= self.specular <= 1 and 0 <= self.shininess <= 1):
            raise ValueError('look specular/shininess must be in [0, 1]')


@dataclass(frozen=True)
class Part:
    """One piece of a model car in the car's frame (x forward, y left, z up from the floor):
    shape 'box' (length, width, height) or 'wheel' = cylinder with its axis along y
    (diameter, diameter, width). pos is the piece's center."""
    shape: str
    pos: tuple
    size: tuple
    rgba: tuple
    look: Look = Look()


@dataclass(frozen=True)
class Obstacle:
    """World-frame obstacle. size: box (length along yaw, width, height) full sizes in m;
    cylinder (diameter, diameter, height); car: overall bounding box (length, width, height)
    plus its parts. rgba: 4 floats in [0, 1].
    camera_visible=False puts the geom in HIDDEN_GROUP: the cameras (default geom groups 0-2)
    do not draw it, but rays (sonar) and contacts still see it. Alpha 0 would not work: the
    ray casts skip fully transparent geoms."""
    shape: str
    x: float
    y: float
    yaw: float
    size: tuple
    rgba: tuple = (.85, .2, .15, 1.)
    camera_visible: bool = True
    look: Look = Look()
    parts: tuple = ()

    def __post_init__(self):
        if self.shape not in OBSTACLE_SHAPES:
            raise ValueError(f'shape must be one of {OBSTACLE_SHAPES}')
        if (self.shape == 'car') != bool(self.parts):
            raise ValueError('a car obstacle needs parts, other shapes none')
        if len(self.size) != 3 or any(not math.isfinite(v) or v <= 0 for v in self.size):
            raise ValueError('obstacle size must be three positive values')
        if self.shape == 'cylinder' and abs(self.size[0]-self.size[1]) > 1e-12:
            raise ValueError('cylinder size is (diameter, diameter, height)')
        if not all(math.isfinite(v) for v in (self.x, self.y, self.yaw)):
            raise ValueError('obstacle pose must be finite')

    def pieces(self):
        """[(shape, position in the obstacle frame, size, rgba, look, wheel)]; plain shapes are
        one piece standing on the floor."""
        if self.shape != 'car':
            return [(self.shape, (0., 0., self.size[2]/2), self.size, self.rgba, self.look, False)]
        return [('cylinder' if p.shape == 'wheel' else 'box', p.pos, p.size, p.rgba, p.look, p.shape == 'wheel')
                for p in self.parts]


def slot_name(shape, index):
    return f'obstacle_{shape}_{index}'


def texture_name(look):
    return f'obstacle_tex_{look}'


def material_name(slot, look):
    return f'{slot}_{look}'


def pool_assets():
    """<asset> entries: the look textures and, per slot, one material per look."""
    out = [f'<texture name="{texture_name(k)}" type="cube" {v}/>' for k, v in TEXTURES.items() if v]
    for shape in SHAPES:
        for i in range(SLOTS[shape]):
            for k, v in TEXTURES.items():
                texture = f'texture="{texture_name(k)}"' if v else ''
                out.append(f'<material name="{material_name(slot_name(shape, i), k)}" {texture}/>')
    return ''.join(out)


def pool_xml():
    """Mocap bodies for the scene's <worldbody>; each holds one geom named like its body, with
    its own material. The geom rgba (non-default) overrides the material color and tints its
    texture."""
    bodies = []
    for shape in SHAPES:
        size = '.05 .05 .05' if shape == 'box' else '.05 .05'
        for i in range(SLOTS[shape]):
            name = slot_name(shape, i)
            bodies.append(f'<body name="{name}" mocap="true" pos="{PARK[0]} {PARK[1]} {PARK[2]}">'
                          f'<geom name="{name}" type="{shape}" size="{size}" rgba=".85 .2 .15 1" material="{material_name(name, "plain")}" '
                          f'friction=".6 .005 .0001" mass="0"/></body>')
    return ''.join(bodies)


class ObstaclePool:
    def __init__(self, sim):
        self.sim = sim
        self.model, self.data = sim.model, sim.data
        m = self.model
        self.slots = {shape: [(m.body(slot_name(shape, i)).id, m.geom(slot_name(shape, i)).id)
                              for i in range(SLOTS[shape])] for shape in SHAPES}
        self.materials = {geom: {k: m.material(material_name(m.geom(geom).name, k)).id for k in LOOKS}
                          for slots in self.slots.values() for _, geom in slots}
        self.mocap = {body: int(m.body_mocapid[body]) for slots in self.slots.values() for body, _ in slots}
        self.geom_ids = {geom for slots in self.slots.values() for _, geom in slots}
        car = m.body('car').id
        self.car_geoms = [g for g in range(m.ngeom)
                          if m.body_rootid[m.geom_bodyid[g]] == car and m.geom_contype[g] | m.geom_conaffinity[g]]
        self.active = []             # [(Obstacle, geom id)], one entry per piece
        # A massless body gets an arbitrary inertial frame from the compiler, and MuJoCo keeps
        # body bounding volumes in that frame. A mocap body never uses it for dynamics, so put
        # it at the body origin; _resize() then writes the bounding box centered there.
        for body in self.mocap:
            m.body_ipos[body] = 0.
            m.body_iquat[body] = (1., 0., 0., 0.)

    def clear(self):
        for slots in self.slots.values():
            for body, _ in slots:
                self._move(body, PARK, 0.)
        self.active = []
        mujoco.mj_forward(self.model, self.data)

    def place(self, obstacles):
        """Replace the active set. Positions persist through RaspbotSim.reset() (model body_pos
        is updated too, and mj_resetData copies it into mocap_pos)."""
        self.clear()
        plain = {shape: sum(o.shape == shape for o in obstacles) for shape in SHAPES}
        if max(plain.values()) > SLOTS_PER_SHAPE:
            raise ValueError(f'at most {SLOTS_PER_SHAPE} box and {SLOTS_PER_SHAPE} cylinder obstacles')
        used = {shape: 0 for shape in SHAPES}
        for obstacle in obstacles:
            c, s = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
            for shape, (px, py, pz), size, rgba, look, wheel in obstacle.pieces():
                if used[shape] >= SLOTS[shape]:
                    raise ValueError(f'obstacle pool has only {SLOTS[shape]} {shape} slots')
                body, geom = self.slots[shape][used[shape]]
                used[shape] += 1
                self._resize(geom, shape, size)
                self.model.geom_rgba[geom] = rgba
                self.model.geom_group[geom] = 0 if obstacle.camera_visible else HIDDEN_GROUP
                self._look(geom, look)
                position = (obstacle.x+c*px-s*py, obstacle.y+s*px+c*py, pz+FLOOR_GAP_M)
                self._move(body, position, obstacle.yaw, wheel)
                self.active.append((obstacle, geom))
        mujoco.mj_forward(self.model, self.data)

    def _look(self, geom, look):
        m = self.model
        mat = m.geom_matid[geom] = self.materials[geom][look.texture]
        m.mat_specular[mat] = look.specular
        m.mat_shininess[mat] = look.shininess

    def _move(self, body, position, yaw, wheel=False):
        """Upright piece turned by yaw; a wheel also rolled 90 deg (cylinder axis along y)."""
        quat = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
        if wheel:
            roll = np.array([math.cos(math.pi/4), math.sin(math.pi/4), 0., 0.])
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, quat, roll)
            quat = out
        self.model.body_pos[body] = position
        self.model.body_quat[body] = quat
        mocap = self.mocap[body]
        self.data.mocap_pos[mocap] = position
        self.data.mocap_quat[mocap] = quat

    def _resize(self, geom, shape, size):
        """New size plus every bound MuJoCo derived from the old one at compile time: geom
        bounding sphere and box, and the body's bounding-volume hierarchy (mj_multiRay culls
        rays with it, so a stale BVH hides the resized parts from the ultrasonic)."""
        m = self.model
        a, b, h = (v/2 for v in size)
        if shape == 'box':
            m.geom_size[geom] = (a, b, h)
            aabb = (0., 0., 0., a, b, h)
            m.geom_rbound[geom] = math.sqrt(a*a+b*b+h*h)
        else:
            m.geom_size[geom] = (a, h, 0.)
            aabb = (0., 0., 0., a, a, h)
            m.geom_rbound[geom] = math.sqrt(a*a+h*h)
        m.geom_aabb[geom] = aabb
        body = m.geom_bodyid[geom]
        if m.body_bvhnum[body] != 1:
            raise RuntimeError('obstacle body must hold exactly one geom')
        m.bvh_aabb[m.body_bvhadr[body]] = aabb      # geom sits at the body origin

    # ----- ground truth -------------------------------------------------------------------
    def collisions(self):
        """Names of active obstacles currently in contact with any part of the car."""
        hit = set()
        active = {geom for _, geom in self.active}
        car = set(self.car_geoms)
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & active and pair & car:
                hit.add(self.model.geom((pair & active).pop()).name)
        return sorted(hit)

    def clearance(self, distmax=1.):
        """Smallest distance (m) between the car's colliding geoms and any active obstacle,
        capped at distmax; negative = penetration. None without active obstacles.

        mj_geomDistance is wrong for box-box pairs (MuJoCo 3.3.7 returns 0 for boxes ~0.2 m
        apart), so box-box pairs use _box_box_distance (upright obstacle, near-level car)."""
        if not self.active:
            return None
        best = distmax
        fromto = np.zeros(6)
        m, d = self.model, self.data
        for _, geom in self.active:
            for car_geom in self.car_geoms:
                # Bounding spheres farther apart than the best so far cannot do better.
                if (np.linalg.norm(d.geom_xpos[geom]-d.geom_xpos[car_geom])
                        - m.geom_rbound[geom]-m.geom_rbound[car_geom]) >= best:
                    continue
                if self.model.geom_type[car_geom] == self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                    best = min(best, self._box_box_distance(car_geom, geom))
                else:
                    best = min(best, mujoco.mj_geomDistance(self.model, self.data, car_geom, geom, distmax, fromto))
        return float(best)

    def _box_box_distance(self, a, b):
        """Footprint distance of two boxes (convex polygons in the floor plane, separating-axis
        test for overlap) combined with the gap between their height ranges. Penetration is
        reported as 0. Exact for upright boxes; the car tilts only a few degrees."""
        polygons, heights = [], []
        for g in (a, b):
            center, rot, half = self.data.geom_xpos[g], self.data.geom_xmat[g].reshape(3, 3), self.model.geom_size[g]
            corners = np.array([center+rot@(half*np.array(s)) for s in
                                ((1, 1, 1), (1, -1, 1), (-1, -1, 1), (-1, 1, 1), (1, 1, -1), (1, -1, -1), (-1, -1, -1), (-1, 1, -1))])
            polygons.append(_convex_hull(corners[:, :2]))
            heights.append((corners[:, 2].min(), corners[:, 2].max()))
        dz = max(0., heights[0][0]-heights[1][1], heights[1][0]-heights[0][1])
        d2 = _polygon_distance(*polygons)
        return float(math.hypot(d2, dz))


def _convex_hull(points):
    pts = sorted(map(tuple, np.round(points, 12)))
    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (out[-1][0]-out[-2][0])*(p[1]-out[-2][1])-(out[-1][1]-out[-2][1])*(p[0]-out[-2][0]) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(half(pts)+half(pts[::-1]))


def _segment_point(p, a, b):
    ab = b-a
    t = np.clip(np.dot(p-a, ab)/max(np.dot(ab, ab), 1e-18), 0., 1.)
    return float(np.linalg.norm(p-(a+t*ab)))


def _polygon_distance(p, q):
    """Distance between two convex polygons (0 if they overlap)."""
    for poly in (p, q):
        for i in range(len(poly)):
            edge = poly[(i+1) % len(poly)]-poly[i]
            axis = np.array([-edge[1], edge[0]])
            if np.max(p@axis) < np.min(q@axis) or np.max(q@axis) < np.min(p@axis):
                break
        else:
            continue
        break
    else:
        return 0.                       # no separating axis: overlap
    def one_way(a, b):              # vertices of a to edges of b
        return min(_segment_point(v, b[i], b[(i+1) % len(b)]) for v in a for i in range(len(b)))
    return min(one_way(p, q), one_way(q, p))
