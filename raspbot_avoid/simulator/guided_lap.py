"""Prescribed simulation poses for camera tests; never a vehicle controller."""
import math
import numpy as np


class GuidedLap:
    def __init__(self, yellow_path, lane_offset, start_xy, speed=.20):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError('camera lap speed must be finite and positive')
        points = np.asarray(yellow_path, dtype=np.float64)
        tangent = np.roll(points, -1, axis=0)-np.roll(points, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        # The supplied loop is counterclockwise: its right normal points out.
        self.path = points+lane_offset*np.column_stack((tangent[:, 1], -tangent[:, 0]))
        self.segments = np.roll(self.path, -1, axis=0)-self.path
        self.lengths = np.linalg.norm(self.segments, axis=1)
        if np.any(self.lengths <= 1e-10):
            raise ValueError('Guided path contains a degenerate segment')
        self.stations = np.r_[0., np.cumsum(self.lengths)]
        self.length = float(self.stations[-1])
        fraction = np.clip(((start_xy-self.path)*self.segments).sum(axis=1)/self.lengths**2, 0, 1)
        index = int(np.argmin(np.linalg.norm(self.path+fraction[:, None]*self.segments-start_xy, axis=1)))
        self.start_station = self.stations[index]+fraction[index]*self.lengths[index]
        tangents = np.roll(self.path, -1, axis=0)-np.roll(self.path, 1, axis=0)
        self.tangents = tangents/np.linalg.norm(tangents, axis=1)[:, None]
        self.speed = speed

    @property
    def duration(self):
        return self.length/self.speed

    def pose(self, elapsed):
        distance = min(self.length, max(0., elapsed*self.speed))
        station = (self.start_station+distance) % self.length
        index = min(len(self.path)-1, int(np.searchsorted(self.stations, station, side='right')-1))
        fraction = (station-self.stations[index])/self.lengths[index]
        xy = self.path[index]+fraction*self.segments[index]
        tangent = (1-fraction)*self.tangents[index]+fraction*self.tangents[(index+1) % len(self.path)]
        yaw = math.atan2(tangent[1], tangent[0])
        return xy, yaw, distance

    def apply(self, model, data, elapsed, wheel_radius, track_width):
        """Set the free joint and wheel poses without physics or motor feedback."""
        xy, yaw, distance = self.pose(elapsed)
        _, next_yaw, _ = self.pose(min(self.duration, elapsed+.001))
        yaw_rate = ((next_yaw-yaw+math.pi) % (2*math.pi)-math.pi)/.001
        initial_yaw = self.pose(0)[1]
        turned = (yaw-initial_yaw) % (2*math.pi)
        if elapsed >= self.duration:
            turned = 2*math.pi
        data.qpos[:3] = [*xy, wheel_radius]
        data.qpos[3:7] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        data.qvel[:] = 0
        moving = elapsed < self.duration
        speed = self.speed if moving else 0.
        data.qvel[:3] = [speed*math.cos(yaw), speed*math.sin(yaw), 0]
        data.qvel[5] = yaw_rate if moving else 0.
        for name, side in (('fl', -1), ('fr', 1), ('rl', -1), ('rr', 1)):
            joint = model.joint('j_'+name)
            data.qpos[joint.qposadr[0]] = (distance+side*track_width*turned/2)/wheel_radius
            data.qvel[joint.dofadr[0]] = (speed+side*track_width*yaw_rate/2)/wheel_radius if moving else 0.
        data.ctrl[:] = 0
        return distance
