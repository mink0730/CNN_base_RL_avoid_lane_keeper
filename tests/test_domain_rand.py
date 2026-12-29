"""Domain randomization: every factor acts, nothing accumulates, draws are seeded."""
import unittest

import numpy as np

from rlenv.domain_rand import Conditions, DomainApplier
from rlenv.lane_env import LaneTask
from tests.common import nominal_config

START = dict(direction='ccw', station=1.0, lateral=0.02, heading=0.1, obstacles=False)


def rollout(task, frames=20, action=.3):
    obs, _ = task.reset(seed=4, options=START)
    out = [obs['image']]
    for _ in range(frames):
        obs, *_ = task.step([action])
        out.append(obs['image'])
    return np.stack(out), task.sim.pose()


class DomainApplierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = LaneTask(nominal_config())
        cls.applier = DomainApplier(cls.task)

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def test_nominal_conditions_change_nothing(self):
        reference = LaneTask(nominal_config())
        try:
            expected, pose = rollout(reference)
        finally:
            reference.close()
        self.applier.apply(Conditions())
        got, got_pose = rollout(self.task)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_allclose(got_pose, pose, atol=1e-12)

    def test_apply_does_not_accumulate(self):
        m = self.task.sim.model
        before = (m.cam_quat.copy(), m.body_mass.copy(), m.geom_friction.copy(), m.mat_emission.copy())
        hard = Conditions(pitch_deg=2, mass=1.1, friction=.7, light=.6, k1_scale=1.3, torque=.8, latency_s=.05)
        self.applier.apply(hard)
        self.applier.apply(hard)
        self.applier.apply(Conditions(response_time=.12))
        self.applier.apply(Conditions())
        self.assertEqual(self.task.sim.motor.response_time, .06)
        for a, b in zip(before, (m.cam_quat, m.body_mass, m.geom_friction, m.mat_emission)):
            np.testing.assert_allclose(a, b, atol=1e-15)
        self.assertEqual(self.task.timing.latency_steps, 0)

    def test_positive_pitch_looks_further_down(self):
        task, m = self.task, self.task.sim.model
        def forward_z():
            import mujoco
            mujoco.mj_forward(m, task.sim.data)
            return -task.sim.data.cam_xmat[self.applier.cam].reshape(3, 3)[2, 2]   # camera looks along -z
        self.applier.apply(Conditions())
        task.reset(seed=1, options=START)
        z0 = forward_z()
        self.applier.apply(Conditions(pitch_deg=3))
        z1 = forward_z()
        self.applier.apply(Conditions())
        self.assertAlmostEqual(np.degrees(np.arcsin(-z0)), 31.34, places=1)
        self.assertAlmostEqual(np.degrees(np.arcsin(-z1)), 34.34, places=1)

    def test_factors_change_what_they_should(self):
        self.applier.apply(Conditions())
        base_obs, base_pose = rollout(self.task)
        for cond, changes_image, changes_motion in [
                (Conditions(exposure=.6), True, False), (Conditions(k1_scale=1.3), True, False),
                (Conditions(torque=.8), True, True), (Conditions(latency_s=.06), True, True),
                (Conditions(response_time=.12), True, True)]:
            self.applier.apply(cond)
            obs, pose = rollout(self.task)
            self.assertEqual(not np.array_equal(obs[0], base_obs[0]), changes_image and not changes_motion, cond)
            self.assertEqual(not np.allclose(pose, base_pose, atol=1e-9), changes_motion, cond)
        self.applier.apply(Conditions())


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.config = nominal_config()
        self.ranges = self.config['randomization']

    def test_samples_stay_in_range_and_are_reproducible(self):
        from rlenv.domain_rand import sample
        draws = [sample(np.random.default_rng(i), self.ranges) for i in range(300)]
        self.assertEqual(sample(np.random.default_rng(7), self.ranges), draws[7])
        lo, hi = self.ranges['exposure']
        exposure = np.array([d.exposure for d in draws])
        self.assertTrue(np.all((exposure >= lo) & (exposure <= hi)))
        self.assertLess(abs(np.median(np.log(exposure))-np.log(np.sqrt(lo*hi))), .15)   # log-uniform
        dz = np.array([d.dead_zone for d in draws])*255
        self.assertTrue(np.all((dz >= 15) & (dz <= 26)))
        self.assertEqual(len(draws[0].offset), 3)
        latency = np.array([d.latency_s for d in draws])
        self.assertTrue(latency.min() >= 0 and latency.max() <= .1)

    def test_per_channel_ranges_bias_red(self):
        from rlenv.domain_rand import sample, validate_ranges
        ranges = {'channel_gain': [[1., 1.3], [.9, 1.], [.9, 1.]], 'offset_dn': [[20., 40.], [-5., 5.], [-5., 5.]]}
        validate_ranges(ranges)
        draws = [sample(np.random.default_rng(i), ranges) for i in range(100)]
        gain = np.array([d.channel_gain for d in draws])
        offset = np.array([d.offset for d in draws])
        self.assertTrue(np.all(gain[:, 0] >= 1.) and np.all(gain[:, 1:] <= 1.))
        self.assertTrue(np.all(offset[:, 0] >= 20.) and np.all(np.abs(offset[:, 1:]) <= 5.))
        with self.assertRaises(ValueError):
            validate_ranges({'offset_dn': [[0., 1.], [0., 1.]]})
        with self.assertRaises(ValueError):
            validate_ranges({'channel_gain': [[1., .5], [1., 1.], [1., 1.]]})

    def test_unknown_factor_is_rejected(self):
        from rlenv.domain_rand import validate_ranges
        with self.assertRaises(ValueError):
            validate_ranges({'enabled': True, 'exposur': [.5, 1.]})
        with self.assertRaises(ValueError):
            validate_ranges({'exposure': [0., 1.]})

    def test_randomized_task_is_seeded_and_keeps_start_distribution(self):
        cfg = dict(self.config)
        cfg['randomization'] = dict(self.ranges, enabled=True)
        nominal, randomized = LaneTask(self.config), LaneTask(cfg)
        try:
            _, info_n = nominal.reset(seed=11)
            obs_a, info_a = randomized.reset(seed=11)
            cond_a = randomized.conditions
            obs_b, _ = randomized.reset(seed=11)
            self.assertEqual(randomized.conditions, cond_a)
            np.testing.assert_array_equal(obs_a['image'], obs_b['image'])
            self.assertNotEqual(cond_a, Conditions())
            self.assertEqual(nominal.start, randomized.start)          # same start for the same seed
            randomized.reset(seed=12)
            self.assertNotEqual(randomized.conditions, cond_a)
            fixed = Conditions(exposure=.5)
            randomized.reset(seed=11, options=dict(conditions=fixed))
            self.assertEqual(randomized.conditions, fixed)
            nominal.reset(seed=3, options=dict(conditions=fixed))
            nominal.reset(seed=3)                                       # back to nominal afterwards
            self.assertEqual(nominal.conditions, Conditions())
        finally:
            nominal.close()
            randomized.close()

    def test_dropped_frames_and_jitter(self):
        task = LaneTask(self.config)
        try:
            task.reset(seed=1, options=dict(conditions=Conditions(frame_drop=1.)))
            task.step([0.])
            self.assertEqual(task.driver.frame, 2)
            self.assertEqual(task.driver.capture, task.timing.frame_step(2))
            task.reset(seed=1, options=dict(conditions=Conditions(frame_jitter_s=.003)))
            captures = []
            for _ in range(60):
                task.step([0.])
                captures.append(task.driver.capture)
            nominal = [task.timing.frame_step(k) for k in range(1, 61)]
            offsets = np.array(captures)-np.array(nominal)
            self.assertTrue(np.all(np.abs(offsets) <= 2) and np.any(offsets != 0))
            self.assertTrue(np.all(np.diff(captures) > 0))
        finally:
            task.close()


if __name__ == '__main__':
    unittest.main()
