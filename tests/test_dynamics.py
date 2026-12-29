"""Physical parameter and actuator checks; no renderer is required."""
import math
import unittest
import numpy as np
import mujoco
from simulator import scene
from simulator.motor_model import MotorModel
from simulator.vehicle_parameters import CAMERA, CAMERA_PROJECTION_HEIGHT, MOTOR


class Dynamics(unittest.TestCase):
    def model(self):
        return mujoco.MjModel.from_xml_string(scene.scene())

    def test_mass_geometry_and_actuator_units(self):
        model = self.model()
        self.assertAlmostEqual(float(model.body_mass.sum()), .599, places=12)
        car = [b for b in range(model.nbody) if model.body_rootid[b] == model.body('car').id]
        self.assertTrue(np.all(model.body_inertia[car] > 0))   # obstacle slots are massless mocap bodies
        np.testing.assert_allclose(model.actuator_gear[:,0], 1)
        for name, front, side in [('fl',1,1),('fr',1,-1),('rl',-1,1),('rr',-1,-1)]:
            body = model.body(name).id
            np.testing.assert_allclose(model.body_pos[body], [front*.117/2,side*.132/2,0])
            geom = model.body_geomadr[body]
            np.testing.assert_allclose(model.geom_size[geom,:2], [.0325,.027/2])
            joint = model.joint('j_'+name).id
            self.assertAlmostEqual(model.dof_damping[model.jnt_dofadr[joint]], MOTOR['damping_nm_s_rad'])
            self.assertAlmostEqual(model.dof_armature[model.jnt_dofadr[joint]], .00005)

    def test_activation_and_saturation(self):
        motor = MotorModel()
        torque = motor.update([1,1,1,1], .06)
        np.testing.assert_allclose(motor.activation, 1-math.exp(-1))
        np.testing.assert_allclose(torque, MOTOR['torque_coefficient_nm']*(1-math.exp(-1)))
        np.testing.assert_allclose(MotorModel(response_time=0).update([2,-2,0,0],.002),
                                   MOTOR['torque_coefficient_nm']*np.array([1,-1,0,0]))

    def test_unloaded_wheels_reach_model_equilibrium(self):
        model = self.model()
        model.opt.gravity[:] = 0
        data = mujoco.MjData(model)
        data.qpos[2] = 1  # Evaluation only, wheels clear of the ground.
        motor = MotorModel()
        for _ in range(2500):
            data.ctrl[:] = motor.update([1]*4,model.opt.timestep)
            mujoco.mj_step(model,data)
        expected = MOTOR['torque_coefficient_nm']/MOTOR['damping_nm_s_rad']
        np.testing.assert_allclose(data.qvel[6:], expected,atol=.02)
        self.assertTrue(np.all(np.isfinite(data.qpos)))

    def test_forward_left_right_and_coasting(self):
        outcomes = []
        for command in ([.4]*4,[.2,.5,.2,.5],[.5,.2,.5,.2]):
            model = self.model()
            data = mujoco.MjData(model)
            motor = MotorModel()
            start = data.qpos[:2].copy()
            for _ in range(500):
                data.ctrl[:] = motor.update(command,model.opt.timestep)
                mujoco.mj_step(model,data)
            mujoco.mj_forward(model,data)
            rotation = data.xmat[model.body('car').id].reshape(3,3)
            outcomes.append((data.qpos[0]-start[0],math.atan2(rotation[1,0],rotation[0,0])))
            for _ in range(1000):
                data.ctrl[:] = motor.update([0]*4,model.opt.timestep)
                mujoco.mj_step(model,data)
            self.assertLess(np.linalg.norm(data.qvel[:2]), .002)
        self.assertGreater(outcomes[0][0],.05)
        self.assertGreater(outcomes[1][1],.01)
        self.assertLess(outcomes[2][1],-.01)

    def test_camera_pose_and_static_projection(self):
        model = self.model()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        np.testing.assert_allclose(model.cam_pos[0], [.115,0,.076])
        self.assertAlmostEqual(data.cam_xpos[0,2],.1095)
        for _ in range(500):
            mujoco.mj_step(model,data)
        mujoco.mj_forward(model,data)
        actual_height = data.cam_xpos[0,2]-CAMERA['track_art_height_m']
        self.assertAlmostEqual(actual_height,CAMERA_PROJECTION_HEIGHT,delta=.0002)
        bottom_ray = data.cam_xmat[0].reshape(3,3) @ np.array([0,-math.tan(math.radians(65/2)),-1])
        distance = np.linalg.norm((-actual_height/bottom_ray[2])*bottom_ray[:2])
        self.assertAlmostEqual(distance,.053,delta=.001)


if __name__ == '__main__':
    unittest.main()
