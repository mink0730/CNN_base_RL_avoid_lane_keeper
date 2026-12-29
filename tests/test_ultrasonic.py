"""The simulated HC-SR04 must read like deploy/device_checks/ultrasonic_min.cpp on the real car."""
import math
import unittest

import numpy as np

from simulator.raspbot_core import RaspbotSim
from simulator.scene import START_X, START_Y
from simulator.ultrasonic import Ultrasonic, speed_of_sound_m_s
from simulator.vehicle_parameters import ULTRASONIC, VEHICLE

FACE_X = START_X+ULTRASONIC['position_body_m_assumed'][0]  # transducer face at reset (yaw 0)
EXACT = dict(ULTRASONIC, pulse_jitter_us_assumed=0.)


def wall(distance, yaw_deg=0., lateral=0., half_width=.3, name='wall'):
    """Thin box whose near face is `distance` ahead of the sensor face (before rotation)."""
    x = FACE_X+distance+.01*math.cos(math.radians(yaw_deg))
    return (f'<geom name="{name}" type="box" size=".01 {half_width} .15" pos="{x} {START_Y+lateral} .15" '
            f'euler="0 0 {yaw_deg}" rgba=".8 .2 .2 1"/>')


def read(extra='', config=EXACT, seed=0):
    sim = RaspbotSim(extra_worldbody=extra)
    try:
        sim.reset()
        return Ultrasonic(sim, config, seed=seed).measure()
    finally:
        sim.close()


class UltrasonicTests(unittest.TestCase):
    def test_wall_distance_matches_car_formula(self):
        for distance in (.05, .2, .5, 1., 2., 3.5):
            r = read(wall(distance))
            self.assertTrue(r.echo)
            self.assertEqual(r.geom, 'wall')
            self.assertAlmostEqual(r.distance_cm, r.pulse_us*.0343/2, places=9)  # ultrasonic_min.cpp
            # 20 C air is 343.4 m/s, the car assumes 343 m/s: 0.12 % short; plus 2.6 cm baseline
            self.assertAlmostEqual(r.distance_cm, 100*distance, delta=.002*100*distance+.2)
            self.assertTrue(r.text().startswith('Distance: ') and r.text().endswith(' cm'))

    def test_open_space_gives_no_echo_pulse_not_floor(self):
        r = read()  # floor and track sheet only: grazing incidence, no echo
        self.assertFalse(r.echo)
        self.assertAlmostEqual(r.pulse_us, ULTRASONIC['no_echo_pulse_us_assumed'])
        self.assertAlmostEqual(r.distance_cm, ULTRASONIC['no_echo_pulse_us_assumed']*.0343/2)

    def test_timeout_when_no_echo_pulse_exceeds_50_ms(self):
        r = read(config=dict(EXACT, no_echo_pulse_us_assumed=200000.))
        self.assertIsNone(r.distance_cm)
        self.assertEqual(r.text(), 'echo edge timeout')

    def test_beyond_max_range_is_no_echo(self):
        self.assertFalse(read(wall(4.2)).echo)
        self.assertTrue(read(wall(3.9)).echo)

    def test_inside_min_range_reads_min_range(self):
        r = read(wall(.01))
        self.assertTrue(r.echo)
        expected = 2*ULTRASONIC['min_range_m']/(speed_of_sound_m_s(20)*1e-6)*.0343/2
        self.assertAlmostEqual(r.distance_cm, expected, places=6)

    def test_steeply_angled_wall_reflects_away(self):
        # A wide wall echoes while some ray meets it within the incidence limit; turned past
        # limit + beam half angle, the sound reflects away and no echo returns.
        limit = ULTRASONIC['max_incidence_deg_assumed']
        half = ULTRASONIC['beam_half_angle_deg_assumed']
        self.assertTrue(read(wall(.5, yaw_deg=limit-10, half_width=.6)).echo)
        self.assertFalse(read(wall(.5, yaw_deg=limit+half+1, half_width=.6)).echo)
        # A narrow panel at the same angle still echoes from its near edge (edge scattering).
        edge = read(wall(.5, yaw_deg=limit+half+1, half_width=.15))
        self.assertTrue(edge.echo)
        self.assertLess(edge.true_distance_m, .5)

    def test_beam_cone_limits_side_targets(self):
        half = math.radians(ULTRASONIC['beam_half_angle_deg_assumed'])
        # A narrow post 1 m ahead, inside and outside the cone
        inside = read(wall(1., lateral=.8*math.tan(half), half_width=.02, name='post'))
        outside = read(wall(1., lateral=1.3*math.tan(half), half_width=.02, name='post'))
        self.assertTrue(inside.echo)
        self.assertEqual(inside.geom, 'post')
        self.assertFalse(outside.echo)

    def test_nearest_surface_wins(self):
        r = read(wall(.8, name='far')+wall(.3, half_width=.05, name='near'))
        self.assertEqual(r.geom, 'near')

    def test_temperature_bias_like_the_car(self):
        cold = read(wall(1.), dict(EXACT, air_temperature_c=0.))
        warm = read(wall(1.), dict(EXACT, air_temperature_c=30.))
        self.assertAlmostEqual(cold.distance_cm/warm.distance_cm,
                               speed_of_sound_m_s(30)/speed_of_sound_m_s(0), places=6)

    def test_jitter_is_seeded_and_small(self):
        a = [read(wall(.5), ULTRASONIC, seed=s).distance_cm for s in range(8)]
        b = [read(wall(.5), ULTRASONIC, seed=s).distance_cm for s in range(8)]
        self.assertEqual(a, b)
        self.assertLess(np.std(a), .5)
        self.assertGreater(np.std(a), 0)

    def test_sensor_adds_no_mass_or_contacts(self):
        sim = RaspbotSim()
        try:
            self.assertAlmostEqual(float(sim.model.body_subtreemass[sim.car]), VEHICLE['total_mass_kg'], places=12)
            for name in ('ultrasonic_tx', 'ultrasonic_rx', 'ultrasonic_pcb'):
                geom = sim.model.geom(name)
                self.assertEqual((int(geom.contype[0]), int(geom.conaffinity[0])), (0, 0))
        finally:
            sim.close()


if __name__ == '__main__':
    unittest.main()
