"""Shared model assumptions and fixed camera calibration, loaded without physics state."""
import json
from pathlib import Path
import math

PARAMETER_FILE = Path(__file__).resolve().parents[1]/'configs/vehicle.json'
with PARAMETER_FILE.open() as stream:
    PARAMETERS = json.load(stream)

VEHICLE = PARAMETERS['vehicle']
CAMERA = PARAMETERS['camera']
MOTOR = PARAMETERS['motor']
ULTRASONIC = PARAMETERS.get('ultrasonic')


def validate_parameters():
    positive = [VEHICLE[key] for key in (
        'total_mass_kg', 'wheelbase_m', 'track_width_m', 'wheel_radius_m',
        'wheel_width_m', 'wheel_mass_kg_assumed')]
    positive += [MOTOR['torque_coefficient_nm'], MOTOR['damping_nm_s_rad']]
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        raise ValueError('Vehicle dimensions, masses, torque and damping must be positive')
    nonnegative = [VEHICLE['camera_proxy_mass_kg_assumed'], VEHICLE['ground_friction'],
                   VEHICLE['spawn_clearance_m'], MOTOR['response_time_s'], MOTOR['armature_kg_m2']]
    if any(not math.isfinite(value) or value < 0 for value in nonnegative):
        raise ValueError('Friction, proxy mass, clearance, lag and armature must be nonnegative')
    if VEHICLE.get('friction_cone', 'pyramidal') not in ('pyramidal', 'elliptic'):
        raise ValueError('friction_cone must be pyramidal or elliptic')
    if not 0 <= MOTOR.get('dead_zone', 0.) < 1:
        raise ValueError('Dead zone must be in [0, 1)')
    if len(VEHICLE['chassis_half_size_m_assumed']) != 3 or any(
            not math.isfinite(value) or value <= 0 for value in VEHICLE['chassis_half_size_m_assumed']):
        raise ValueError('Chassis half sizes must be three positive values')
    position = CAMERA['position_body_m']
    if len(position) != 3 or any(not math.isfinite(value) for value in position):
        raise ValueError('Camera position must have three finite coordinates')
    if (not math.isfinite(CAMERA['pitch_down_deg'])
            or not math.isfinite(CAMERA['track_art_height_m'])
            or VEHICLE['wheel_radius_m']+position[2] <= CAMERA['track_art_height_m']):
        raise ValueError('Invalid camera angle or height')
    lens = CAMERA['lens']
    if (len(lens['sensor_mode_px']) != 2 or not all(math.isfinite(lens[k]) and lens[k] > 0
                                                     for k in ('focal_length_mm', 'pixel_pitch_um'))
            or not math.isfinite(lens['k1'])):
        raise ValueError('Invalid camera lens parameters')
    for key in ('width_px', 'height_px'):
        if not isinstance(CAMERA[key], int) or CAMERA[key] <= 0:
            raise ValueError('Camera resolution must use positive integers')
    if VEHICLE['total_mass_kg'] <= 4*VEHICLE['wheel_mass_kg_assumed']+VEHICLE['camera_proxy_mass_kg_assumed']:
        raise ValueError('Total mass must exceed allocated wheel and camera mass')
    if ULTRASONIC is not None:
        validate_ultrasonic(ULTRASONIC)


def validate_ultrasonic(config):
    position = config['position_body_m_assumed']
    if len(position) != 3 or any(not math.isfinite(value) for value in position):
        raise ValueError('Ultrasonic position must have three finite coordinates')
    positive = ['min_range_m', 'max_range_m', 'beam_half_angle_deg_assumed', 'max_incidence_deg_assumed',
                'car_speed_of_sound_cm_per_us', 'trigger_pulse_us', 'no_echo_pulse_us_assumed',
                'echo_timeout_us']
    if any(not math.isfinite(config[key]) or config[key] <= 0 for key in positive):
        raise ValueError('Ultrasonic ranges, angles, speed and pulse times must be positive')
    if not config['min_range_m'] < config['max_range_m']:
        raise ValueError('Ultrasonic min range must be below max range')
    if not (config['beam_half_angle_deg_assumed'] < 90 and config['max_incidence_deg_assumed'] <= 90):
        raise ValueError('Ultrasonic angles must be below 90 degrees')
    for key in ('transducer_spacing_m_assumed', 'pulse_jitter_us_assumed', 'echo_start_delay_us_assumed'):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    if not math.isfinite(config['air_temperature_c']) or not -40 <= config['air_temperature_c'] <= 60:
        raise ValueError('Air temperature must be within -40..60 C')



validate_parameters()
# Static flat-ground calibration. Spawn clearance disappears after settling.
CAMERA_PROJECTION_HEIGHT = (VEHICLE['wheel_radius_m']+CAMERA['position_body_m'][2]
                            -CAMERA['track_art_height_m'])
