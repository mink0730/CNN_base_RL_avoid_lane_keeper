"""O-6: ultrasonic conditions that are uncertain on the real car, drawn once per episode.

`SonarConditions()` is the nominal sensor (configs/vehicle.json 'ultrasonic', no outliers);
`apply(sonar, conditions)` sets every factor on a simulator.ultrasonic.Ultrasonic (nothing
accumulates between episodes). `sample(rng, ranges)` draws uniformly from the
'sonar_randomization' block of the config (each entry [low, high]); factors absent from the
block stay nominal.

Factors
  beam_half_angle_deg   beam cone half angle (datasheets: 15 deg, or 30 deg with <15 effective)
  max_incidence_deg     steepest surface angle that still echoes
  mount_x_m, mount_z_m  sensor position offset on the car (forward, up)
  mount_yaw_deg         + = beam turned left
  mount_pitch_deg       + = beam tilted down (toward the floor)
  pulse_jitter_us       std of the echo pulse timing error (QNX edge latency)
  air_temperature_c     real speed of sound; the car's formula keeps 0.0343 cm/us
  echo_start_delay_us   trigger -> echo start, shifts when a reading completes
  miss_probability      per reading: no echo although a surface would echo
  ghost_probability     per reading: an echo from nothing at a random distance
The sonar_cue rule (obstacle_course) uses the low beam end (10 deg) and the nominal mount.
"""
from dataclasses import dataclass, fields

from simulator.vehicle_parameters import ULTRASONIC

CONFIG_KEYS = dict(beam_half_angle_deg='beam_half_angle_deg_assumed', max_incidence_deg='max_incidence_deg_assumed',
                   pulse_jitter_us='pulse_jitter_us_assumed', air_temperature_c='air_temperature_c',
                   echo_start_delay_us='echo_start_delay_us_assumed', miss_probability='miss_probability',
                   ghost_probability='ghost_probability')
MOUNT_KEYS = dict(mount_x_m='dx', mount_z_m='dz', mount_yaw_deg='yaw_deg', mount_pitch_deg='pitch_deg')


def _nominal(key):
    return float(ULTRASONIC.get(CONFIG_KEYS[key], 0.)) if ULTRASONIC else 0.


@dataclass(frozen=True)
class SonarConditions:
    beam_half_angle_deg: float = _nominal('beam_half_angle_deg')
    max_incidence_deg: float = _nominal('max_incidence_deg')
    mount_x_m: float = 0.
    mount_z_m: float = 0.
    mount_yaw_deg: float = 0.
    mount_pitch_deg: float = 0.
    pulse_jitter_us: float = _nominal('pulse_jitter_us')
    air_temperature_c: float = _nominal('air_temperature_c')
    echo_start_delay_us: float = _nominal('echo_start_delay_us')
    miss_probability: float = 0.
    ghost_probability: float = 0.


FACTORS = tuple(f.name for f in fields(SonarConditions))


def validate_ranges(ranges):
    for key, value in ranges.items():
        if key == 'enabled':
            continue
        if key not in FACTORS:
            raise ValueError(f'unknown sonar_randomization factor {key!r}')
        low, high = (float(v) for v in value)
        if not low <= high:
            raise ValueError(f'sonar_randomization.{key} must be [low, high] with low <= high')
        if key in ('miss_probability', 'ghost_probability') and not 0 <= low <= high <= 1:
            raise ValueError(f'sonar_randomization.{key} must lie in [0, 1]')
        if key in ('beam_half_angle_deg', 'max_incidence_deg') and not 0 < low <= high < 90:
            raise ValueError(f'sonar_randomization.{key} must lie in (0, 90)')
        if key in ('pulse_jitter_us', 'echo_start_delay_us') and low < 0:
            raise ValueError(f'sonar_randomization.{key} must be nonnegative')


def sample(rng, ranges):
    """One draw; factors in a fixed order so a seed always gives the same conditions."""
    values = {}
    for key in FACTORS:
        if key in ranges:
            values[key] = float(rng.uniform(*ranges[key]))
    return SonarConditions(**values)


def apply(sonar, conditions):
    sonar.configure(**{CONFIG_KEYS[k]: getattr(conditions, k) for k in CONFIG_KEYS})
    sonar.set_mount(**{v: getattr(conditions, k) for k, v in MOUNT_KEYS.items()})
    return conditions
