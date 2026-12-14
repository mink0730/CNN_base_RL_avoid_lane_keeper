"""O-6: HC-SR04 outlier rates from real-car logs, to set sonar_randomization.miss_probability /
ghost_probability (configs/avoid_env.json) from measurements instead of assumptions.

Measuring on the car (QNX), our car standing still, another model car as the obstacle:
    for i in $(seq 300); do ./ultrasonic_min 2>&1; done > d050_rear.txt
one file per placement, named d<distance cm>[_a<yaw deg>]_<front|rear>.txt: the distance from
our sonar face to the nearest face of the other car, its yaw relative to ours (0 = straight
ahead, same heading) and which end faces us. Suggested set: 30, 50, 80, 100 cm x rear/front x
yaw 0/20. Each line is "Distance: <cm> cm" or "echo edge timeout..." (stderr, hence 2>&1).

Each reading is classified against the true distance d (tolerance max(3 cm, 8 % of d)):
  ok       |reading - d| <= tolerance
  timeout  no echo edge (the program's timeout)
  no_echo  reading >= 400 cm (the module's no-echo pulse; out of range)
  far      d + tolerance < reading < 400 cm: the obstacle was missed, something behind answered
  near     reading < d - tolerance: a phantom nearer than the obstacle (a ghost)
miss = timeout + no_echo + far; ghost = near. Long ghosts (the simulator's 100-400 cm half)
cannot be told apart from 'far' misses on the car; both make the policy lose the obstacle.

--simulate repeats every placement in the simulator (model car, scale 1, nominal sensor, no
injected outliers), so the misses the geometry already explains (sound lost between the
wheels, grazing faces) can be subtracted: the injected sensor-only miss rate is about
real miss - simulated miss.

    python -m tools.sonar_outlier_stats logs/*.txt [--simulate] [--json out.json]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

NAME = re.compile(r'd(?P<d>\d+(?:\.\d+)?)(?:_a(?P<a>-?\d+(?:\.\d+)?))?_(?P<end>front|rear)', re.I)
READING = re.compile(r'Distance:\s*(?P<cm>-?\d+(?:\.\d+)?)\s*cm')
NO_ECHO_CM = 400.
KINDS = ('ok', 'timeout', 'no_echo', 'far', 'near')


def placement(path):
    m = NAME.search(Path(path).stem)
    if m is None:
        raise ValueError(f'{path}: name must look like d050_rear.txt or d080_a20_front.txt')
    return float(m['d']), float(m['a'] or 0.), m['end'].lower()


def parse(text):
    """Readings in cm; None = echo edge timeout."""
    out = []
    for line in text.splitlines():
        if 'timeout' in line:
            out.append(None)
        elif (m := READING.search(line)):
            out.append(float(m['cm']))
    return out


def classify(reading, true_cm):
    tol = max(3., .08*true_cm)
    if reading is None:
        return 'timeout'
    if reading >= NO_ECHO_CM:
        return 'no_echo'
    if reading > true_cm+tol:
        return 'far'
    if reading < true_cm-tol:
        return 'near'
    return 'ok'


def stats(readings, true_cm):
    counts = {k: 0 for k in KINDS}
    ok = []
    for r in readings:
        kind = classify(r, true_cm)
        counts[kind] += 1
        if kind == 'ok':
            ok.append(r-true_cm)
    n = max(len(readings), 1)
    ok.sort()
    return dict(n=len(readings), **counts,
                miss=(counts['timeout']+counts['no_echo']+counts['far'])/n, ghost=counts['near']/n,
                bias_cm=ok[len(ok)//2] if ok else None,
                spread_cm=(ok[int(.9*(len(ok)-1))]-ok[int(.1*(len(ok)-1))]) if ok else None)


def simulate(true_cm, yaw_deg, end, count=300, seed=0):
    """Same placement in the simulator: a scale-1 model car whose nearest face is true_cm from
    the sonar face, nominal sensor (timing jitter only, no injected outliers)."""
    import numpy as np
    from rlenv.obstacle_course import car_extent, car_parts
    from simulator.obstacles import Look, Obstacle, ObstaclePool
    from simulator.raspbot_core import RaspbotSim
    from simulator.ultrasonic import Ultrasonic
    sim = RaspbotSim()
    try:
        pool = ObstaclePool(sim)
        sim.reset(settle_s=.3)
        parts = car_parts(np.random.default_rng(seed), 1., 0., lambda rng: ((.5, .5, .5, 1.), Look()))
        half = car_extent(parts)[0]/2
        sonar = Ultrasonic(sim, seed=seed)
        origin, rotation = sonar.pose()
        heading = math.atan2(rotation[1, 2], rotation[0, 2])
        yaw = heading+math.radians(yaw_deg)+(math.pi if end == 'front' else 0.)
        center = origin[:2]+(true_cm/100+half)*np.array([math.cos(heading), math.sin(heading)])
        pool.place([Obstacle('car', float(center[0]), float(center[1]), yaw, car_extent(parts), (.5, .5, .5, 1.),
                             parts=parts)])
        readings = [sonar.measure().distance_cm for _ in range(count)]
    finally:
        sim.close()
    return stats(readings, true_cm)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('logs', nargs='+')
    parser.add_argument('--simulate', action='store_true', help='repeat each placement in the simulator')
    parser.add_argument('--json', help='write the table here')
    args = parser.parse_args()
    rows = []
    for path in args.logs:
        true_cm, yaw, end = placement(path)
        real = stats(parse(Path(path).read_text(errors='replace')), true_cm)
        row = dict(file=Path(path).name, true_cm=true_cm, yaw_deg=yaw, end=end, real=real)
        if args.simulate:
            row['sim'] = simulate(true_cm, yaw, end)
        rows.append(row)
    head = f"{'file':28s} {'n':>4s} {'ok':>4s} {'tmo':>4s} {'noE':>4s} {'far':>4s} {'near':>4s}  {'miss':>6s} {'ghost':>6s} {'bias':>6s}"
    print(head+('  sim miss  sim ghost' if args.simulate else ''))
    total = dict(n=0, miss=0., ghost=0.)
    for row in rows:
        r = row['real']
        bias = f"{r['bias_cm']:6.1f}" if r['bias_cm'] is not None else '     -'
        line = (f"{row['file']:28s} {r['n']:4d} {r['ok']:4d} {r['timeout']:4d} {r['no_echo']:4d} {r['far']:4d} "
                f"{r['near']:4d}  {r['miss']:6.1%} {r['ghost']:6.1%} {bias}")
        if 'sim' in row:
            line += f"  {row['sim']['miss']:8.1%}  {row['sim']['ghost']:9.1%}"
        print(line)
        total['n'] += r['n']
        total['miss'] += r['miss']*r['n']
        total['ghost'] += r['ghost']*r['n']
    if total['n']:
        print(f"all placements: miss {total['miss']/total['n']:.1%}, ghost {total['ghost']/total['n']:.1%} "
              f"of {total['n']} readings")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
