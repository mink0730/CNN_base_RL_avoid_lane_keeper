"""Fit and check the vehicle dynamics against measured drives of the real car.

Replays six open-loop drives (fixed PWM for a fixed time) with the simulator's MJCF and motor
model and compares travelled distance / turned angle.

    python -m tools.calibrate_dynamics          # compare configs/vehicle.json with the measurements
    python -m tools.calibrate_dynamics --fit    # repeat the fit (needs scipy)
"""
import argparse
import csv
import json
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np

from simulator.motor_model import MotorModel
from simulator.scene import DT, scene

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / 'configs/vehicle.pre_calibration.json'
OUT = ROOT / 'runs/calibration'
# PWM L, PWM R, command duration (s), observed net displacement (m) or signed yaw (deg).
CASES = [(50, 50, 3., .55), (70, 70, 3., .88), (100, 100, 2., .88),
         (80, 60, 2., -13.), (90, 50, 2., -70.), (70, 30, 7.74, -360.)]
TRUTH = np.array([case[3] for case in CASES])
SETTLE = round(1 / DT)
# Order: torque coefficient, joint damping, common wheel/floor sliding friction.
LOW = np.array([.035, .0012, .05])
HIGH = np.array([.25, .008, .95])


def coefficients(config):
    return np.array([config['motor']['torque_coefficient_nm'],
                     config['motor']['damping_nm_s_rad'],
                     config['vehicle']['ground_friction']])


def signed_turn(quaternions):
    w, x, y, z = quaternions.T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return np.rad2deg(yaw[-1]-yaw[0])


class Replay:
    def __init__(self, cone=None):
        baseline = json.loads(BACKUP.read_text())
        torque, damping, friction = coefficients(baseline)
        # cone=None follows configs/vehicle.json.
        self.model = mujoco.MjModel.from_xml_string(
            scene(friction, damping) if cone is None else scene(friction, damping, cone))
        self.data = mujoco.MjData(self.model)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.start = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, self.start, spec)
        self.wheels = [self.model.joint('j_'+wheel).dofadr[0] for wheel in ('fl','fr','rl','rr')]
        self.contact = np.isin(self.model.geom_type, [mujoco.mjtGeom.mjGEOM_PLANE,
                                                      mujoco.mjtGeom.mjGEOM_CYLINDER])
        self.commands = []
        for left, right, duration, _ in CASES:
            # Cache activation at unit torque. MotorModel is linear in its output coefficient.
            motor = MotorModel(torque=1., response_time=baseline['motor']['response_time_s'], dead_zone=0.)
            pwm = np.array([left, right, left, right]) / 255.
            activation = [motor.update(pwm, DT) for _ in range(round(duration / DT))]
            self.commands.append(np.vstack((np.zeros((SETTLE,4)), activation)))

    def measure(self, params):
        torque, damping, friction = params[:3]
        dead_zone = params[3] if len(params) == 4 else 0.
        self.model.dof_damping[self.wheels] = damping
        self.model.geom_friction[self.contact, 0] = friction
        values = []
        for (left,right,_,_), command in zip(CASES, self.commands):
            if dead_zone:
                pwm = np.array([left,right,left,right])/255
                command = command*np.maximum(pwm-dead_zone,0)/(1-dead_zone)/pwm
            states, _ = rollout.rollout(self.model, self.data, self.start, command * torque)
            # FULLPHYSICS is time, qpos, qvel, ...; free joint starts at qpos[0].
            driven = states[0, SETTLE-1:]
            if not np.all(np.isfinite(driven)) or np.any(np.diff(driven[:,0]) <= 0):
                raise RuntimeError('MuJoCo trajectory diverged')
            if left == right:
                values.append(np.linalg.norm(driven[-1,1:3]-driven[0,1:3]))
            else:
                values.append(signed_turn(driven[:,4:8]))
        return np.array(values)


def residual(values):
    return (values-TRUTH) / np.abs(TRUTH)


def fit(replay, original):
    from scipy.optimize import minimize
    from scipy.stats import qmc

    # Dimensionless coordinates and a small shrinkage term limit drift on six observations.
    samples, predictions = [], []
    def evaluate(log_params):
        params = np.exp(log_params)
        values = replay.measure(params)
        samples.append(params)
        predictions.append(values)
        return np.mean(residual(values)**2) + .002*np.mean(np.log(params/original)**2)

    candidates = [original, [original[0], .002361, original[2]]]
    grid = qmc.LatinHypercube(d=3, seed=42).random(128)
    candidates.extend(np.exp(qmc.scale(grid, np.log(LOW), np.log(HIGH))))
    scores = [evaluate(np.log(p)) for p in candidates]
    # Contact dynamics are not smooth. Refine two distinct promising starts.
    for index in np.argsort(scores)[:2]:
        minimize(evaluate, np.log(candidates[index]), method='Nelder-Mead',
                 bounds=list(zip(np.log(LOW),np.log(HIGH))),
                 options=dict(maxfev=130, xatol=.002, fatol=1e-5))
    params = np.asarray(samples)
    predicted = np.asarray(predictions)
    penalties = .002*np.mean(np.log(params/original)**2, axis=1)
    squared = residual(predicted)**2
    best = np.argmin(squared.mean(axis=1)+penalties)
    # Screening-grid leave-one-out: independent of the all-data local refinement.
    held_out = []
    for i in range(len(CASES)):
        losses = np.delete(squared[:len(candidates)], i, axis=1).mean(axis=1)
        idx = np.argmin(losses+penalties[:len(candidates)])
        held_out.append(predicted[idx,i])
    return params[best], held_out, len(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--fit', action='store_true', help='repeat bounded optimization')
    args = parser.parse_args()
    baseline = json.loads(BACKUP.read_text())
    original = coefficients(baseline)
    replay = Replay()
    before = replay.measure(original)
    candidate = replay.measure([original[0], .002361, original[2]])
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fit:
        params, held_out, count = fit(replay, original)
        summary = dict(parameters=params.tolist(), grid_loo_predictions=held_out,
                       objective_evaluations=count, mujoco=mujoco.mj_versionString())
        (OUT/'fit.json').write_text(json.dumps(summary, indent=2)+'\n')
    else:
        current = json.loads((ROOT/'configs/vehicle.json').read_text())
        params = np.r_[coefficients(current), current['motor'].get('dead_zone', 0.)]
    after = replay.measure(params)
    with (OUT/'comparison.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['left_pwm','right_pwm','seconds','unit','measured','before','damping_candidate','after',
                         'before_minus_measured','after_minus_measured','before_error_pct','after_error_pct'])
        for i,(left,right,seconds,truth) in enumerate(CASES):
            writer.writerow([left,right,seconds,'m' if left==right else 'deg',truth,before[i],candidate[i],after[i],
                             before[i]-truth,after[i]-truth,100*residual(before)[i],100*residual(after)[i]])
    print('     PWM       measured     before      after    relative error (before -> after)')
    for i,(left,right,_,truth) in enumerate(CASES):
        print(f'{left:3}/{right:<3} {truth:13.3f} {before[i]:10.3f} {after[i]:10.3f} {100*residual(before)[i]:9.1f}% -> {100*residual(after)[i]:6.1f}%')
    print('parameters:', params, 'relative RMS:', np.sqrt(np.mean(residual(after)**2)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax, subset, title in zip(axes[:2],[slice(0,3),slice(3,6)],['Travel (m)','Right turn (deg)']):
        x = np.arange(3)
        for j,(name,v) in enumerate([('Measured',TRUTH),('Before',before),('After',after)]):
            ax.bar(x+(j-1)*.24, v[subset]*(1 if subset.start==0 else -1), .24, label=name)
        ax.set_xticks(x,[f'{l}/{r}' for l,r,_,_ in CASES[subset]])
        ax.set(xlabel='Left/right PWM',title=title)
    axes[0].legend()
    x = np.arange(6)
    for offset, name, v in [(-.18,'Before',before),(.18,'After',after)]:
        axes[2].bar(x+offset, np.abs(residual(v))*100,.36,label=name)
    axes[2].set_xticks(x,[f'{l}/{r}' for l,r,_,_ in CASES],rotation=45)
    axes[2].set(title='Absolute relative error (%)',xlabel='Left/right PWM')
    axes[2].legend()
    fig.savefig(OUT/'comparison.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
