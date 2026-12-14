"""Raspbot skid-steer testbed: scene XML, track geometry and the interactive/UDP simulator.

Physics stepping lives in raspbot_core.RaspbotSim so this CLI and the RL environment share it.
"""
import argparse, base64, csv, math, time
import cv2
from pathlib import Path
import numpy as np
import mujoco
from simulator.camera_effects import CameraEffects
from simulator.camera_model import WideLens
from simulator.vehicle_parameters import VEHICLE, CAMERA, MOTOR, ULTRASONIC
from simulator.raspbot_core import RaspbotSim, SETTLE_S
from simulator.guided_lap import GuidedLap
from simulator.obstacles import pool_assets, pool_xml

DT=.002; CONTROL_DT=.04
TRACK=VEHICLE["track_width_m"]; WHEELBASE=VEHICLE["wheelbase_m"]; RADIUS=VEHICLE["wheel_radius_m"]
CAMERA_WIDTH=CAMERA["width_px"]; CAMERA_HEIGHT=CAMERA["height_px"]

# Manual fit of the yellow loop in the 1448 x 1086 supplied diagram.
OUTER_SIZE = np.array([2.83, 1.74])  # white line center-to-center extents, m
WHITE_TO_YELLOW = .27
LANE_WIDTH = 2*WHITE_TO_YELLOW  # symmetric evaluation corridor around yellow
OUTER_CENTER_PX = np.array([(44+1402)/2, (47+930)/2])
ART_SCALE = OUTER_SIZE / np.array([1402-44, 930-47])
YELLOW_SCALE = (OUTER_SIZE-2*WHITE_TO_YELLOW) / np.array([1275-171, 796-183])

# Lower white transverse stripe is at approximately image x=566 px.
# Leave 3 cm ahead of the front of the chassis before the stripe's near edge.
START_X = (555-OUTER_CENTER_PX[0])*ART_SCALE[0] - .09 - .03
START_Y = -OUTER_SIZE[1]/2 + WHITE_TO_YELLOW/2

def track_points():
    pts = []
    corners = [(1095,616,90),(1095,363,0),(351,363,-90),(351,616,-180)]
    for i,(x,y,start) in enumerate(corners):
        angles=np.radians(np.linspace(start,start-90,115))
        arc=np.column_stack((x+180*np.cos(angles),y+180*np.sin(angles)))
        pts.extend(arc[:-1])
        next_center=np.array(corners[(i+1)%4][:2])
        line=next_center-[x,y]
        pts.extend(arc[-1]+t*line for t in np.linspace(0,1,math.ceil(np.linalg.norm(line)/2.5),endpoint=False))
    pts=(np.asarray(pts)-[723,489.5])*(YELLOW_SCALE*[1,-1])
    return np.roll(pts,-np.argmin(np.linalg.norm(pts-[0,-306.5*YELLOW_SCALE[1]],axis=1)),axis=0)

def ultrasonic_xml():
    """Massless, non-colliding HC-SR04 proxy: site 'ultrasonic' (x axis = beam axis) at the
    transducer face, two transducer cans and the PCB behind them. Mass, inertia and contacts of
    the car are unchanged, so calibrated dynamics stay valid."""
    if ULTRASONIC is None:
        return ''
    x,y,z=ULTRASONIC['position_body_m_assumed']; half=ULTRASONIC['transducer_spacing_m_assumed']/2
    look='contype="0" conaffinity="0" mass="0"'
    cans=''.join(f'<geom name="ultrasonic_{side}" type="cylinder" size=".008 .006" pos="{x-.006} {y+sign*half} {z}" euler="0 90 0" {look} rgba=".75 .75 .78 1"/>'
                 for side,sign in (('tx',1),('rx',-1)))
    pcb=f'<geom name="ultrasonic_pcb" type="box" size=".0008 .0225 .01" pos="{x-.0128} {y} {z}" {look} rgba=".1 .3 .7 1"/>'
    return f'<site name="ultrasonic" pos="{x} {y} {z}" zaxis="1 0 0" size=".002"/>{cans}{pcb}'

def scene(friction=VEHICLE['ground_friction'],damping=MOTOR['damping_nm_s_rad'],
          cone=VEHICLE.get('friction_cone','pyramidal'),extra_worldbody='',obstacle_pool=True):
    """extra_worldbody: raw MJCF inserted into <worldbody>, e.g. fixed test geoms.

    obstacle_pool adds the parked obstacle slots (simulator/obstacles.py). Their far parking
    spot would inflate the model statistics (center, extent) that set the renderer's clip
    planes and shadow map, so the statistics are pinned to those of the pool-free scene:
    without active obstacles the camera image is identical to the pool-free scene."""
    if obstacle_pool:
        base=mujoco.MjModel.from_xml_string(scene(friction,damping,cone,extra_worldbody,False)).stat
        statistic=(f'<statistic center="{" ".join(repr(float(v)) for v in base.center)}" extent="{base.extent!r}" '
                   f'meansize="{base.meansize!r}" meanmass="{base.meanmass!r}" meaninertia="{base.meaninertia!r}"/>')
        pool=pool_xml(); pool_asset=pool_assets()
    else:
        statistic=pool=pool_asset=''
    # Torque is applied in MotorModel; unit-gear actuators receive N m directly.
    chassis_mass = (VEHICLE['total_mass_kg']-4*VEHICLE['wheel_mass_kg_assumed']
                    -VEHICLE['camera_proxy_mass_kg_assumed'])
    camera_x,camera_y,camera_z = CAMERA['position_body_m']
    pitch = math.radians(CAMERA['pitch_down_deg'])
    chassis_size = ' '.join(map(str,VEHICLE['chassis_half_size_m_assumed']))
    width,height=np.array([1448,1086])*ART_SCALE
    texture=Path(__file__).resolve().parents[1]/'assets/course.png'
    # Explicit UV coordinates align pixel top with world +y.
    art=f'''<asset><texture name="bright_background" type="skybox" builtin="gradient" rgb1=".82 .85 .90" rgb2=".94 .94 .92" width="256" height="1536"/><texture name="art" type="2d" file="{texture}"/>
      <material name="ink" texture="art" specular="0" emission=".65"/>
      <mesh name="sheet" vertex="0 0 0 {width} 0 0 {width} {height} 0 0 {height} 0"
        texcoord="0 1 1 1 1 0 0 0" face="0 1 2 0 2 3" inertia="shell"/>{pool_asset}</asset>'''
    marks=[f'<geom type="mesh" mesh="sheet" material="ink" pos="{-OUTER_CENTER_PX[0]*ART_SCALE[0]} {(OUTER_CENTER_PX[1]-1086)*ART_SCALE[1]} {CAMERA["track_art_height_m"]}" contype="0" conaffinity="0"/>']
    wheels=[]; motors=[]
    for name,x,y in [('fl',WHEELBASE/2,TRACK/2),('fr',WHEELBASE/2,-TRACK/2),('rl',-WHEELBASE/2,TRACK/2),('rr',-WHEELBASE/2,-TRACK/2)]:
        wheels.append(f'''<body name="{name}" pos="{x} {y} 0"><joint name="j_{name}" type="hinge" axis="0 1 0" damping="{damping}" armature="{MOTOR['armature_kg_m2']}"/><geom type="cylinder" size="{RADIUS} {VEHICLE['wheel_width_m']/2}" euler="90 0 0" mass="{VEHICLE['wheel_mass_kg_assumed']}" friction="{friction} .005 .0001" rgba=".12 .12 .12 1"/></body>''')
        motors.append(f'<motor name="m_{name}" joint="j_{name}" gear="1"/>')
    return f'''<mujoco model="raspbot_proxy"><compiler angle="degree"/><option timestep="{DT}" integrator="implicitfast" cone="{cone}"/>{statistic}<visual><global offwidth="1280" offheight="720"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>{art}<worldbody><light pos="2 0 4"/><geom type="plane" size="8 5 .1" rgba=".72 .72 .70 1" friction="{friction} .005 .0001"/>{''.join(marks)}{extra_worldbody}<body name="car" pos="{START_X} {START_Y} {RADIUS+VEHICLE['spawn_clearance_m']}"><freejoint/><camera name="front" pos="{camera_x} {camera_y} {camera_z}" xyaxes="0 -1 0 {math.sin(pitch)} 0 {math.cos(pitch)}" fovy="{WideLens.from_config(CAMERA).render_fovy}"/><geom type="box" pos="0 0 .025" size="{chassis_size}" mass="{chassis_mass}" rgba=".85 .63 .12 1"/><geom type="box" pos="{camera_x-.015} {camera_y} {camera_z-.020}" size=".012 .022 .015" mass="{VEHICLE['camera_proxy_mass_kg_assumed']}" rgba=".2 .3 .4 1"/>{ultrasonic_xml()}{''.join(wheels)}</body>{pool}</worldbody><actuator>{''.join(motors)}</actuator></mujoco>'''

def main():
    p = argparse.ArgumentParser(description='MuJoCo vehicle and camera simulation; no image perception or driving policy.')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--seconds', type=float, default=100)
    p.add_argument('--friction', type=float, default=VEHICLE['ground_friction'])
    p.add_argument('--torque', type=float, default=MOTOR['torque_coefficient_nm'])
    p.add_argument('--damping', type=float, default=MOTOR['damping_nm_s_rad'])
    p.add_argument('--lag', type=float, default=MOTOR['response_time_s'])
    p.add_argument('--left-scale', type=float, default=1)
    p.add_argument('--right-scale', type=float, default=1)
    p.add_argument('--left', type=float, help='Constant left normalized PWM (-1..1); requires --right')
    p.add_argument('--right', type=float, help='Constant right normalized PWM (-1..1); requires --left')
    p.add_argument('--output', default='run.csv')
    p.add_argument('--camera', action='store_true', help='Show the simulated front camera')
    p.add_argument('--camera-image', help='Save the final simulated RGB frame as PNG')
    p.add_argument('--camera-lap', action='store_true', help='Move prescribed poses for camera simulation; bypass motor physics')
    p.add_argument('--camera-lap-speed', type=float, default=.20)
    p.add_argument('--port', type=int, default=8766, help='Local camera/PWM UDP port (used without constant PWM or camera lap)')
    p.add_argument('--camera-effects', choices=['on','off'], default='on')
    p.add_argument('--camera-noise', choices=['on','off'], default='on')
    p.add_argument('--noise-strength', type=float, default=1.3)
    p.add_argument('--noise-seed', type=int)
    p.add_argument('--color-strength', type=float, default=1.2)
    p.add_argument('--light-period', type=float, default=12.)
    p.add_argument('--light-level', type=float)
    args = p.parse_args()
    if args.camera and args.headless:
        p.error('--camera requires GUI mode; use --camera-image with --headless')
    if (args.left is None) != (args.right is None):
        p.error('--left and --right must be supplied together')
    if args.camera_lap and args.left is not None:
        p.error('--camera-lap cannot be combined with constant PWM')
    for name, value in [('seconds',args.seconds),('camera-lap-speed',args.camera_lap_speed)]:
        if not math.isfinite(value) or value <= 0:
            p.error(f'{name} must be finite and positive')
    for name, value in [('friction',args.friction),('damping',args.damping),
                        ('left-scale',args.left_scale),('right-scale',args.right_scale)]:
        if not math.isfinite(value) or value < 0:
            p.error(f'{name} must be finite and nonnegative')
    if args.left is not None and any(not math.isfinite(v) or not -1 <= v <= 1 for v in (args.left,args.right)):
        p.error('constant PWM must be in -1..1')
    if not 1 <= args.port <= 65535:
        p.error('port must be in 1..65535')
    try:
        core = RaspbotSim(friction=args.friction, damping=args.damping, torque=args.torque,
                          response_time=args.lag, left_scale=args.left_scale, right_scale=args.right_scale)
        effects = CameraEffects(args.camera_effects == 'on', args.color_strength,
                                args.light_period, args.light_level,
                                noise_strength=args.noise_strength, noise_seed=args.noise_seed)
        if args.camera_noise == 'off':
            effects.noise.strength = 0
    except ValueError as error:
        p.error(str(error))
    path = track_points()
    guided = GuidedLap(path, WHITE_TO_YELLOW/2, np.array([START_X,START_Y]), args.camera_lap_speed) if args.camera_lap else None
    if guided:
        path = guided.path
    # Driven runs start like the real car: stopped and settled for 1 s before the first command.
    core.reset(settle_s=0 if guided else SETTLE_S)
    model, data, car = core.model, core.data, core.car
    if guided:
        guided.apply(model,data,0,RADIUS,TRACK)
    mujoco.mj_forward(model,data)
    segments = np.roll(path,-1,axis=0)-path
    lengths = np.linalg.norm(segments,axis=1)
    stations = np.r_[0,np.cumsum(lengths)]
    lap = stations[-1]
    previous = None
    progress = 0.
    rows = []
    frame = None
    next_capture = 0.
    velocity = np.zeros(6)
    link = None
    done = False
    outcome = 'timeout'
    try:
        if not guided and args.left is None:
            from simulator.control_link import ControlLink
            link = ControlLink(args.port)
            print('Camera/PWM simulation endpoint on localhost port',args.port,flush=True)
        if guided:
            print('Prescribed camera lap; no image processing or motor feedback',flush=True)

        def step():
            nonlocal frame,next_capture,previous,progress,done,outcome
            if guided:
                guided.apply(model,data,data.time,RADIUS,TRACK)
            if data.time+1e-8 >= next_capture:
                mujoco.mj_forward(model,data)
                xy = data.xpos[car,:2].copy()
                rotation = data.xmat[car].reshape(3,3)
                yaw = math.atan2(rotation[1,0],rotation[0,0])
                mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,car,velocity,0)
                frame = effects.apply(core.render(CAMERA_WIDTH,CAMERA_HEIGHT),data.time)
                captured = time.monotonic()
                left = right = 0.
                if link is not None:
                    ok,jpeg = cv2.imencode('.jpg',frame[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,65])
                    if not ok:
                        raise RuntimeError('Could not encode camera frame')
                    left,right = link.update({},extra=dict(type='camera',timestamp=captured,
                        image_jpeg=base64.b64encode(jpeg).decode('ascii')),timestamp=captured)
                elif not guided:
                    left,right = args.left,args.right
                core.set_command(left,right)
                # Ground truth from the scene, never from camera image processing.
                fraction = np.clip(np.sum((xy-path)*segments,axis=1)/lengths**2,0,1)
                distances = np.linalg.norm(xy-path-fraction[:,None]*segments,axis=1)
                index = int(np.argmin(distances))
                station = stations[index]+fraction[index]*lengths[index]
                if previous is not None:
                    progress += (station-previous+lap/2)%lap-lap/2
                previous = station
                if guided:
                    progress = min(guided.length,guided.speed*data.time)
                rows.append([data.time,*xy,distances[index],left,right,yaw,
                             velocity[2],np.linalg.norm(velocity[3:5]),progress])
                next_capture += CONTROL_DT
                if guided and data.time >= guided.duration:
                    done = True
                    outcome = 'completed'
            if guided:
                data.time += DT
            else:
                core.step()

        if args.headless:
            while data.time < args.seconds and not done:
                step()
                if link is not None:
                    time.sleep(DT)
        else:
            import mujoco.viewer as viewer
            if args.camera:
                cv2.namedWindow('Raspbot front camera',cv2.WINDOW_NORMAL)
            with viewer.launch_passive(model,data) as view:
                view.cam.lookat[:] = [0,0,0]
                view.cam.distance = 3.6
                view.cam.elevation = -90
                view.cam.azimuth = 90
                while view.is_running() and data.time < args.seconds and not done:
                    started = time.monotonic()
                    for _ in range(10):
                        if done or data.time >= args.seconds:
                            break
                        step()
                    view.sync()
                    if args.camera and frame is not None:
                        cv2.imshow('Raspbot front camera',frame[:,:,::-1])
                        key = cv2.waitKey(1)&0xff
                        if key in (27,ord('q')) or cv2.getWindowProperty('Raspbot front camera',cv2.WND_PROP_VISIBLE)<1:
                            break
                    time.sleep(max(0.,10*DT-(time.monotonic()-started)))
        if args.camera_image:
            image_path = Path(args.camera_image)
            image_path.parent.mkdir(parents=True,exist_ok=True)
            if frame is None:
                frame = effects.apply(core.render(CAMERA_WIDTH,CAMERA_HEIGHT),data.time)
            if not cv2.imwrite(str(image_path),frame[:,:,::-1]):
                raise RuntimeError('Could not save camera image')
    finally:
        data.ctrl[:] = 0
        if link is not None:
            link.close()
        core.close()
        if args.camera:
            cv2.destroyAllWindows()
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with open(args.output,'w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sim_time_s','x_gt_m','y_gt_m','cte_gt_m','left_cmd','right_cmd',
                         'yaw_gt_rad','yaw_rate_gt_rad_s','speed_gt_m_s','progress_gt_m'])
        writer.writerows(rows)
    print(outcome,'progress [m]:',progress,'samples:',len(rows),'log:',args.output)


if __name__ == '__main__':
    main()
