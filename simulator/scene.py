"""MuJoCo scene of the Raspbot course: track art, skid-steer car, front camera and sonar.

`scene()` returns the MJCF string; physics stepping lives in raspbot_core.RaspbotSim.
"""
import math
from pathlib import Path

import mujoco
import numpy as np

from simulator.camera_model import WideLens
from simulator.obstacles import pool_assets, pool_xml
from simulator.vehicle_parameters import CAMERA, MOTOR, ULTRASONIC, VEHICLE

DT=.002
TRACK=VEHICLE["track_width_m"]; WHEELBASE=VEHICLE["wheelbase_m"]; RADIUS=VEHICLE["wheel_radius_m"]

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
