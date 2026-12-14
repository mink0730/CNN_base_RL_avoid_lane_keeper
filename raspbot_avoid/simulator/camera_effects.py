"""Assumed illumination/white-balance drift and approximate sensor noise.

Input and output are RGB uint8. This is an image-space disturbance model.
The virtual illumination cycle runs on simulation time, including while parked.
"""
import math
import numpy as np
from simulator.camera_noise import CameraNoise


class CameraEffects:
    def __init__(self, enabled=True, strength=1.2, period=12.0, light_level=None,
                 noise_strength=1.3, noise_seed=None):
        if not math.isfinite(strength) or not 0 <= strength <= 2:
            raise ValueError('color strength must be between 0 and 2')
        if not math.isfinite(period) or period <= 0:
            raise ValueError('light period must be positive')
        if light_level is not None and (not math.isfinite(light_level) or not 0 <= light_level <= 1):
            raise ValueError('light level must be between 0 and 1')
        self.enabled = enabled
        self.strength = strength
        self.period = period
        self.fixed_light = light_level
        self.noise = CameraNoise(noise_strength, noise_seed)

    def color_level(self, sim_time):
        """Signed color level. Warm occupies 70% of each cycle, cool 30%."""
        if self.fixed_light is not None:
            return 2*self.fixed_light-1
        # Start on the 80% warm plateau, away from a transition.
        phase = (sim_time/self.period+.14)%1.0
        if phase < .7:
            progress = phase/.7
            edge = min(progress,1-progress)/.08
            edge = min(1.0,max(0.0,edge))
            envelope = edge*edge*(3-2*edge)
            peak = math.exp(-((progress-.5)/.065)**2)
            return envelope*(.8+.2*peak)
        progress = (phase-.7)/.3
        return -math.sin(math.pi*progress)**2

    def apply(self, rgb, sim_time):
        if not self.enabled:
            return rgb.copy()
        level = self.color_level(sim_time)
        if self.strength == 0:
            return self.noise.apply(rgb, light_level=(level+1)/2)
        cast = self.strength*level
        warm, cool = max(cast,0), max(-cast,0)
        # Warm white markings turn pink. Lift dark pixels toward red-brown.
        # The cool endpoint retains the preceding blue/purple transform.
        gain = np.array([1+.25*warm-.24*cool,
                         1-.26*warm-.12*cool,
                         1-.32*warm+.36*cool],dtype=np.float32)
        lift = np.array([.22*warm+.008*cool,
                         .060*warm+.004*cool,
                         .045*warm+.040*cool],dtype=np.float32)
        exposure = 1-.20*cool
        image = rgb.astype(np.float32)/255
        image = image*gain*exposure+lift
        # Keep the original color-only quantization for comparison runs.
        image = np.clip(image*255,0,255).astype(np.uint8)
        return self.noise.apply(image, light_level=(level+1)/2)
