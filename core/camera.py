"""Custom free-fly camera (no raylib Camera logic is used for movement).

Mouse look is expressed as yaw around world +Y and pitch around the camera's
local right axis.  The forward vector is

    F = (sin(yaw)cos(pitch), sin(pitch), cos(yaw)cos(pitch))

so W/S translate along the *full* view direction, including the vertical
component.  A/D use the horizontal screen-right vector and Q/E use world +Y.
All translation is multiplied by dt; Shift scales the speed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from core.mathx import forward_from_angles, normalize, right_from_angles

WORLD_UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)
PITCH_LIMIT = math.radians(89.0)


@dataclass
class FlyCamera:
    position: np.ndarray = field(default_factory=lambda: np.array([0.0, 6.2, 15.6]))
    yaw: float = math.pi
    pitch: float = -0.24
    speed: float = 6.2
    boost_multiplier: float = 2.8
    sensitivity: float = 0.0024
    fov: float = 55.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64)
        self.yaw = float(self.yaw)
        self.pitch = float(self.pitch)

    @classmethod
    def looking_at(cls, position, target, **kwargs) -> "FlyCamera":
        pos = np.asarray(position, dtype=np.float64)
        direction = normalize(np.asarray(target, dtype=np.float64) - pos)
        yaw = math.atan2(direction[0], direction[2])
        pitch = math.atan2(direction[1], math.hypot(direction[0], direction[2]))
        return cls(position=pos, yaw=yaw, pitch=pitch, **kwargs)

    # ------------------------------------------------------------------ vectors
    @property
    def forward(self) -> np.ndarray:
        return forward_from_angles(self.yaw, self.pitch)

    @property
    def right(self) -> np.ndarray:
        return right_from_angles(self.yaw, self.pitch)

    @property
    def up(self) -> np.ndarray:
        return WORLD_UP.copy()

    def target(self, distance: float = 1.0) -> np.ndarray:
        return self.position + self.forward * distance

    # ------------------------------------------------------------------- input
    def apply_look(self, mouse_dx: float, mouse_dy: float) -> None:
        self.yaw -= float(mouse_dx) * self.sensitivity
        self.pitch -= float(mouse_dy) * self.sensitivity
        self.pitch = max(-PITCH_LIMIT, min(PITCH_LIMIT, self.pitch))
        # wrap yaw to keep the float small during long sessions
        self.yaw = ((self.yaw + math.pi) % math.tau) - math.pi

    def update(self, dt: float, forward_axis: float = 0.0, strafe_axis: float = 0.0,
               vertical_axis: float = 0.0, mouse_dx: float = 0.0,
               mouse_dy: float = 0.0, boost: bool = False) -> None:
        if dt <= 0.0:
            return
        self.apply_look(mouse_dx, mouse_dy)
        move = (self.forward * float(forward_axis)
                + self.right * float(strafe_axis)
                + WORLD_UP * float(vertical_axis))
        length = float(np.linalg.norm(move))
        if length > 1e-9:
            move /= length
        speed = self.speed * (self.boost_multiplier if boost else 1.0)
        self.position = self.position + move * speed * dt

    def reset(self) -> None:
        self.position = np.array([-7.0, 7.5, 17.0])
        self.yaw = 2.75
        self.pitch = -0.33
        self.fov = 48.0

    def state(self) -> dict:
        return {
            "position": self.position.copy(),
            "yaw": self.yaw,
            "pitch": self.pitch,
            "forward": self.forward,
        }
