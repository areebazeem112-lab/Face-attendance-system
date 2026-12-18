"""
liveness.py - Head-turn challenge to make proxy attendance harder.

Idea: a printed photo or a phone screen showing ONE picture of a student cannot
turn its head on request. The student is asked, in random order, to look
straight and then turn their head left and right; each photo must show the
requested pose, and all photos must still be the same person.

This module has NO camera or model code - it only judges numbers - so it can be
tested without any model files.

LIMITS (say these in your report):
  * It stops a single printed photo or a single phone-screen photo.
  * It does NOT stop a person holding photos of the student taken at the
    required angles, or a recorded video played back in time with the
    challenge. The random order only makes that harder, not impossible.
  * It only proves a live-looking face turned its head, not who is behind the camera
    in a legal sense.
"""

import secrets
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

import config

CENTER = "center"
LEFT = "left"
RIGHT = "right"


def yaw_ratio(face: np.ndarray) -> float:
    """Head-turn estimate from a YuNet row.

    YuNet row: [x, y, w, h, right_eye(x,y), left_eye(x,y), nose(x,y), mouth_r(x,y), mouth_l(x,y), score]
    Returns (nose_x - eye_midpoint_x) / eye_distance: about 0 for a frontal face,
    positive when the nose moves toward the RIGHT side of the image.
    """
    right_eye_x, left_eye_x, nose_x = float(face[4]), float(face[6]), float(face[8])
    eye_distance = abs(left_eye_x - right_eye_x)
    if eye_distance < 1e-3:
        return 0.0
    midpoint = (right_eye_x + left_eye_x) / 2.0
    return (nose_x - midpoint) / eye_distance


def new_challenge() -> List[str]:
    """['center', 'left'|'right', the opposite direction] - direction chosen at random."""
    first = secrets.choice([LEFT, RIGHT])
    second = RIGHT if first == LEFT else LEFT
    return [CENTER, first, second]


def instruction(step: str) -> str:
    return {
        CENTER: "Look straight at the camera",
        LEFT: "Turn your head to YOUR LEFT",
        RIGHT: "Turn your head to YOUR RIGHT",
    }[step]


def pose_matches(step: str, yaw: float, flip: bool = False) -> bool:
    """Does this yaw satisfy the requested step?

    Convention for an unmirrored photo: turning to your own LEFT moves the nose
    toward the right of the image (positive yaw). `flip` reverses this for
    cameras that save a mirrored picture.
    """
    if step == CENTER:
        return abs(yaw) <= config.YAW_CENTER_MAX
    sign = 1.0 if step == LEFT else -1.0
    if flip:
        sign = -sign
    return sign * yaw >= config.YAW_TURN_THRESHOLD


def describe_pose(yaw: float) -> str:
    if abs(yaw) <= config.YAW_CENTER_MAX:
        return "straight"
    return "turned (toward image right)" if yaw > 0 else "turned (toward image left)"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom > 0 else 0.0


@dataclass
class LivenessResult:
    passed: bool
    reason: str = ""


def verify_sequence(steps: Sequence[str], yaws: Sequence[float], features: Sequence[np.ndarray],
                    flip: bool = False) -> LivenessResult:
    """Check every photo shows its requested pose and all photos are one person."""
    if not (len(steps) == len(yaws) == len(features)) or not steps:
        return LivenessResult(False, "Incomplete challenge.")
    for index, (step, yaw) in enumerate(zip(steps, yaws), start=1):
        if not pose_matches(step, yaw, flip):
            return LivenessResult(False, f"Photo {index} did not show the requested pose "
                                         f"({instruction(step)}); measured yaw {yaw:+.2f}.")
    for index, feature in enumerate(features[1:], start=2):
        similarity = _cosine(features[0], feature)
        if similarity < config.LIVENESS_SAME_PERSON_MIN:
            return LivenessResult(False, f"Photo {index} does not look like the same person as "
                                         f"photo 1 (similarity {similarity:.2f}).")
    return LivenessResult(True, "Liveness check passed.")
