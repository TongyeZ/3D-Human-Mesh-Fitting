"""Experimental 3D transition rules for camera-upright, single-person sequences."""
import numpy as np

TRANSITIONS = ('sitting up', 'reclining', 'rolling over')


def transition(orientations):
    """Compare sustained poses over the last 30 or 60 consecutive frames.

    Each sample contains the torso's up component, trunk/thigh alignment,
    thigh slope and the up components of the lateral and forward body axes.
    All measurements are dimensionless. Never interpret a pose as a bed location.
    """
    if len(orientations) < 30:
        return None
    values = np.asarray(orientations)
    end = np.median(values[-6:], axis=0)
    for length in (30, 60):
        if len(values) < length:
            break
        section = values[-length:]
        start = np.median(section[:6], axis=0)
        # A long extended body near horizontal versus a seated, flexed hip.
        def horizontal(p):
            return abs(p[0]) < 0.35 and p[1] > 0.45 and abs(p[2]) < 0.75

        def seated(p):
            return p[0] > 0.72 and p[1] < 0.40 and abs(p[2]) < 0.75

        if horizontal(start) and seated(end):
            return 'sitting up'
        if seated(start) and horizontal(end):
            return 'reclining'
        # Body roll changes the direction of gravity in the shoulder plane.
        # Reject large one-frame flips, common with left/right fitting errors.
        if np.max(abs(section[:, 0])) < 0.45 and np.min(section[:, 1]) > 0.2:
            angle = np.unwrap(np.arctan2(section[:, 3], section[:, 4]))
            change = abs(np.median(angle[-6:]) - np.median(angle[:6]))
            if change >= np.pi / 3 and np.max(abs(np.diff(angle))) < np.pi / 4:
                return 'rolling over'
    return None
