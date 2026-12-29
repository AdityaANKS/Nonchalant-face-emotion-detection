"""Quality gates and local, explicitly supervised nearest-neighbour recall."""
from math import dist, isfinite
from time import time

from nonchalant_affect import private_store


def guidance(step, frame_width, brightness):
    face = step.face_obs
    if face.tracked_faces_count > 1:
        return "Multiple faces", "Keep only yourself in view."
    if brightness < 35:
        return "Low light", "Add soft light in front of you."
    if not face.detected:
        return "No face", "Center your face in the preview."
    if face.bbox_xywh and face.bbox_xywh[2] < frame_width * 0.14:
        return "Too far", "Move closer to the camera."
    if step.roi.occluded:
        return "Obstructed", "Uncover your cheeks and forehead."
    if step.roi.glare_detected or brightness > 230:
        return "Glare", "Move the light or tilt the camera."
    if step.face_dynamics.head_motion > 0.075 or step.face_dynamics.expression_activity >= 0.45:
        return "Movement", "Pulse paused during motion. Facial tracking continues."
    if step.pulse is None:
        return "Sampling", "Building the pulse signal in the background."
    if not step.pulse.liveness_ok:
        return "Interference", "Try steady lighting away from a bright screen."
    if (not step.hrv or not step.hrv.is_valid or step.estimate.rppg_stale
            or step.estimate.hr_bpm is None):
        return "Weak pulse", "Pulse unavailable. Facial tracking continues."
    return "Good", "Signal is usable. These are estimates."


def features(step):
    e = step.estimate
    return [e.arousal_score, e.valence_tendency / 2, e.cognitive_load_score,
            e.sleepiness_score, e.suppression_mismatch_index, e.vocal_tension_score]


class Feedback:
    """Compare observations to the user's own labels without altering the base model."""
    def __init__(self, path=None, days=30):
        self.path = path
        self.days = days
        self.rows = []
        if path and path.exists():
            self.rows = private_store.read(path)
            self.prune()

    def prune(self):
        cutoff = time() - self.days * 86400
        kept = [r for r in self.rows if r[0] >= cutoff]
        if len(kept) != len(self.rows):
            self.rows = kept
            self.save()

    def save(self):
        if self.path:
            if self.rows:
                private_store.write(self.path, self.rows)
            else:
                self.path.unlink(missing_ok=True)

    def add(self, label, vector):
        if not all(map(isfinite, vector)):
            raise ValueError("Invalid measurement")
        self.rows = (self.rows + [[time(), label, list(map(float, vector))]])[-500:]
        self.save()

    def undo(self):
        if self.rows:
            self.rows.pop()
            self.save()

    def recall(self, vector):
        nearest = sorted((dist(v, vector), label) for _, label, v in self.rows)[:3]
        if len(nearest) == 3 and nearest[-1][0] <= 0.3 and len({r[1] for r in nearest}) == 1:
            return nearest[0][1]
        return None
