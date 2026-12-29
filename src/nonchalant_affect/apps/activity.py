"""Observable actions from this frame, independent of calibration and pulse quality."""


def actions(step):
    if not step or not step.face_obs.detected or step.face_obs.tracked_faces_count != 1:
        return ()
    face = step.face_dynamics
    raw = step.face_obs.blendshapes or {}
    au = face.aus
    def score(name, *keys):
        return max([au.get(name, 0)] + [raw.get(k, 0) for k in keys])

    found = []
    smile = score("AU12", "mouthSmileLeft", "mouthSmileRight")
    if smile >= .22:
        found.append("Smiling" if smile >= .5 else "Slight smile")
    elif step.is_calibrated and smile >= .10 and step.estimate.top_au_zscores.get("AU12", 0) >= 2:
        found.append("Slight smile")
    elif score("AU15", "mouthFrownLeft", "mouthFrownRight") >= .25:
        found.append("Frowning")
    if face.yawn_active:
        found.append("Yawning")
    elif face.tongue_activity >= .55:
        found.append("Tongue visible")
    elif step.vocal and step.vocal.is_self_speech:
        found.append("Speaking")
    elif score("AU26", "jawOpen") >= .28:
        found.append("Mouth open")
    elif raw.get("mouthPucker", 0) >= .45:
        found.append("Lips puckered")
    elif score("AU24", "mouthPressLeft", "mouthPressRight") >= .35:
        found.append("Lips pressed")
    left = max(face.blink_left, raw.get("eyeBlinkLeft", 0))
    right = max(face.blink_right, raw.get("eyeBlinkRight", 0))
    if max(left, right) > .65 and min(left, right) < .25:
        found.append("One eye closed")
    elif face.blink_active or min(left, right) > .55:
        found.append("Eyes closed" if face.eyes_closed_duration_s >= .45 else "Blinking")
    elif score("AU5", "eyeWideLeft", "eyeWideRight") >= .35:
        found.append("Eyes widened")
    elif score("AU7", "eyeSquintLeft", "eyeSquintRight") >= .5:
        found.append("Squinting")
    if max(score("AU1", "browInnerUp"), score("AU2", "browOuterUpLeft", "browOuterUpRight")) >= .4:
        found.append("Brows raised")
    elif score("AU4", "browDownLeft", "browDownRight") >= .38:
        found.append("Brows furrowed")
    if max(raw.get("cheekPuff", 0), face.cheek_puff) > .45:
        found.append("Cheeks puffed")
    if score("AU9", "noseSneerLeft", "noseSneerRight") > .45:
        found.append("Nose wrinkled")
    if abs(step.face_obs.roll_deg) >= 14:
        found.append("Head tilted")
    if face.head_motion > .075:
        found.append("Head moving")
    if face.gaze_aversion_score > .55:
        found.append("Gaze shifted")
    return tuple(found)


def headline(step):
    if step is None:
        return "Multiple faces • analysis paused"
    if not step.face_obs.detected:
        return "No face in view"
    if step.face_obs.tracked_faces_count > 1:
        return "Multiple faces"
    current = actions(step)
    if current:
        return "  ·  ".join(current[:3])
    if step.roi.occluded:
        return "Partial face view"
    if not step.face_obs.blendshapes and step.face_obs.landmarks_xy is None:
        return "Face detected • limited tracking"
    return "No pronounced movement"
