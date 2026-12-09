"""Persistent face-embedding + resting baseline profiles (numeric JSON only, zero photos)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from nonchalant_affect.fusion.baseline import SubjectBaseline


def cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine distance ``1 - cos(a, b)`` in ``[0, 2]``."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if len(a) == 0 or len(a) != len(b):
        return 2.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 2.0
    sim = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(1.0 - sim)


@dataclass(slots=True)
class SubjectProfile:
    """Stored numeric embedding + calibrated SubjectBaseline for returning-user startup."""

    profile_id: str
    embedding: List[float]
    baseline: SubjectBaseline
    model_name: str = "GhostFaceNet"
    age_estimate: Optional[float] = None
    gender_label: Optional[str] = None
    updated_at: float = 0.0
    match_count: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "model_name": self.model_name,
            "embedding": [round(float(v), 6) for v in self.embedding],
            "baseline": self.baseline.to_dict(),
            "age_estimate": round(float(self.age_estimate), 2) if self.age_estimate is not None else None,
            "gender_label": self.gender_label,
            "updated_at": float(self.updated_at),
            "match_count": int(self.match_count),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SubjectProfile":
        return cls(
            profile_id=str(raw["profile_id"]),
            embedding=[float(v) for v in raw.get("embedding", [])],
            baseline=SubjectBaseline.from_dict(raw.get("baseline", {})),
            model_name=str(raw.get("model_name", "GhostFaceNet")),
            age_estimate=(float(raw["age_estimate"]) if raw.get("age_estimate") is not None else None),
            gender_label=raw.get("gender_label"),
            updated_at=float(raw.get("updated_at", 0.0)),
            match_count=int(raw.get("match_count", 1)),
        )


class SubjectProfileStore:
    """Manages L2-normalized embedding lookup and calibrated baseline auto-loading."""

    def __init__(self, store_path: str | Path = "data/subject_profiles.json") -> None:
        self.store_path = Path(store_path)
        self._profiles: Dict[str, SubjectProfile] = {}
        self.load()

    def load(self) -> None:
        """Load persisted JSON profiles if present."""
        if not self.store_path.exists():
            self._profiles = {}
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            loaded: Dict[str, SubjectProfile] = {}
            for item in raw.get("profiles", []):
                prof = SubjectProfile.from_dict(item)
                loaded[prof.profile_id] = prof
            self._profiles = loaded
        except Exception:
            self._profiles = {}

    def save(self) -> None:
        """Atomically persist numeric profiles to JSON (zero image data written)."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "profiles": [p.to_dict() for p in self._profiles.values()],
        }
        tmp = self.store_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.store_path)

    def list_profiles(self) -> List[SubjectProfile]:
        return list(self._profiles.values())

    def match(
        self,
        embedding: Sequence[float],
        threshold: float = 0.55,
        model_name: str | None = None,
    ) -> Tuple[Optional[SubjectProfile], Optional[float]]:
        """Find closest stored profile under cosine distance threshold."""
        best_prof: Optional[SubjectProfile] = None
        best_dist: Optional[float] = None
        for prof in self._profiles.values():
            if model_name is not None and prof.model_name != model_name:
                continue
            dist = cosine_distance(embedding, prof.embedding)
            if dist <= threshold and (best_dist is None or dist < best_dist):
                best_prof = prof
                best_dist = dist
        return best_prof, best_dist

    def upsert(
        self,
        embedding: Sequence[float],
        baseline: SubjectBaseline,
        profile_id: str | None = None,
        model_name: str = "GhostFaceNet",
        age_estimate: float | None = None,
        gender_label: str | None = None,
        threshold: float = 0.55,
    ) -> SubjectProfile:
        """Update matched profile (running EMA embedding + baseline) or create a new profile."""
        emb_arr = np.asarray(embedding, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(emb_arr))
        if norm > 1e-9:
            emb_arr = emb_arr / norm

        if profile_id is None:
            matched, _ = self.match(emb_arr.tolist(), threshold=threshold, model_name=model_name)
            if matched is not None:
                profile_id = matched.profile_id
            else:
                profile_id = f"subj_{len(self._profiles) + 1:02d}"

        existing = self._profiles.get(profile_id)
        if existing is not None and len(existing.embedding) == len(emb_arr):
            prev = np.asarray(existing.embedding, dtype=np.float64)
            blended = 0.75 * prev + 0.25 * emb_arr
            bnorm = float(np.linalg.norm(blended))
            if bnorm > 1e-9:
                emb_arr = blended / bnorm
            matches = existing.match_count + 1
        else:
            matches = 1

        baseline.profile_id = profile_id
        if age_estimate is not None:
            baseline.age_estimate = age_estimate
        if gender_label is not None:
            baseline.gender_label = gender_label

        prof = SubjectProfile(
            profile_id=profile_id,
            embedding=[float(x) for x in emb_arr],
            baseline=baseline,
            model_name=model_name,
            age_estimate=age_estimate,
            gender_label=gender_label,
            updated_at=time.time(),
            match_count=matches,
        )
        self._profiles[profile_id] = prof
        self.save()
        return prof
