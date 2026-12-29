"""Bounded, deterministic session totals. No frames, identity, or model decisions."""
from collections import Counter, deque
import math


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(round(seconds), 60)
    return f"{minutes}m {sec:02d}s"


def clock(seconds):
    return f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"


class SessionReview:
    """Count sustained events on the analysis clock, independently of UI refresh."""
    def __init__(self):
        self.start = self.last = None
        self.visible = False
        self.tracked = self.pulse_seconds = self.pulse_sum = 0.0
        self.bpm = None
        self.counts = Counter()
        self.seconds = Counter()
        self.active = {}
        self.timeline = deque(maxlen=12)
        self.markers = 0

    @property
    def elapsed(self):
        return self.last - self.start if self.start is not None else 0

    @property
    def average(self):
        return self.pulse_sum / self.pulse_seconds if self.pulse_seconds else None

    def observe(self, now, names, visible, bpm=None, marker=False):
        if self.start is None:
            self.start = self.last = now
        if now < self.last:
            raise ValueError("Session timestamps must be monotonic")
        dt = now - self.last
        self.last = now
        if dt > .5:
            # Camera stalls count in elapsed time but never as visible activity.
            self.active.clear()
            dt = 0
        if self.visible:
            self.tracked += dt
            if self.bpm is not None:
                self.pulse_seconds += dt
                self.pulse_sum += self.bpm * dt
        self.visible = visible
        self.bpm = bpm if visible and bpm is not None and math.isfinite(bpm) else None
        current = set(names) if visible else set()
        if "Slight smile" in current:
            current.discard("Slight smile")
            current.add("Smiling")
        if "Eyes closed" in current:
            current.discard("Blinking")
        for name, (start, last, confirmed) in list(self.active.items()):
            if name not in current and (not visible or now - last >= .18):
                del self.active[name]
        for name in sorted(current):
            start, last, confirmed = self.active.get(name, (now, now, False))
            if not confirmed and (name == "Blinking" or now - start >= .12):
                confirmed = True
                self.counts[name] += 1
                self.seconds[name] += now - start
                self.timeline.append((start - self.start, name))
            elif confirmed:
                self.seconds[name] += now - last
            self.active[name] = start, now, confirmed
        if marker:
            self.markers += 1
            self.timeline.append((self.elapsed, f"Marker {self.markers}"))

    def rows(self):
        return [(name, count, self.seconds[name]) for name, count in self.counts.most_common()]

    def highlight(self):
        if not self.counts:
            return "No sustained actions detected." if self.tracked else "No usable face tracking."
        name, count = self.counts.most_common(1)[0]
        times = "once" if count == 1 else f"{count} times"
        return f"{name} was detected {times}, for {duration(self.seconds[name])} in total."

    def text(self):
        pulse = f"{self.average:.0f} bpm" if self.average is not None else "Unavailable"
        lines = ["SESSION REVIEW", self.highlight(), f"Duration  {duration(self.elapsed)}",
                 f"Face tracked  {duration(self.tracked)}", f"Mean pulse  {pulse}",
                 f"Usable pulse  {duration(self.pulse_seconds)}", f"Markers  {self.markers}", "",
                 "Observed actions    Count    Time"]
        for name, count, seconds in self.rows():
            lines.append(f"{name}    {count}    {duration(seconds)}")
        if self.timeline:
            lines.extend(["", "Recent events"])
            lines.extend(f"{clock(t)}   {label}" for t, label in sorted(self.timeline))
        lines.extend(["", "Actions may overlap. Pulse uses valid readings only."])
        return "\n".join(lines)
