"""Classify the first commanded grasp of a baseline ACT rollout."""

from statistics import median


class SingleGrasp:
    """Allow an approach, one closure and its release; stop a fresh closure."""

    def __init__(self):
        self.phase = "approach"
        self.peak = 0.0
        self.minimum = 100.0

    def would_regrasp(self, target):
        self.peak = max(self.peak, target)
        if self.phase == "approach" and self.peak >= 25 and target < 22:
            self.phase = "closed"
        if self.phase == "closed":
            self.minimum = min(self.minimum, target)
            if target >= 22 and target - self.minimum >= 5:
                self.phase = "released"
                self.peak = target
        return self.phase == "released" and target < 22 and self.peak - target >= 3


class GripAttempt:
    def __init__(self):
        self.started = None
        self.close = None
        self.samples = []
        self.opening = None
        self.result = "no_close"

    def observe(self, now, target, measured):
        if self.started is None:
            self.started = now
        elapsed = now - self.started
        if self.close is None and 5 < elapsed < 22 and target < 18:
            self.close = now
            self.result = "unconfirmed"
        if self.close is None or self.result != "unconfirmed":
            return
        since = now - self.close
        if 0.25 <= since < 0.5:
            self.samples.append(measured)
        elif since >= 0.5 and len(self.samples) >= 3:
            self.opening = median(self.samples)
            self.result = "empty" if self.opening < 17 else "possible_contact"
