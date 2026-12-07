"""Opt-in, bounded temporal LiDAR timings; disabled mode installs no wrappers."""
from collections import defaultdict, deque
from functools import wraps
import os
from time import perf_counter


class TemporalProfile:
    def __init__(self):
        self.enabled = os.environ.get('GO2_TEMPORAL_LIDAR_PROFILE') == '1'
        self.samples = defaultdict(lambda: deque(maxlen=2048))
        self.totals = defaultdict(lambda: [0, 0.0, 0.0])
        self.counters = defaultdict(int)
        self.last = perf_counter() if self.enabled else 0.0

    def count(self, name, amount=1):
        if self.enabled:
            self.counters[name] += amount

    def wrap(self, name, function):
        if not self.enabled:
            return function

        @wraps(function)
        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = (perf_counter() - start) * 1000
                self.samples[name].append(elapsed)
                total = self.totals[name]
                total[0] += 1
                total[1] += elapsed
                total[2] = max(total[2], elapsed)
        return measured

    def report(self):
        if not self.enabled or perf_counter() - self.last < 5:
            return None
        now = perf_counter()
        fields = [f'TEMPORAL_LIDAR_PROFILE window={now-self.last:.2f}s']
        for name, (count, total, maximum) in sorted(self.totals.items()):
            values = sorted(self.samples[name])
            p95 = values[min(len(values)-1, int(.95 * len(values)))]
            fields.append(f'{name}: n={count} avg={total/count:.3f}ms p95={p95:.3f}ms max={maximum:.3f}ms')
        fields.extend(f'{key}={value}' for key, value in sorted(self.counters.items()))
        self.samples.clear()
        self.totals.clear()
        self.counters.clear()
        self.last = now
        return ' | '.join(fields)
