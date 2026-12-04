"""Optional bounded wall-time profiling, owned by the control worker thread."""
from collections import deque
import math
from time import perf_counter


class ControlProfiler:
    def __init__(self, emit, interval=5.0):
        self.emit = emit
        self.interval = interval
        self.started = perf_counter()
        self.samples = {}

    def record(self, name, seconds):
        self.samples.setdefault(name, deque(maxlen=10000)).append(seconds)

    def report(self):
        now = perf_counter()
        duration = now - self.started
        if duration < self.interval:
            return
        parts = []
        for name, values in sorted(self.samples.items()):
            ordered = sorted(values)
            p95 = ordered[max(0, math.ceil(len(ordered) * .95) - 1)]
            summary = f'{name}: n={len(values)} avg={sum(values)/len(values)*1000:.3f}ms p95={p95*1000:.3f}ms max={ordered[-1]*1000:.3f}ms'
            if name in ('controller_work', 'control_start_interval', 'motor_send_interval'):
                summary += f' over20ms={sum(value > .020 for value in values)}'
            parts.append(summary)
        self.emit('CONTROL_PROFILE window=%.2fs %s' % (duration, ' | '.join(parts)))
        self.samples.clear()
        self.started = now
