"""Optional bounded wall-time profiling, owned by the control worker thread."""
from collections import deque
import math
from time import perf_counter


class ControlProfiler:
    def __init__(self, emit, interval=5.0, control_period=0.02):
        self.emit = emit
        self.interval = interval
        self.control_period = control_period
        self.started = perf_counter()
        self.samples = {}
        self.execution = {}

    def record(self, name, seconds):
        self.samples.setdefault(name, deque(maxlen=10000)).append(seconds)

    def record_execution(self, name, wall, cpu):
        if wall > 0:
            self.execution.setdefault(name, deque(maxlen=10000)).append((wall, cpu))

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
        parts = []
        for name, values in sorted(self.execution.items()):
            ratios = sorted(cpu / wall for wall, cpu in values)
            p5 = ratios[max(0, math.ceil(len(ratios) * .05) - 1)]
            median = ratios[(len(ratios) - 1) // 2]
            slow = [(wall, cpu) for wall, cpu in values if wall > .020]
            low = sum(cpu / wall < .5 for wall, cpu in slow)
            parts.append(f'{name}: n={len(values)} ratio_p5={p5:.3f} ratio_median={median:.3f} slow_over20ms={len(slow)} slow_ratio_below_0.5={low}')
        if parts:
            self.emit('CONTROL_EXECUTION window=%.2fs %s' % (duration, ' | '.join(parts)))
        cycles = self.execution.get('controller_work', ())
        if cycles:
            groups = []
            for label, selected in (
                ('overrun', [(wall, cpu) for wall, cpu in cycles if wall > self.control_period]),
                ('within_budget', [(wall, cpu) for wall, cpu in cycles if wall <= self.control_period]),
            ):
                ratios = sorted(cpu / wall for wall, cpu in selected)
                if not ratios:
                    groups.append(f'{label}: n=0')
                    continue
                def percentile(ordered, q):
                    return ordered[max(0, math.ceil(len(ordered) * q) - 1)]
                wall_times = sorted(wall for wall, _ in selected)
                cpu_times = sorted(cpu for _, cpu in selected)
                groups.append(
                    f'{label}: n={len(ratios)} ratio_p5={percentile(ratios, .05):.3f} '
                    f'ratio_p50={percentile(ratios, .50):.3f} ratio_p95={percentile(ratios, .95):.3f} '
                    f'below_0.5={sum(ratio < .5 for ratio in ratios)} '
                    f'wall_p50_ms={percentile(wall_times, .50)*1000:.3f} '
                    f'wall_p95_ms={percentile(wall_times, .95)*1000:.3f} wall_max_ms={wall_times[-1]*1000:.3f} '
                    f'cpu_p50_ms={percentile(cpu_times, .50)*1000:.3f} '
                    f'cpu_p95_ms={percentile(cpu_times, .95)*1000:.3f} cpu_max_ms={cpu_times[-1]*1000:.3f}'
                )
            self.emit('CONTROL_OVERRUN_EXECUTION window=%.2fs budget_ms=%.3f %s' %
                      (duration, self.control_period * 1000, ' | '.join(groups)))
        self.samples.clear()
        self.execution.clear()
        self.started = now
