from utils.control_profiler import ControlProfiler


def test_execution_ratios_are_paired_with_slow_cycles():
    reports = []
    profiler = ControlProfiler(reports.append, interval=0)
    profiler.record_execution("controller_work", .025, .005)
    profiler.record_execution("controller_work", .030, .025)
    profiler.record_execution("controller_work", .010, .001)
    profiler.report()
    report = next(line for line in reports if line.startswith("CONTROL_EXECUTION"))
    assert "n=3" in report
    assert "slow_over20ms=2" in report
    assert "slow_ratio_below_0.5=1" in report
    assert profiler.execution == {}


def test_overrun_distribution_uses_configured_period_and_handles_empty_group():
    reports = []
    profiler = ControlProfiler(reports.append, interval=0, control_period=.01)
    profiler.record_execution("controller_work", .01, .008)
    profiler.record_execution("controller_work", .02, .004)
    profiler.record_execution("controller_work", .03, .027)
    profiler.report()
    report = next(line for line in reports if line.startswith("CONTROL_OVERRUN_EXECUTION"))
    assert "budget_ms=10.000" in report
    assert "overrun: n=2 ratio_p5=0.200 ratio_p50=0.200 ratio_p95=0.900 below_0.5=1" in report
    assert "wall_p50_ms=20.000 wall_p95_ms=30.000 wall_max_ms=30.000 cpu_p50_ms=4.000 cpu_p95_ms=27.000 cpu_max_ms=27.000" in report
    assert "within_budget: n=1 ratio_p5=0.800 ratio_p50=0.800 ratio_p95=0.800 below_0.5=0 wall_p50_ms=10.000 wall_p95_ms=10.000 wall_max_ms=10.000 cpu_p50_ms=8.000 cpu_p95_ms=8.000 cpu_max_ms=8.000" in report
    profiler.record_execution("controller_work", .005, .004)
    profiler.report()
    assert "overrun: n=0" in reports[-1]
