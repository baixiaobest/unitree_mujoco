from utils.control_profiler import ControlProfiler


def test_summary_statistics_and_window_reset(monkeypatch):
    now = [0.0]
    monkeypatch.setattr('utils.control_profiler.perf_counter', lambda: now[0])
    output = []
    p = ControlProfiler(output.append)
    for i in range(1, 101):
        p.record('work', i / 1000)
    p.report()
    assert not output
    now[0] = 5
    p.report()
    assert 'n=100 avg=50.500ms p95=95.000ms max=100.000ms' in output[0]
    assert not p.samples
    p.record('work', .001)
    now[0] = 10
    p.report()
    assert 'n=1 avg=1.000ms' in output[1]


def test_samples_are_bounded():
    p = ControlProfiler(lambda msg: None)
    for _ in range(12000):
        p.record('work', .001)
    assert len(p.samples['work']) == 10000
