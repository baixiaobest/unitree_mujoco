#!/usr/bin/env python3
"""Read-only process CPU sample; includes every thread in the bridge process."""
import argparse
from pathlib import Path
import os
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('pid', type=int)
parser.add_argument('--seconds', type=float, default=30)
args = parser.parse_args()
if args.seconds <= 0:
    parser.error('--seconds must be positive')
root = Path('/proc') / str(args.pid)
hz = os.sysconf('SC_CLK_TCK')


def read():
    stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return time.monotonic(), int(stat[11])+int(stat[12]), int(stat[19])


start, ticks, identity = read()
time.sleep(args.seconds)
end, final_ticks, final_identity = read()
if identity != final_identity:
    raise SystemExit('PID was reused during the sample')
cpu_seconds = (final_ticks-ticks)/hz
rss = next(line for line in (root/'status').read_text().splitlines() if line.startswith('VmRSS:'))
print(f'PID {args.pid}: wall={end-start:.3f}s CPU={cpu_seconds:.3f}s '
      f'CPU%={100*cpu_seconds/(end-start):.1f}% (100%=one core); {rss}')
