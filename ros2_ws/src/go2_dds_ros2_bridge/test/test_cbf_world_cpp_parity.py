"""Native world-state core compared with the Python cbf_world specification."""
from pathlib import Path
import math
import shutil
import subprocess

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from go2_dds_ros2_bridge import cbf_world as py

LIDAR_XY = np.array([0.3183, 0.00482])


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ required")
    root = Path(__file__).resolve().parents[2] / "go2_cbf_control"
    binary = tmp_path_factory.mktemp("world") / "compare_world"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-I/usr/include/eigen3",
         "-I" + str(root / "include"), str(root / "test/compare_world.cpp"), "-o", str(binary)],
        check=True,
    )
    return binary


def run(native, commands):
    result = subprocess.run(
        [str(native)], input="\n".join(commands) + "\nQ\n", text=True,
        capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    assert len(lines) == len(commands), (len(lines), len(commands), result.stdout[-800:])
    return lines


def values(line):
    return np.fromstring(line.split(" ", 1)[1], sep=" ")


def pose_line(stamp, position, rotation):
    q = Rotation.from_matrix(rotation).as_quat()
    return "P {} {} {} {} {} {} {} {}".format(
        stamp, *map(float, position), q[0], q[1], q[2], q[3])


def aligned_command(now, max_age, max_gap, world_rotation, translation, offset):
    fields = [now, max_age, max_gap]
    fields += list(map(float, world_rotation.ravel()))
    fields += list(map(float, translation))
    fields += list(map(float, offset))
    return "A " + " ".join(map(str, fields))


def test_pose_at_matches_python(native):
    rng = np.random.default_rng(31)
    commands, expected = [], []
    stamps = np.cumsum(rng.integers(30_000_000, 90_000_000, 8)).astype(np.int64)
    history = []
    for stamp in stamps:
        position = rng.normal(size=3)
        rotation = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        q = Rotation.from_matrix(rotation).as_quat()
        history.append((int(stamp), position, np.array([q[0], q[1], q[2], q[3]])))
        commands.append(pose_line(int(stamp), position, rotation))
    queries = [int(stamps[0]), int(stamps[3]), int((stamps[2] + stamps[3]) // 2),
               int(stamps[-1]), int(stamps[-1] + 1), int(stamps[0] - 1)]
    for query in queries:
        commands.append(f"X {query} 100000000")
        try:
            position, rotation, gap = py.pose_at(history, query, 100_000_000)
            expected.append(("OK", position, rotation, gap))
        except ValueError as error:
            expected.append(("E", str(error)))
    lines = run(native, commands)
    for line, want in zip(lines[-len(queries):], expected):
        if want[0] == "E":
            assert line == f"E {want[1]}", (line, want)
            continue
        assert line.startswith("OK ")
        data = values(line)
        np.testing.assert_allclose(data[0:3], want[1], atol=1e-9)
        np.testing.assert_allclose(data[3:12].reshape(3, 3), want[2], atol=1e-9)
        assert abs(data[12] - want[3]) < 1e-12


def test_interpolation_gap_and_invalid_quaternion_reasons(native):
    commands = [
        "P 0 0 0 0 0 0 0 1",
        "P 101000000 1 1 1 0 0 0 1",
        "X 50000000 100000000",
        "P 202000000 0 0 0 0 0 0 0",
        "P 290000000 0 0 0 0 0 0 1",
        "X 250000000 100000000",
    ]
    lines = run(native, commands)
    assert lines[2] == "E state_interpolation_gap"
    assert lines[5] == "E invalid_quaternion"


def test_aligned_state_matches_python(native):
    rng = np.random.default_rng(77)
    commands = []
    stamps = np.cumsum(rng.integers(40_000_000, 90_000_000, 10)).astype(np.int64)
    poses, velocities = [], []
    for stamp in stamps:
        position = rng.normal(size=3) * 2.0
        rotation = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        q = Rotation.from_matrix(rotation).as_quat()
        poses.append((int(stamp), position, np.array([q[0], q[1], q[2], q[3]])))
        velocity = rng.normal(size=3) * 1.5
        velocities.append((int(stamp), velocity))
        commands.append(pose_line(int(stamp), position, rotation))
        commands.append("V {} {} {} {}".format(int(stamp), *map(float, velocity)))
    world_rotation = Rotation.from_euler("xyz", [0.1, -0.2, 0.7]).as_matrix()
    translation = np.array([3.0, -4.0, 1.5])
    offset = np.array([0.03, 0.0, -0.04])
    queries = []
    for now in (int(stamps[-1]) + 20_000_000, int(stamps[-1]) + 500_000_000,
                int((stamps[4] + stamps[5]) // 2) + 40_000_000):
        commands.append(aligned_command(now, 100_000_000, 100_000_000,
                                        world_rotation, translation, offset))
        try:
            queries.append(("OK", py.aligned_state(
                poses, velocities, world_rotation, translation, offset,
                now, 100_000_000, 100_000_000)))
        except ValueError as error:
            queries.append(("E", str(error)))
    lines = run(native, commands)
    for line, want in zip(lines[-len(queries):], queries):
        if want[0] == "E":
            assert line == f"E {want[1]}", (line, want)
            continue
        assert line.startswith("OK ")
        data = values(line)
        stamp, position, yaw, velocity, gap = want[1]
        assert int(data[0]) == int(stamp)
        np.testing.assert_allclose(data[1:4], position, atol=1e-9)
        assert abs(data[4] - yaw) < 1e-9
        np.testing.assert_allclose(data[5:8], velocity, atol=1e-9)
        assert abs(data[8] - gap) < 1e-12


@pytest.mark.parametrize("count", [1, 64, 128, 256])
def test_world_points_matches_python(native, count):
    rng = np.random.default_rng(5 + count)
    points = rng.normal(size=(count, 3)) * 2.0
    position = rng.normal(size=3)
    rotation = Rotation.random(random_state=11).as_matrix()
    world_rotation = Rotation.from_euler("xyz", [-0.1, 0.2, 0.7]).as_matrix()
    translation = rng.normal(size=3) * 5.0
    offset = np.array([0.03, 0.0, -0.04])
    fields = [count]
    fields += list(map(float, position.ravel()))
    fields += list(map(float, rotation.ravel()))
    fields += list(map(float, world_rotation.ravel()))
    fields += list(map(float, translation))
    fields += list(map(float, offset))
    fields += list(map(float, points.ravel()))
    command = "W " + " ".join(map(str, fields))
    line = run(native, [command])[-1]
    assert line.startswith("OK ")
    actual = values(line).reshape(-1, 3)
    expected = py.world_points(points, position, rotation, world_rotation, translation, offset)
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def merge_reference(static_xy, static_hits, points, robot_xy, yaw):
    merged = static_xy.copy()
    hits = static_hits.copy()
    c, s = math.cos(yaw), math.sin(yaw)
    lidar_x = robot_xy[0] + c * LIDAR_XY[0] - s * LIDAR_XY[1]
    lidar_y = robot_xy[1] + s * LIDAR_XY[0] + c * LIDAR_XY[1]
    for point_x, point_y in points:
        dx, dy = point_x - lidar_x, point_y - lidar_y
        x, y = c * dx + s * dy, -s * dx + c * dy
        if x >= 0:
            continue
        index = min(63, max(0, int((math.atan2(y, -x) / math.pi + 0.5) * 64)))
        old_x, old_y = merged[2 * index:2 * index + 2]
        if not hits[index] or dx * dx + dy * dy < (old_x - lidar_x) ** 2 + (old_y - lidar_y) ** 2:
            merged[2 * index:2 * index + 2] = [point_x, point_y]
            hits[index] = 1
    return merged, hits


@pytest.mark.parametrize("version", [0, 1, 2])
def test_merge_map_rear_matches_node_reference(native, version):
    rng = np.random.default_rng(900 + version)
    static_xy = np.zeros(128)
    static_hits = np.zeros(64, dtype=np.uint8)
    if version:
        indices = rng.choice(64, size=8, replace=False)
        static_xy[2 * indices] = rng.uniform(-3, 3, size=8)
        static_xy[2 * indices + 1] = rng.uniform(-3, 3, size=8)
        static_hits[indices] = 1
    points = rng.uniform(-2.5, 2.5, size=(60, 2))
    robot_xy = rng.uniform(-2.0, 2.0, size=2)
    yaw = rng.uniform(-math.pi, math.pi)
    fields = [len(points)]
    fields += list(map(float, static_xy))
    fields += list(map(int, static_hits))
    fields += list(map(float, robot_xy))
    fields += [yaw]
    fields += list(map(float, points.ravel()))
    command = "M " + " ".join(map(str, fields))
    line = run(native, [command])[-1]
    assert line.startswith("OK ")
    data = values(line)
    actual_xy, actual_hits = data[:128], data[128:].astype(np.uint8)
    expected_xy, expected_hits = merge_reference(static_xy, static_hits, points, robot_xy, yaw)
    np.testing.assert_allclose(actual_xy, expected_xy, atol=1e-12)
    np.testing.assert_array_equal(actual_hits, expected_hits)
