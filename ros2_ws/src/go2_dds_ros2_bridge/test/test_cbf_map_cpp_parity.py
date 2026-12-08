"""Native cbf_map core compared with the Python cbf_map specification."""
from pathlib import Path
import math
import shutil
import subprocess

import numpy as np
import pytest

from go2_dds_ros2_bridge import cbf_map as reference

LIDAR_XY = (0.3183, 0.00482)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ required")
    root = Path(__file__).resolve().parents[2] / "go2_cbf_control"
    binary = tmp_path_factory.mktemp("map") / "compare_map"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-I/usr/include/eigen3",
         "-I" + str(root / "include"), str(root / "test/compare_map.cpp"), "-o", str(binary)],
        check=True,
    )
    return binary


def run(native, commands):
    result = subprocess.run(
        [str(native)], input="\n".join(commands) + "\nQ\n", text=True,
        capture_output=True, check=True,
    )
    assert not result.stderr.strip(), result.stderr
    return result.stdout.splitlines()


def write_pcd(path, points, binary=False):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if binary:
        records = np.zeros(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                               ("intensity", "<f4")])
        records["x"], records["y"], records["z"] = points[:, 0], points[:, 1], points[:, 2]
        header = ("VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n"
                  "COUNT 1 1 1 1\nWIDTH {}\nHEIGHT 1\nPOINTS {}\nDATA binary\n"
                  ).format(len(points), len(points))
        path.write_bytes(header.encode() + records.tobytes())
        return
    header = ("VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
              "WIDTH {}\nHEIGHT 1\nPOINTS {}\nDATA ascii\n").format(len(points), len(points))
    body = "\n".join(" ".join(repr(float(value)) for value in sample) for sample in points)
    path.write_text(header + body + "\n")


def native_floor(native, path, voxel, max_range, min_support, lidar_xy=LIDAR_XY):
    lines = run(native, [
        "L {}".format(path),
        "V {}".format(voxel),
        "F {} {} {} {}".format(lidar_xy[0], lidar_xy[1], max_range, min_support),
    ])
    assert lines[0].startswith("OK"), lines[:3]
    if lines[2] == "N":
        return None
    header = lines[2].split()
    plane = np.array([float(value) for value in header[1:4]])
    counts = [int(value) for value in header[4:8]]
    rear = []
    index = 3
    while lines[index] != "END":
        rear.append([float(value) for value in lines[index].split()[1:]])
        index += 1
    return plane, counts, np.asarray(rear, dtype=np.float64).reshape(-1, 3)


def reference_floor(path, voxel, max_range, min_support, lidar_xy=LIDAR_XY):
    points = reference.voxel_downsample(reference.load_pcd_xyz(path), voxel)
    result = reference.floor_and_rear(
        points, max_range=max_range, min_support_points=min_support, lidar_origin_xy=lidar_xy)
    if result is None:
        return None
    support, rear, plane, filtered, rejected = result
    return (np.asarray(plane), [len(support), len(rear), len(filtered), len(rejected)],
            np.asarray(rear, dtype=np.float64).reshape(-1, 3))


def ground_grid(tilt=(0.05, -0.03), height=-0.3):
    xs, ys = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(-2, 2, 41))
    z = tilt[0] * xs.ravel() + tilt[1] * ys.ravel() + height
    return np.column_stack((xs.ravel(), ys.ravel(), z))


def compare(native, tmp_path, points, voxel=0.1, max_range=8.0, min_support=1,
            lidar_xy=LIDAR_XY, plane_atol=1e-6):
    path = tmp_path / "map.pcd"
    write_pcd(path, points)
    expected = reference_floor(path, voxel, max_range, min_support, lidar_xy)
    actual = native_floor(native, path, voxel, max_range, min_support, lidar_xy)
    if expected is None:
        assert actual is None
        return None
    assert actual is not None
    plane, counts, rear = actual
    assert counts == expected[1], (counts, expected[1])
    np.testing.assert_allclose(plane, expected[0], atol=plane_atol)
    if expected[2].size:
        np.testing.assert_allclose(rear, expected[2], atol=1e-6)
    else:
        assert rear.size == 0
    return actual


def test_floor_and_rear_rejects_ground_and_front(native, tmp_path):
    # Mirrors go2_dds_ros2_bridge/test/test_cbf_map.py.
    points = np.vstack((ground_grid(),
                        [[-1.0, 0.0, -0.3 + 0.05 * -1.0 + 0.5]],
                        [[1.0, 0.0, -0.3 + 0.05 + 0.5]]))
    actual = compare(native, tmp_path, points, lidar_xy=(0.0, 0.0))
    assert actual is not None
    assert actual[1][0] > 100
    assert actual[1][1] == 1


def test_lidar_centred_rear_includes_side_ahead_of_base(native, tmp_path):
    floor = ground_grid(tilt=(0.0, 0.0))
    floor[:, 2] = -0.3
    points = np.vstack((floor, [[0.15, 0.5, 0.2]], [[0.5, 0.5, 0.2]]))
    actual = compare(native, tmp_path, points)
    assert actual is not None
    assert actual[1][1] == 1
    np.testing.assert_allclose(actual[2][0], [0.15, 0.5, 0.2], atol=1e-6)


def test_no_floor_does_not_make_obstacles(native, tmp_path):
    wall = np.column_stack((np.full(80, -1.0), np.linspace(-1, 1, 80), np.linspace(0, 1, 80)))
    assert compare(native, tmp_path, wall, min_support=3) is None


def test_map_obstacle_range_is_independent(native, tmp_path):
    points = np.vstack((ground_grid(tilt=(0.0, 0.0)),
                        [[-2.0, 0.0, 0.2]], [[-4.0, 0.0, 0.2]]))
    actual = compare(native, tmp_path, points, max_range=3.0)
    assert actual is not None
    assert actual[1][1] == 1
    np.testing.assert_allclose(actual[2][0], [-2.0, 0.0, 0.2], atol=1e-6)


def test_binary_pcd_with_extra_field(native, tmp_path):
    path = tmp_path / "binary.pcd"
    write_pcd(path, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 0.5]]), binary=True)
    lines = run(native, ["L {}".format(path)])
    assert lines[0] == "OK 2"


def test_support_filter_matches_python(native, tmp_path):
    # The support filter runs inside floor_and_rear; use a flat floor plus a
    # sparse band of returns that must be dropped.
    rng = np.random.default_rng(7)
    floor = ground_grid(tilt=(0.0, 0.0))
    sparse = np.column_stack((rng.uniform(-3.5, -2.0, 12), rng.uniform(-0.5, 0.5, 12),
                              np.full(12, 0.2)))
    points = np.vstack((floor, sparse))
    compare(native, tmp_path, points, min_support=3)


@pytest.mark.parametrize("seed", range(8))
def test_randomised_maps_agree(native, tmp_path, seed):
    rng = np.random.default_rng(seed)
    tilt = rng.uniform(-0.08, 0.08, 2)
    floor = ground_grid(tilt=tuple(tilt), height=rng.uniform(-0.45, -0.2))
    count = int(rng.integers(20, 90))
    angles = rng.uniform(-0.9, 0.9, count)
    radii = rng.uniform(1.2, 3.4, count)
    heights = rng.uniform(0.16, 1.2, count)
    obstacles = np.column_stack((
        -radii * np.cos(angles), radii * np.sin(angles), heights + floor[0, 2]))
    points = np.vstack((floor, obstacles))
    path = tmp_path / "random.pcd"
    write_pcd(path, points)
    expected = reference_floor(path, 0.1, 8.0, 3)
    actual = native_floor(native, path, 0.1, 8.0, 3)
    assert (expected is None) == (actual is None)
    if expected is None:
        return
    plane, counts, rear = actual
    # RANSAC draws a different sample stream than numpy: compare geometry, not
    # bit equality.
    normal_angle = math.degrees(math.acos(min(1.0, float(
        np.dot(plane[:2] / np.linalg.norm(plane[:2]),
               expected[0][:2] / np.linalg.norm(expected[0][:2]))))))
    assert normal_angle < 0.2, normal_angle
    assert abs(counts[0] - expected[1][0]) <= max(2, int(0.01 * expected[1][0]))
    assert abs(counts[1] - expected[1][1]) <= 1
    if expected[2].size and rear.size:
        for sample in rear:
            nearest = np.min(np.linalg.norm(expected[2] - sample, axis=1))
            assert nearest < 0.05, nearest
    else:
        assert rear.size == expected[2].size
