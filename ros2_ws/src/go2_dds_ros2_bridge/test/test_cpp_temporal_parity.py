"""Native geometry compared with the existing Python policy/CBF specification."""
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from go2_dds_ros2_bridge import temporal_lidar_processing as py


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    compiler = shutil.which('g++')
    if not compiler:
        pytest.skip('g++ required')
    root = Path(__file__).resolve().parents[1] / 'cpp/temporal_lidar'
    binary = tmp_path_factory.mktemp('temporal') / 'compare'
    subprocess.run([compiler, '-std=c++17', '-O2', '-ffp-contract=off', '-I/usr/include/eigen3',
                    '-I'+str(root/'include'), str(root/'test/compare.cpp'), '-o', str(binary)], check=True)
    return binary


def pose_values(position, rotation):
    q = Rotation.from_matrix(rotation).as_quat()
    return [*position, q[3], *q[:3]]


def run(native, command, values):
    result = subprocess.run([str(native)], input=command+' '+' '.join(map(str, values))+'\n',
                            text=True, capture_output=True, check=True)
    return [np.fromstring(line, sep=' ') for line in result.stdout.splitlines()]


@pytest.mark.parametrize('angle', [0, 1e-9, .01, .7, 3.13])
@pytest.mark.parametrize('equal_times', [False, True])
def test_deskew(native, angle, equal_times):
    rng = np.random.default_rng(147)
    points = rng.normal(size=(301, 3))
    offsets = np.full(301, .01) if equal_times else rng.uniform(0, .063, 301)
    rotations = [Rotation.from_euler('xyz', values).as_matrix()
                 for values in ([.1, .2, 0], [.1+angle, .2, angle], [.2, -.1, .4])]
    positions = [np.array(values) for values in ([1, 2, 3], [2, 1, 4], [-1, .3, 2])]
    values = sum([pose_values(p, r) for p, r in zip(positions, rotations)], [])
    values += np.column_stack((points, offsets)).ravel().tolist()
    actual = run(native, f'D {len(points)}', values)[0].reshape(-1, 3)
    expected = py.deskew_points_to_reference_base(points, offsets,
        start_translation_w_m=positions[0], end_translation_w_m=positions[1],
        reference_translation_w_m=positions[2], start_rotation_w_lidar=rotations[0],
        end_rotation_w_lidar=rotations[1], reference_rotation_w_base=rotations[2])
    np.testing.assert_allclose(actual, expected, atol=1e-10)


@pytest.mark.parametrize('fov', [120, 180])
@pytest.mark.parametrize('bins', [64, 128, 256])
@pytest.mark.parametrize('percentile', [0, .1, .5, 1])
def test_reduction_cbf_history(native, bins, percentile, fov):
    rng = np.random.default_rng(771)
    angle = rng.uniform(-np.pi, np.pi, 6000)
    radius = rng.uniform(.01, 23, len(angle))
    points = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), rng.uniform(-.5, 2, len(angle))))
    ref_r = Rotation.from_euler('xyz', [.15, -.1, .3]).as_matrix()
    ref_p = np.array([.7, -2, .2]); current = np.array([1, -1, 0]); yaw = -.73
    actual = run(native, f'R {len(points)}', [fov, 2, 2, percentile, bins,
        *pose_values(ref_p, ref_r), *current, yaw, *points.ravel()])
    coverage = py.front_capture_coverage_mask(points, min_points_per_ray=2, fov_degrees=fov)
    ranges = np.linalg.norm(points[:, :2], axis=1)
    mask = (points[:, 2] >= -.25) & (points[:, 2] <= 1.4) & (ranges <= 20)
    base, states = py.reduce_front_capture_rays(points[mask], min_points_per_ray=2,
        range_percentile=percentile, coverage_mask=coverage, fov_degrees=fov)
    front, hits = py.cbf_bins_from_capture(base, states)
    rear, rear_hits = py.cbf_static_bins_from_points(points[mask], range_percentile=percentile, front_fov_degrees=fov,
                                                   lidar_origin_xy=(.3183, .00482))
    xyz, xyz_hits, rear_xyz, rear_xyz_hits = py.cbf_xyz_bins(base, states, points[mask],
        percentile=percentile, lidar_origin_xy=(.3183, .00482))
    history = (py.CompletedScan(1, base@ref_r.T+ref_p, states),)
    distances, validity = py.project_history_to_polar_bins(history, current_xy_m=current[:2], world_bins=bins)
    if bins != 256:
        distances, validity = py.upsample_polar_bins(distances, validity, target_bins=256)
    indices = py.front_arc_bin_indices(yaw)
    np.testing.assert_allclose(actual[0][:768].reshape(-1, 3), base, atol=1e-10)
    np.testing.assert_array_equal(actual[0][768:], states)
    np.testing.assert_allclose(actual[1][:384].reshape(-1, 3), xyz, atol=1e-10)
    np.testing.assert_array_equal(actual[1][384:], hits)
    np.testing.assert_allclose(actual[2][:128].reshape(-1, 2), rear, atol=1e-6)
    np.testing.assert_array_equal(actual[2][128:], rear_hits)
    np.testing.assert_allclose(actual[3][:192].reshape(-1, 3), rear_xyz, atol=1e-10)
    np.testing.assert_array_equal(actual[3][192:], rear_xyz_hits)
    np.testing.assert_allclose(actual[4][:512], distances[:, indices].ravel(), atol=1e-7)
    np.testing.assert_array_equal(actual[4][512:], validity[:, indices].ravel())


def test_empty_geometry(native):
    out = run(native, 'R 0', [180, 1, 1, .1, 256, *pose_values(np.zeros(3), np.eye(3)), 0, 0, 0, 0])
    assert np.all(out[0][768:] == 0)
    assert np.all(out[1] == 0)
    assert np.all(out[4][:512] == 1)
    assert np.all(out[4][512:] == 0)
