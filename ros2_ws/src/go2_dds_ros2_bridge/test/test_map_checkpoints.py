from pathlib import Path

import pytest

from go2_dds_ros2_bridge.map_checkpoints import latest_checkpoint


def test_latest_checkpoint_uses_numeric_order_and_ignores_other_files(tmp_path):
    for name in ("mapping1.pcd", "mapping2.pcd", "mapping10.pcd", "mapping12.txt", "test11.pcd"):
        (tmp_path / name).touch()
    (tmp_path / "mapping20.pcd").mkdir()
    assert Path(latest_checkpoint(tmp_path)).name == "mapping10.pcd"


def test_latest_checkpoint_requires_existing_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="No mapping"):
        latest_checkpoint(tmp_path)
