import re
from pathlib import Path


def latest_checkpoint(directory, family="mapping"):
    pattern = re.compile(re.escape(family) + r"([0-9]+)\.pcd\Z")
    candidates = [(int(match.group(1)), path) for path in Path(directory).glob(f"{family}*.pcd")
                  if (match := pattern.fullmatch(path.name)) and path.is_file()]
    if not candidates:
        raise ValueError(f"No {family}<number>.pcd checkpoints found in {directory}")
    return str(max(candidates, key=lambda item: item[0])[1])
