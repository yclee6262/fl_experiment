"""Resolve frozen provenance keys without editing the archived artifacts."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def local_path(value, repo=REPO, round3=None, round4=None):
    path = Path(value)
    if '..' in path.parts:
        raise ValueError(f'Unexpected archived path: {path}')
    if not path.is_absolute():
        return repo / path
    for root in (repo, round3, round4):
        if root and path.is_relative_to(root):
            return path
    for marker, root in (('fl_experiment', repo), ('round-3', round3), ('round-4', round4)):
        if root and marker in path.parts:
            return root.joinpath(*path.parts[path.parts.index(marker)+1:])
    raise ValueError(f'Unknown archive root: {path}')
