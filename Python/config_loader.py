"""Shared config loader — single source of truth for data paths.

Both the Python and the C++ implementations read the same config.json at
the repository root, so the two implementations can never disagree about
data locations. Relative paths in config.json are resolved against the
config file's own directory, so the whole repo can be moved freely.
"""
import json
import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "config.json")


class Config:
    """Resolved configuration. All dir/file paths are absolute."""

    def __init__(self, param_dir, data_dir, intrinsics_file,
                 world_points_file, image_points_file, result_txt,
                 x0_dqt_all_txt, num_images):
        self.param_dir = param_dir
        self.data_dir = data_dir
        self.intrinsics_file = intrinsics_file
        self.world_points_file = world_points_file
        self.image_points_file = image_points_file
        self.result_txt = result_txt
        self.x0_dqt_all_txt = x0_dqt_all_txt
        self.num_images = num_images

    @property
    def intrinsics_path(self):
        return os.path.join(self.param_dir, self.intrinsics_file)

    @property
    def world_points_path(self):
        return os.path.join(self.param_dir, self.world_points_file)

    def image_points_path(self, idx):
        """Path to the 2D points file of image idx (1-based)."""
        return os.path.join(self.data_dir, str(idx), self.image_points_file)


def load_config(path=None):
    """Load config.json and resolve all paths to absolute.

    Args:
        path: explicit config file path; defaults to <repo root>/config.json.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"config file not found: {path}")

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    base = os.path.dirname(os.path.abspath(path))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    data = raw["data"]
    return Config(
        param_dir=resolve(data["param_dir"]),
        data_dir=resolve(data["data_dir"]),
        intrinsics_file=data["intrinsics_file"],
        world_points_file=data["world_points_file"],
        image_points_file=data["image_points_file"],
        result_txt=resolve(data["result_txt"]),
        x0_dqt_all_txt=resolve(data["x0_dqt_all_txt"]),
        num_images=int(raw["pipeline"]["num_images"]),
    )
