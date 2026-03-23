# ============================================================
# NeuroPulse — Configuration Loader
# ============================================================
"""
Loads config.yaml and exposes settings as a dictionary.
Supports environment variable overrides via .env file.
"""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv


# Project root is one level up from src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if it exists
_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    load_dotenv(_env_path)


def load_config(config_path: str = None) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file. Defaults to config.yaml
                     in the project root.

    Returns:
        Dictionary with all configuration values.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # ----- Apply environment variable overrides -----
    env_camera = os.getenv("NEUROPULSE_CAMERA_INDEX")
    if env_camera is not None:
        config["camera"]["index"] = int(env_camera)

    env_device = os.getenv("NEUROPULSE_DEVICE")
    if env_device is not None:
        config["detector"]["device"] = env_device
        config["classifier"]["device"] = env_device

    return config


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return PROJECT_ROOT


# ---- Quick self-test ----
if __name__ == "__main__":
    cfg = load_config()
    print("=== NeuroPulse Configuration ===")
    for section, values in cfg.items():
        print(f"\n[{section}]")
        if isinstance(values, dict):
            for k, v in values.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {values}")
    print(f"\nProject root: {PROJECT_ROOT}")
