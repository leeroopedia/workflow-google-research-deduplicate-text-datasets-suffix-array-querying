"""
Configuration loading utility.

Loads YAML configuration files and merges them with command-line overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to a YAML config file. If None, loads the default config.

    Returns:
        Configuration dictionary.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        logger.warning("Config file not found: %s. Using empty config.", path)
        return {}

    with open(path) as f:
        config = yaml.safe_load(f) or {}

    logger.debug("Loaded config from %s", path)
    return config
