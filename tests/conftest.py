import os
from pathlib import Path

# Set before any test module imports rfl: rfl.config reads the file once per process.
os.environ["RFL_CONFIG"] = str(Path(__file__).with_name("config.toml"))
