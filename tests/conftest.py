import pathlib
import sys

# Ensure the project root (the dir containing `src/`) is importable as `src.*`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
