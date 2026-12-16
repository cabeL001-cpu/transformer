"""Run individual learning-rate stress configurations through the shared short-run driver."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "batch"))
from sweep import main

if __name__ == "__main__":
    main("lr")
