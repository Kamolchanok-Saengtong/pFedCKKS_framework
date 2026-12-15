"""fine_tuning on sentiment: thin entry point, all logic lives in the ``pfl_he`` package."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pfl_he.runner import main  # noqa: E402

if __name__ == "__main__":
    main("fine_tuning", "sentiment")
