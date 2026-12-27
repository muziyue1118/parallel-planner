"""Local launcher. No environment mutation or network needed."""

from pathlib import Path
import sys

here = Path(__file__).resolve()
for base in [here.parent, *here.parents]:
    if (base / "parallel_planner" / "__main__.py").is_file():
        sys.path.insert(0, str(base))
        break
from parallel_planner.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
