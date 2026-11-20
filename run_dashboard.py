from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    arguments = sys.argv[1:]
    legacy = "--legacy" in arguments
    arguments = [argument for argument in arguments if argument != "--legacy"]
    dashboard = root / "app" / ("dashboard.py" if legacy else "growth_dashboard.py")
    command = [sys.executable, "-m", "streamlit", "run", str(dashboard), *arguments]
    raise SystemExit(subprocess.call(command, cwd=root))


if __name__ == "__main__":
    main()
