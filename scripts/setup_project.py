"""One-click setup: install the project, run every step, and run the tests.

Open this file in IDLE and press F5, or run it from a terminal:
    python scripts/setup_project.py

It makes a private Python environment in the .venv folder of this project.
It does not change any other Python on the computer.
Everything it prints is also saved in data/setup_log.txt.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
LOG = PROJECT / "data" / "setup_log.txt"
WINDOWS = os.name == "nt"
VENV_PYTHON = PROJECT / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def say(text: str) -> None:
    """Print a line and add it to the log file."""
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as file:
        file.write(text + "\n")


def run(title: str, command: list[str]) -> None:
    """Run one command in the project folder. Stop everything if it fails."""
    say(f"\n=== {title} ===")
    no_window = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
    result = subprocess.run(
        command,
        cwd=PROJECT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=no_window,
    )
    say(result.stdout.strip())
    if result.returncode != 0:
        say(f"STOPPED: '{title}' failed with exit code {result.returncode}.")
        raise SystemExit(result.returncode)


def main() -> None:
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    # IDLE runs on pythonw.exe, which cannot print. Use python.exe from the same folder.
    this_python = sys.executable.replace("pythonw.exe", "python.exe")
    say(f"Project: {PROJECT}")
    say(f"Python:  {sys.version.split()[0]}")

    if not VENV_PYTHON.exists():
        run("1. Make the private environment", [this_python, "-m", "venv", ".venv"])
    python = str(VENV_PYTHON)
    pip = [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    run("2. Install the packages (this can take a few minutes)", [*pip, "-e", ".[dev]"])
    run("3. Step 1: simulate the market", [python, "scripts/run_step1.py"])
    run("4. Step 2: home value model on real sales", [python, "scripts/run_step2.py"])
    run("5. Step 3: price elasticity", [python, "scripts/run_step3.py"])
    run("6. Step 4: price optimizer", [python, "scripts/run_step4.py"])
    run("7. Step 5: A/B test", [python, "scripts/run_step5.py"])
    run("8. Run the tests", [python, "-m", "pytest", "-q"])
    say("\nALL DONE.")


if __name__ == "__main__":
    main()
