#!/usr/bin/env python3
"""Entry point: `python mediamaker.py <command>` (see mediamaker/cli.py). Also the entry of MediaMaker.exe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mediamaker.cli import main  # noqa: E402


def _run() -> int:
    # Never crash on a symbol the console can't show (e.g. output piped on an older Windows code page).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    code = 1
    try:
        code = main()
    except SystemExit as e:  # argparse --help / errors
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except KeyboardInterrupt:
        code = 0
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 1
    # When the exe was double-clicked, keep the window open on an error so the message can be read.
    if getattr(sys, "frozen", False) and len(sys.argv) == 1 and code not in (0, None):
        try:
            input("\nPress Enter to close …")
        except EOFError:
            pass
    return code


if __name__ == "__main__":
    sys.exit(_run())
