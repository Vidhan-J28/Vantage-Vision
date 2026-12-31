"""Start a loopback-only Streamlit library for one explicitly selected folder."""

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Choose an existing photo folder")
    code = secrets.token_urlsafe(18)
    env = dict(os.environ, VV_LOCAL_FOLDER=str(args.folder.resolve()), VV_LOCAL_CODE=code)
    print(f"Enter this local library code in the app: {code}", flush=True)
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", "app.py",
         "--server.address=127.0.0.1", "--browser.serverAddress=127.0.0.1",
         "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"],
        cwd=Path(__file__).resolve().parent, env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
