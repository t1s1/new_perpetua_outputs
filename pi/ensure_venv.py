"""
If a needed module is missing (typically because the virtual environment is not active in this
terminal), restart the current script under the venv's Python instead of failing. Looks for the
venv at $SWING_VENV or ~/swing-env. Does nothing if the module imports fine or no venv exists.
"""
import os
import sys


def ensure(module):
    try:
        __import__(module)
        return
    except ImportError:
        pass
    py = os.path.join(os.environ.get("SWING_VENV", os.path.expanduser("~/swing-env")), "bin", "python3")
    if os.path.exists(py) and not os.environ.get("_SWING_REEXEC"):
        os.environ["_SWING_REEXEC"] = "1"          # guard against a restart loop
        os.execv(py, [py] + sys.argv)
