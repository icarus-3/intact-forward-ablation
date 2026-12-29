"""Offline P2 audit using only the numeric joint transforms and contact points."""
import sys
from pathlib import Path

if not __debug__:
    sys.exit("Run without -O")
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "research"))
# Bind local analysis modules before readout resolves its project root.
import readout
import ik
from recheck import start

ik.ASSETS = root / "calibration"
start()
