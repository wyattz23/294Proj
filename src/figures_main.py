"""Re-render the figures that appear in the main text at the width they are
displayed at, so their fonts land at the intended point size on the page.

The paper's \\textwidth is 6.3 in (ACL two-column).  figures.py draws at 9-12 in
and LaTeX then scales the PNG down, which shrinks 9 pt tick labels to 4-5 pt.
Here we patch plt.subplots so every figure is drawn at the final width, and set
the font sizes we actually want on the page.

Usage: python -I src/figures_main.py <projdir> <outdir> [width_in]
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = float(sys.argv[3]) if len(sys.argv) > 3 else 6.3
sys.argv = sys.argv[:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figures as F  # reads sys.argv[1:3] for PROJ, OUT

_orig = plt.subplots


_H = os.environ.get("HEIGHT")


def subplots(*a, **k):
    fs = k.get("figsize")
    if fs:
        h = float(_H) if _H else TARGET * fs[1] / fs[0]
        k["figsize"] = (TARGET, h)
    return _orig(*a, **k)


plt.subplots = subplots
_B = float(os.environ.get("BASE", "7.5"))
plt.rcParams.update({
    "font.size": _B, "axes.titlesize": _B + 0.5, "axes.labelsize": _B,
    "xtick.labelsize": _B - 0.7, "ytick.labelsize": _B - 0.7, "legend.fontsize": _B - 0.7,
    "figure.dpi": 220, "savefig.dpi": 220,
})

# Long one-line suptitles do not wrap, and bbox="tight" then widens the canvas
# past the target width; wrap them and set a size that suits the page.
import textwrap
from matplotlib.figure import Figure

_sup = Figure.suptitle


def suptitle(self, t, **k):
    # In the paper the LaTeX caption does this job; a bold banner inside the
    # figure only collides with the panel titles.
    return None


Figure.suptitle = suptitle

# figures.py hard-codes a few font sizes for the 10-12 in drawing width; cap them
# so nothing is set larger than the page's figure.
from matplotlib.axes import Axes

CAP = float(os.environ.get("CAP", "6.8")) if (os := __import__("os")) else 6.8


def _cap(fn):
    def wrapped(*a, **k):
        if "fontsize" in k and isinstance(k["fontsize"], (int, float)):
            k["fontsize"] = min(k["fontsize"], CAP)
        return fn(*a, **k)
    return wrapped


for _n in ("text", "set_xticklabels", "set_yticklabels", "legend", "set_title",
           "set_xlabel", "set_ylabel", "annotate"):
    setattr(Axes, _n, _cap(getattr(Axes, _n)))

df = F.load_results()
import os
only = os.environ.get("ONLY", "157")
if "1" in only: F.fig1()
if "5" in only: F.fig5()
if "7" in only: F.fig7()
print("done", TARGET)
