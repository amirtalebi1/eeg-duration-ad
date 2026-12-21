
import paper_style2 as _b

THEMES, FONT = _b.THEMES, _b.FONT
dur_colors = _b.dur_colors
PANEL_LABELS = True          # set to False to omit panel letters everywhere
_pending = []

def apply(name):
    _pending.clear()
    return _b.apply(name)

def panel_label(ax, letter, dx=None, dy=None):
    if PANEL_LABELS:
        _pending.append((ax, letter))

def finalize_labels(fig):
    mine = [(a, l) for a, l in _pending if a.figure is fig]
    if not mine:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    upper = _b._current.get("case") == "upper"
    for ax, letter in mine:
        bb = ax.get_tightbbox(r).transformed(inv)
        fig.text(bb.x0, bb.y1 + 0.004, letter.upper() if upper else letter.lower(),
                 fontsize=8, fontweight="bold", ha="left", va="bottom")
    _pending[:] = [(a, l) for a, l in _pending if a.figure is not fig]
