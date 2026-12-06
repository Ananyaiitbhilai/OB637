"""
Draws the model diagram for the paper: people, hiring, and the two forms of AI.
People and AI are drawn as simple icons. A novice is a young man with a
backpack, an experienced hire an older man with grey hair and a tie, the shared
AI coworker a robot, the personal assistant a speech bubble. The colour of a
person's top, or of an AI, shows whose way of working it follows.
Saves figures/fig33_model_diagram.png.  Run:  python3 make_model_diagram.py
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
LINK, BOX, SHADOW = "#dedcd3", "#cfcdc3", "#eceae3"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#9a9890"
TINT = {BLUE: "#eef4fc", ORANGE: "#fdf0ea"}
SKIN, HAIR_YOUNG, HAIR_STAFF, HAIR_OLD = "#e7bf9a", "#2b2622", "#6b4a35", "#b9b8b3"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5, "text.color": INK,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

S = 0.86          # icon scale
LOGO_DIR = os.environ.get("LOGO_DIR", os.path.join("figures", "logos"))


# ---------------- icons ----------------
def person(ax, xy, color, kind=None, s=S, z=5):
    """A person. The top they wear shows whose way of working they follow.
    kind: None (staff), 'novice' (a young man with a backpack) or
    'experienced' (an older man with grey hair, glasses and a tie)."""
    x, y = xy
    hair = {"novice": HAIR_YOUNG, "experienced": HAIR_OLD}.get(kind, HAIR_STAFF)
    # white halo so links do not touch the figure
    ax.add_patch(Wedge((x, y - 0.30 * s), 0.50 * s, 0, 180, fc=SURFACE, ec="none", zorder=z))
    ax.add_patch(Circle((x, y + 0.38 * s), 0.33 * s, fc=SURFACE, ec="none", zorder=z))
    if kind == "novice":                                   # backpack behind the shoulders
        ax.add_patch(FancyBboxPatch((x - 0.36 * s, y - 0.30 * s), 0.72 * s, 0.50 * s,
                                    boxstyle=f"round,pad=0,rounding_size={0.12 * s}", fc=INK2, ec="none", zorder=z + 1))
    # shoulders and top
    ax.add_patch(Wedge((x, y - 0.30 * s), 0.44 * s, 0, 180, fc=color, ec="none", zorder=z + 2))
    if kind == "novice":                                   # backpack straps
        for dx in (-1, 1):
            ax.plot([x + dx * 0.20 * s, x + dx * 0.24 * s], [y + 0.07 * s, y - 0.29 * s], color=INK2, lw=2.0,
                    solid_capstyle="butt", zorder=z + 3)
    if kind == "experienced":                              # collar and tie
        ax.add_patch(Polygon([(x - 0.13 * s, y + 0.13 * s), (x + 0.13 * s, y + 0.13 * s), (x, y - 0.08 * s)],
                             closed=True, fc=SURFACE, ec="none", zorder=z + 3))
        ax.add_patch(Polygon([(x - 0.035 * s, y + 0.10 * s), (x + 0.035 * s, y + 0.10 * s), (x + 0.06 * s, y - 0.20 * s),
                              (x, y - 0.29 * s), (x - 0.06 * s, y - 0.20 * s)], closed=True, fc=INK, ec="none", zorder=z + 4))
    # hair behind, then the face
    hy = y + (0.43 if kind != "experienced" else 0.40) * s
    hr = (0.29 if kind == "novice" else 0.27 if kind is None else 0.26) * s
    ax.add_patch(Circle((x, hy), hr, fc=hair, ec="none", zorder=z + 4))
    if kind == "novice":                                   # a tuft
        ax.add_patch(Circle((x + 0.12 * s, hy + 0.17 * s), 0.13 * s, fc=hair, ec="none", zorder=z + 4))
    ax.add_patch(Circle((x, y + 0.33 * s), 0.215 * s, fc=SKIN, ec="none", zorder=z + 5))
    if kind == "experienced":                              # glasses
        for dx in (-1, 1):
            ax.add_patch(Circle((x + dx * 0.085 * s, y + 0.35 * s), 0.062 * s, fc="none", ec=INK, lw=1.0, zorder=z + 6))
        ax.plot([x - 0.025 * s, x + 0.025 * s], [y + 0.35 * s, y + 0.35 * s], color=INK, lw=1.0, zorder=z + 6)


def robot(ax, xy, color, s=S, z=5):
    """The shared AI coworker."""
    x, y = xy
    w, h = 0.78 * s, 0.60 * s
    ax.plot([x, x], [y + h / 2, y + h / 2 + 0.16 * s], color=color, lw=2, zorder=z)
    ax.add_patch(Circle((x, y + h / 2 + 0.20 * s), 0.065 * s, fc=color, ec="none", zorder=z))
    for dx in (-1, 1):
        ax.add_patch(Rectangle((x + dx * (w / 2 + 0.02 * s) - 0.045 * s, y - 0.10 * s), 0.09 * s, 0.22 * s,
                               fc=color, ec="none", zorder=z))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.14 * s}",
                                fc=color, ec=SURFACE, lw=1.6, zorder=z + 1))
    for dx in (-1, 1):
        ax.add_patch(Circle((x + dx * 0.17 * s, y + 0.05 * s), 0.075 * s, fc=SURFACE, ec="none", zorder=z + 2))
    ax.plot([x - 0.12 * s, x + 0.12 * s], [y - 0.14 * s, y - 0.14 * s], color=SURFACE, lw=1.6, zorder=z + 2,
            solid_capstyle="round")


def bubble(ax, xy, color, s=S, z=9):
    """The personal assistant: a tile carrying the Claude mark in its own orange.
    The tile's border and tint show what the assistant has learned
    (blue = Firm A's way, grey = the default). Without the logo file it carries a plain spark."""
    x, y = xy
    w = h = 0.60 * s
    tint = {BLUE: "#e6f0fc", GREY: "#f0efea"}.get(color, "white")
    ax.add_patch(FancyBboxPatch((x - w / 2 - 0.04 * s, y - h / 2 - 0.04 * s), w + 0.08 * s, h + 0.08 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.17 * s}", fc=SURFACE, ec="none", zorder=z))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.15 * s}",
                                fc=tint, ec=color, lw=2.0, zorder=z + 1))
    mark = os.path.join(LOGO_DIR, "claude.png")
    if os.path.exists(mark):
        r = 0.21 * s
        ax.imshow(plt.imread(mark), extent=(x - r, x + r, y - r, y + r), zorder=z + 2, interpolation="lanczos")
        return
    r, q = 0.15 * s, 0.05 * s
    pts = []
    for k in range(8):
        a = math.radians(90 + 45 * k)
        rad = r if k % 2 == 0 else q
        pts.append((x + rad * math.cos(a), y + rad * math.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=z + 2))


def with_assistant(ax, xy, pcolor, acolor, kind=None):
    person(ax, xy, pcolor, kind)
    bubble(ax, (xy[0] + 0.56 * S, xy[1] + 0.62 * S), acolor)


# ---------------- layout helpers ----------------
def firm(ax, x0, y0, w, h, label, says=None, tint=None):
    ax.add_patch(FancyBboxPatch((x0 + 0.07, y0 - 0.09), w, h, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=SHADOW, ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=tint or "white", ec=BOX, lw=1.1, zorder=1))
    ax.text(x0 + 0.2, y0 + h + (0.66 if says else 0.2), label, fontsize=11, fontweight="bold", va="bottom", ha="left")
    if says:
        ax.text(x0 + 0.2, y0 + h + 0.2, says, fontsize=9.5, color=INK2, va="bottom", ha="left")


def ring(cx, cy, r, n, start=90):
    return [(cx + r * math.cos(math.radians(start + 360 * i / n)),
             cy + r * math.sin(math.radians(start + 360 * i / n))) for i in range(n)]


def links(ax, pts):
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=LINK, lw=0.9, zorder=2)


def arrow(ax, a, b, rad=0.0, color=INK2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=12, shrinkA=0, shrinkB=0))


def note(ax, x, y, text, ha="left", va="center", bold=False):
    ax.text(x, y, text, color=INK if bold else INK2, fontsize=9.5, ha=ha, va=va, linespacing=1.25,
            fontweight="bold" if bold else "normal")


def title(ax, text):
    ax.text(0, 9.8, text, fontsize=12.5, fontweight="bold", va="top")


fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.6))
for ax in axes.ravel():
    ax.set_xlim(0, 10); ax.set_ylim(0.4, 10); ax.set_aspect("equal"); ax.axis("off")

# ---------------- a. people and hiring ----------------
ax = axes[0, 0]
title(ax, "a. People and hiring")
firm(ax, 0.3, 2.9, 4.3, 4.3, "Firm A", "says it decides together")
firm(ax, 6.0, 2.9, 3.7, 4.3, "Firm C", "says people decide alone")
A = ring(2.45, 5.0, 1.42, 6, start=0)       # 0 right, 4 lower left, 5 lower right
C = ring(7.85, 5.0, 1.22, 5, start=180)     # 0 left
links(ax, A); links(ax, C)
for i, p in enumerate(A):
    person(ax, p, ORANGE if i == 0 else BLUE, "experienced" if i == 0 else ("novice" if i == 4 else None))
for p in C:
    person(ax, p, ORANGE)
arrow(ax, (5.95, 5.05), (A[0][0] + 0.62, 5.05))
note(ax, 5.25, 8.85, "experienced hire:\nbrings another firm's habit", ha="center")
ax.plot([5.25, 5.25], [8.35, 5.2], color=MUTED, lw=0.8, zorder=3)
arrow(ax, (A[4][0], 1.75), (A[4][0], A[4][1] - 0.42))
note(ax, 0.15, 1.1, "novice: starts at the\nfirm's stated culture")
arrow(ax, (A[5][0] + 0.25, A[5][1] - 0.38), (4.55, 1.9), rad=-0.15)
note(ax, 4.8, 1.5, "people who fit least\nleave most often")

# ---------------- b. shared AI coworker ----------------
ax = axes[0, 1]
title(ax, "b. AI coworker")
firm(ax, 0.3, 2.9, 9.4, 4.7, "Firm A")
B = ring(3.05, 5.25, 1.65, 7)
links(ax, B)
ai = (5, 6)
for i, p in enumerate(B):
    if i in ai:
        robot(ax, p, BLUE)
    else:
        person(ax, p, BLUE)
mem = (7.75, 5.25)
ax.add_patch(FancyBboxPatch((mem[0] - 1.3, mem[1] - 0.62), 2.6, 1.24, boxstyle="round,pad=0,rounding_size=0.2",
                            fc=TINT[BLUE], ec=BLUE, lw=1.3, zorder=3))
ax.text(mem[0], mem[1], "one memory,\nkept by the firm", ha="center", va="center", fontsize=9.5, zorder=4)
for i in ai:
    ax.plot([B[i][0] + 0.45, mem[0] - 1.3], [B[i][1], mem[1]], color=BLUE, lw=1.2, ls=(0, (3, 2)), zorder=3)
note(ax, 0.45, 1.75, "The AI holds seats. People can pick it as a colleague,\nand it never leaves. It learns from everyone in the firm.")


# ---------------- c and d. personal assistants ----------------
def assistants(ax, text, moves):
    title(ax, text)
    firm(ax, 0.3, 2.9, 6.2, 4.9, "Firm A")
    c = (3.3, 5.2)
    P = ring(c[0], c[1], 1.5, 5, start=90)
    links(ax, P)
    new = 4
    for i, p in enumerate(P):
        with_assistant(ax, p, BLUE, GREY if (moves and i == new) else BLUE, "novice" if i == new else None)
    tip = (P[new][0] + 0.50 * S + 0.3, P[new][1] + 0.62 * S)
    gone = (8.55, 5.8)
    arrow(ax, (6.6, 5.8), (gone[0] - 0.6, gone[1]))
    if moves:
        with_assistant(ax, gone, BLUE, BLUE)
        note(ax, gone[0] + 0.1, gone[1] + 1.55, "takes the trained\nAI assistant along", ha="center")
        note(ax, 6.7, 3.6, "novice gets a new AI\nassistant at the default", bold=True)
        note(ax, 0.45, 1.75, "Each newcomer starts beside an AI assistant\nthat does not know the firm.")
    else:
        person(ax, gone, BLUE)
        note(ax, 6.7, 3.6, "novice takes over the AI\nassistant the leaver trained", bold=True)
        note(ax, 0.45, 1.75, "Each newcomer starts beside an AI assistant\nthat already works the firm's way.")
    note(ax, gone[0], gone[1] - 0.72, "leaves", ha="center")
    ax.plot([tip[0], 6.65], [tip[1] - 0.1, 3.95], color=MUTED, lw=0.8, zorder=3)


assistants(axes[1, 0], "c. AI assistant, handed on", moves=False)
assistants(axes[1, 1], "d. AI assistant, moves with the person", moves=True)

for ax in axes.ravel():
    ax.set_xlim(0, 10); ax.set_ylim(0.4, 10); ax.set_aspect("equal")

# ---------------- key ----------------
# Optional logos: put image files named claude.png, devin.png and viktor.png in
# figures/logos/ (or the folder named in LOGO_DIR) and they replace the product names.


def logos(kax, names, x, y, h=3.4, gap=1.0):
    """Draw each product's logo followed by its name, side by side from x.
    A product with no logo file gets its name only. Returns False if no file exists."""
    paths = {n: os.path.join(LOGO_DIR, n + ".png") for n in names}
    if not any(os.path.exists(p) for p in paths.values()):
        return False
    for name in names:
        if os.path.exists(paths[name]):
            img = plt.imread(paths[name])
            w = h * img.shape[1] / img.shape[0]
            kax.imshow(img, extent=(x, x + w, y - h / 2, y + h / 2), zorder=20, aspect="auto", interpolation="lanczos")
            x += w + 0.6
        t = kax.text(x, y, name.capitalize(), va="center", ha="left", fontsize=9.3, color=INK2)
        x += 0.95 * len(name) + 1.2 + gap
    return True


kax = fig.add_axes([0.03, 0.008, 0.94, 0.085]); kax.axis("off")
ks, y = 5.0, 5.6
entries = [(lambda x: person(kax, (x, y), BLUE, s=ks), "works\nFirm A's way", None),
           (lambda x: person(kax, (x, y), ORANGE, s=ks), "works\nFirm C's way", None),
           (lambda x: person(kax, (x, y), BLUE, "novice", s=ks), "novice", None),
           (lambda x: person(kax, (x, y), ORANGE, "experienced", s=ks), "experienced\nhire", None),
           (lambda x: robot(kax, (x, y + 0.3), BLUE, s=ks), "AI coworker\n(e.g. Devin, Viktor)", ("devin", "viktor")),
           (lambda x: bubble(kax, (x, y + 0.2), BLUE, s=ks * 1.3), "AI assistant\n(e.g. Claude)", None),
           (lambda x: bubble(kax, (x, y + 0.2), GREY, s=ks * 1.3), "AI assistant at\nthe default", None)]
xs = [5, 26, 47, 62, 84, 114, 142]
for x, (draw, lab, marks) in zip(xs, entries):
    draw(x)
    if marks and logos(kax, marks, x + 4.6, y - 2.0):
        kax.text(x + 4.6, y + 1.9, lab.split("\n")[0], va="center", ha="left", fontsize=9.3, color=INK2)
    else:
        kax.text(x + 4.6, y, lab, va="center", ha="left", fontsize=9.3, color=INK2, linespacing=1.2)
kax.set_xlim(0, 163); kax.set_ylim(0, 12.2); kax.set_aspect("auto")

fig.subplots_adjust(left=0.03, right=0.97, top=0.985, bottom=0.1, wspace=0.08, hspace=0.04)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig33_model_diagram.png", dpi=170)
print("wrote figures/fig33_model_diagram.png")
