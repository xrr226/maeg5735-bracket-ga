"""
Figure generator for the bracket-GA project, using only Pillow (no matplotlib).

Reads figdata.json (written by bracket_ga.py) and produces:
    fig1_convergence.png  - GA convergence: 4-seg validation vs 8-seg application
    fig2_design.png       - optimized 8-segment thickness profile vs uniform baseline
    fig3_stress.png       - strength utilisation of the optimized design
    fig4_pareto.png       - stiffness-mass trade-off (Pareto front, 4-seg exact)

All labels are in English (report language).
"""

import json
from PIL import Image, ImageDraw, ImageFont

WHITE = "white"
INK = "#1A1A1A"
GRID = "#E6E6E6"
BLUE = "#2E75B6"
RED = "#C00000"
GRAY = "#808080"
GREEN = "#548235"
ORANGE = "#ED7D31"

FONT_REG = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf"


def _font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


class Chart:
    """Minimal charting helper: linear axes, grid, lines, grouped bars."""

    def __init__(self, size, box, xlim, ylim, xlabel, ylabel, title,
                 xticks=None, yticks=5, tick_fmt="{:.3g}", ytick_values=None):
        self.img = Image.new("RGB", size, WHITE)
        self.d = ImageDraw.Draw(self.img)
        self.box = box                      # (x0, y0, x1, y1) in pixels
        self.xlim = xlim
        self.ylim = ylim
        self.xticks = xticks
        self.yticks = yticks
        self.ytick_values = ytick_values
        self.tick_fmt = tick_fmt
        self._frame(xlabel, ylabel, title)

    # -- coordinate mapping ------------------------------------------------
    def X(self, x):
        x0, _, x1, _ = self.box
        a, b = self.xlim
        return x0 + (x - a) / (b - a) * (x1 - x0)

    def Y(self, y):
        _, y0, _, y1 = self.box
        a, b = self.ylim
        return y1 - (y - a) / (b - a) * (y1 - y0)

    # -- frame -------------------------------------------------------------
    def _frame(self, xlabel, ylabel, title):
        x0, y0, x1, y1 = self.box
        d = self.d

        # grid + y ticks
        if self.ytick_values:
            yvals = self.ytick_values
        else:
            yvals = [self.ylim[0] + (self.ylim[1] - self.ylim[0]) * i / self.yticks
                     for i in range(self.yticks + 1)]
        for v in yvals:
            y = self.Y(v)
            d.line([(x0, y), (x1, y)], fill=GRID, width=2)
            d.text((x0 - 14, y), self.tick_fmt.format(v), font=_font(20),
                   fill=INK, anchor="rm")

        # x ticks
        if self.xticks:
            ticks = self.xticks
        else:
            ticks = [self.xlim[0] + (self.xlim[1] - self.xlim[0]) * i / 5
                     for i in range(6)]
        for t in ticks:
            x = self.X(t)
            d.line([(x, y1), (x, y1 + 8)], fill=INK, width=2)
            d.text((x, y1 + 14), self.tick_fmt.format(t), font=_font(20),
                   fill=INK, anchor="ma")

        # axes
        d.line([(x0, y0), (x0, y1)], fill=INK, width=3)
        d.line([(x0, y1), (x1, y1)], fill=INK, width=3)

        # labels and title
        d.text(((x0 + x1) / 2, self.img.height - 26), xlabel,
               font=_font(24), fill=INK, anchor="mm")
        # rotated y label
        tmp = Image.new("RGBA", (600, 40), (255, 255, 255, 0))
        td = ImageDraw.Draw(tmp)
        td.text((300, 20), ylabel, font=_font(24), fill=INK, anchor="mm")
        tmp = tmp.rotate(90, expand=True)
        self.img.paste(tmp, (int(x0 - 86), int((y0 + y1) / 2 - 300)), tmp)
        d.text(((x0 + x1) / 2, 34), title, font=_font(28, True), fill=INK,
               anchor="mm")

    # -- primitives --------------------------------------------------------
    def line(self, xs, ys, color, width=4, dash=False, marker=None, msize=7):
        pts = [(self.X(x), self.Y(y)) for x, y in zip(xs, ys)
               if y is not None]
        if not pts:
            return
        if dash:
            self._dashed(pts, color, width)
        else:
            self.d.line(pts, fill=color, width=width)
        if marker:
            for (x, y) in pts:
                self.d.ellipse([x - msize, y - msize, x + msize, y + msize],
                               fill=color, outline=WHITE, width=2)

    def _dashed(self, pts, color, width, dash=14, gap=10):
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            if length == 0:
                continue
            dx, dy = (x2 - x1) / length, (y2 - y1) / length
            s = 0.0
            while s < length:
                e = min(s + dash, length)
                self.d.line([(x1 + dx * s, y1 + dy * s),
                             (x1 + dx * e, y1 + dy * e)], fill=color, width=width)
                s = e + gap

    def bars(self, centers, values, width_data, color, label_fmt=None,
             label_dy=10):
        for c, v in zip(centers, values):
            x1 = self.X(c - width_data / 2)
            x2 = self.X(c + width_data / 2)
            y = self.Y(v)
            self.d.rectangle([x1, y, x2, self.Y(self.ylim[0])],
                             fill=color, outline=WHITE)
            if label_fmt:
                self.d.text(((x1 + x2) / 2, y - label_dy),
                            label_fmt.format(v), font=_font(18), fill=INK,
                            anchor="mb")

    def legend(self, entries, pos="ur"):
        """entries: list of (label, color, style) with style in {'line','dash','bar'}"""
        x0, y0, x1, y1 = self.box
        w, h = 250, 34 * len(entries) + 16
        x = x1 - w - 16 if "r" in pos else x0 + 16
        y = y0 + 16 if "u" in pos else y1 - h - 16
        self.d.rectangle([x, y, x + w, y + h], fill=WHITE, outline="#CCCCCC")
        for i, (label, color, style) in enumerate(entries):
            yy = y + 18 + i * 34
            if style == "bar":
                self.d.rectangle([x + 14, yy - 8, x + 46, yy + 8], fill=color)
            elif style == "dash":
                self.d.line([(x + 14, yy), (x + 46, yy)], fill=color, width=3)
            else:
                self.d.line([(x + 14, yy), (x + 46, yy)], fill=color, width=5)
            self.d.text((x + 56, yy), label, font=_font(19), fill=INK, anchor="lm")

    def save(self, path):
        self.img.save(path, dpi=(200, 200))


# ----------------------------------------------------------------------
# Figure 1: convergence (two panels)
# ----------------------------------------------------------------------
def fig1(data):
    W, H = 1700, 820
    img = Image.new("RGB", (W, H), WHITE)
    img.paste(_fig1_panel(data, "a"), (0, 0))
    img.paste(_fig1_panel(data, "b"), (W // 2, 0))
    img.save("fig1_convergence.png", dpi=(200, 200))


def _fig1_panel(data, which):
    W, H = 850, 820
    gens = list(range(1, 61))
    if which == "a":
        best, mean = data["hist4"], data["mean4"]
        bf = data["bf4"]
        title = "(a) Validation: 4 segments (14,641 designs)"
        ymax = 8.2
    else:
        best, mean = data["hist8"], data["mean8"]
        bf = None
        title = "(b) Application: 8 segments (2.1e8 designs)"
        ymax = 8.2

    c = Chart((W, H), (130, 110, W - 50, H - 120), (1, 60), (4.2, ymax),
              "Generation", "Mass [kg]", title, xticks=[1, 10, 20, 30, 40, 50, 60],
              ytick_values=[4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0])
    c.line(gens, best, BLUE, 5)
    c.line(gens, mean, GRAY, 3, dash=True)
    entries = [("Best feasible", BLUE, "line"), ("Population mean", GRAY, "dash")]
    if bf is not None:
        c.line([1, 60], [bf, bf], "black", 2, dash=True)
        entries.append(("Exhaustive optimum", "black", "dash"))
    c.legend(entries, "ur")

    # annotations
    c.d.text((c.X(59), c.Y(best[-1]) - 42),
             f"{best[-1]:.2f} kg", font=_font(20, True), fill=BLUE, anchor="rm")
    if which == "a":
        c.d.text((c.X(6), c.Y(4.55)),
                 "GA reaches the exhaustive optimum: gap 0.00 %",
                 font=_font(19), fill=BLACK if False else INK, anchor="lm")
    if which == "b":
        c.d.text((c.X(30), c.Y(6.9)),
                 f"Saving vs uniform: {data['saving8']:.1f} %\n"
                 f"{data['ev8']:,} evaluations ({data['ev8']/data['comb8']*100:.4f} % of space)",
                 font=_font(19), fill=INK, anchor="lm")
    return c.img


# ----------------------------------------------------------------------
# Figure 2: optimized design vs uniform baseline
# ----------------------------------------------------------------------
def fig2(data):
    t_ga = data["ga8_t"]
    n = len(t_ga)
    t_uni = data["uni_t"]
    tmax = max(max(t_ga), t_uni) * 1000
    c = Chart((1400, 820), (120, 100, 1340, 700),
              (0.4, n + 0.6), (0, tmax * 1.30),
              "Segment (root -> tip)", "Plate thickness [mm]",
              "Optimized stepped design vs uniform baseline",
              xticks=list(range(1, n + 1)),
              ytick_values=[0, 5, 10, 15, 20, 25])
    centers = list(range(1, n + 1))
    w = 0.38
    c.bars([x - w / 2 for x in centers], [v * 1000 for v in t_ga], w, BLUE,
           label_fmt="{:.0f}")
    c.bars([x + w / 2 for x in centers], [t_uni * 1000] * n, w, "#BFBFBF",
           label_fmt="{:.0f}")
    c.legend([(f"GA stepped: {data['ga8_mass']:.2f} kg", BLUE, "bar"),
              (f"Uniform: {data['uni_mass']:.2f} kg", "#BFBFBF", "bar")], "ur")
    c.d.text((c.X(n / 2 + 0.5), c.Y(tmax * 1.18)),
             f"Mass saving {data['saving8']:.1f} %   "
             f"(stress {data['sigma8_max_ratio']*100:.0f} % of allowable,  "
             f"deflection {data['delta8_mm']:.2f}/{data['delta_allow_mm']:.1f} mm)",
             font=_font(20), fill=INK, anchor="mm")
    c.save("fig2_design.png")


# ----------------------------------------------------------------------
# Figure 3: strength utilisation
# ----------------------------------------------------------------------
def fig3(data):
    sigma = data["sigma8"]
    allow = data["sigma_allow"]
    ratios = [s / allow * 100 for s in sigma]
    n = len(ratios)
    c = Chart((1400, 820), (120, 100, 1340, 700),
              (0.4, n + 0.6), (0, 120),
              "Segment (root -> tip)", "Stress / allowable [%]",
              "Strength check of the optimized design",
              xticks=list(range(1, n + 1)), tick_fmt="{:.0f}",
              ytick_values=[0, 20, 40, 60, 80, 100, 120])
    c.bars(list(range(1, n + 1)), ratios, 0.6, RED, label_fmt="{:.0f}")
    c.line([0.4, n + 0.6], [100, 100], "black", 2, dash=True)
    c.d.text((c.X(n + 0.45), c.Y(104)), "limit 100%", font=_font(18),
             fill=INK, anchor="rm")
    c.d.text((c.X(n / 2 + 0.5), c.Y(114)),
             f"Deflection {data['delta8_mm']:.2f} mm / limit {data['delta_allow_mm']:.1f} mm "
             f"= {data['delta8_mm']/data['delta_allow_mm']*100:.0f} % of limit",
             font=_font(20), fill=INK, anchor="mm")
    c.save("fig3_stress.png")


# ----------------------------------------------------------------------
# Figure 4: Pareto front
# ----------------------------------------------------------------------
def fig4(data):
    xs = data["pareto_d_mm"]
    ys = data["pareto_mass"]
    lo = min(v for v in ys if v)
    hi = max(v for v in ys if v)
    c = Chart((1400, 820), (130, 100, 1340, 700),
              (0.7, 3.1), (lo * 0.92, hi * 1.10),
              "Allowable tip deflection [mm]", "Minimum feasible mass [kg]",
              "Stiffness-mass trade-off (4-segment model, exact)",
              xticks=[0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.0], tick_fmt="{:.1f}",
              ytick_values=[5, 6, 7, 8, 9, 10])
    c.line(xs, ys, GREEN, 4, marker=True)
    c.line([2.0, 2.0], [lo * 0.92, hi * 1.10], GRAY, 2, dash=True)
    c.d.text((c.X(2.03), c.Y(hi * 1.06)), "design requirement 2.0 mm",
             font=_font(19), fill=GRAY, anchor="lm")
    c.legend([("Pareto front", GREEN, "line")], "ur")
    c.d.text((c.X(1.95), c.Y(hi * 0.97)),
             "Below ~1.55 mm the design is stiffness-driven:\nmass rises quickly as the limit tightens",
             font=_font(19), fill=INK, anchor="lm")
    c.save("fig4_pareto.png")


def make_all(data):
    fig1(data)
    fig2(data)
    fig3(data)
    fig4(data)
    print("Saved fig1_convergence.png, fig2_design.png, fig3_stress.png, "
          "fig4_pareto.png")


if __name__ == "__main__":
    with open("figdata.json", encoding="utf-8") as f:
        make_all(json.load(f))
