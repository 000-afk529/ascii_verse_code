"""rose_for_you.py - a gift box floats down, opens, and a red rose grows out of it, blooms,
lets its petals fall, and the petals spell "for you". Drawn live in your terminal in colour
letters. Loops every 18 seconds. Ctrl+C to stop.

    python rose_for_you.py
    python rose_for_you.py "your words"

Needs: numpy, Pillow, and a terminal with true colour."""
import math
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DURATION, D = 18.0, 5.2                   # seconds, camera distance
FPS = 24
F = 620.0                                 # focal length (px of the original 720 px wide frame)
BASE_COLS, BASE_ROWS = 120, 69            # the grid the scene was made for
CW, CH = 6, 11                            # one letter cell of that grid, in px
RAMP = " .'`,:;-~i!l+rcvxzXYUJCLQ0OZmwqpdbkhao#MW&8%B@$"   # dark -> bright
CHAR_ASPECT = 1.83                        # a letter is about this much taller than wide

LIGHT = None                              # set below, after unit()
GOLD, VIOLET, GREEN = np.array([1, .78, .22]), np.array([.5, .18, .85]), np.array([.1, .85, .3])
RED_DARK, RED_LIGHT = np.array([.2, 0, .03]), np.array([1, .12, .2])
YREST, YBOT, YHEAD = -1.2, -1.1, .9       # box rest height, stem base, flower height


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_axis(axis, a):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


LIGHT = unit([-.5, .8, -.6])
BOXLIGHT = unit([-.9, 1.0, -.15])         # a different light so the box faces differ
rng = np.random.default_rng(2)

# ---- the rose: petals on a golden-angle spiral, innermost first
PN, NU, NW = 24, 22, 16
fr = np.arange(PN) / (PN - 1)
theta = np.arange(PN) * 2.39996
size = .34 + .66 * fr
u = np.linspace(0, 1, NU)[None, :, None]
w = np.linspace(-1, 1, NW)[None, None, :]
width = np.sin(np.pi * (.1 + .8 * u)) ** .6
tint = .85 + .3 * rng.random(PN)
rhat = np.stack([np.cos(theta), 0 * theta, np.sin(theta)], -1)
that = np.stack([-np.sin(theta), 0 * theta, np.cos(theta)], -1)
yhat = np.array([0, 1, 0])
FALLERS = np.arange(PN - 8, PN)           # the eight outer petals drift away
AXES = [unit(rng.normal(size=3)) for _ in FALLERS]


def rose(b, scale, psi, head, t):
    """petal surface points and their colours for bloom 0..1"""
    op = ease((b - .08 - .72 * (1 - fr)) / .3)               # outer petals open first
    phi = np.radians(6 + 12 * fr + op * (14 + 30 * fr))
    curl = (op * (.1 + .75 * fr))[:, None, None]
    Lp, Wm = (.95 * size)[:, None, None], (.62 * size)[:, None, None]
    a, h = w * width * Wm, u * Lp
    n = curl * u ** 3 * Lp - .25 * a ** 2 / Wm * (1 - .6 * op)[:, None, None]
    d = np.cos(phi)[:, None] * yhat + np.sin(phi)[:, None] * rhat    # along the petal
    nn = np.cos(phi)[:, None] * rhat - np.sin(phi)[:, None] * yhat   # out of the petal
    base = (.02 + .22 * fr)[:, None] * rhat + (.3 * (1 - fr))[:, None] * yhat
    sl = (slice(None), None, None)
    pos = (base[sl] + that[sl] * a[..., None] + d[sl] * h[..., None] + nn[sl] * n[..., None])
    R = rot_x(-.6) @ rot_y(psi)                              # spin, then tip toward us
    pos = (pos * scale) @ R.T + head
    fade = np.ones(PN)
    for j, i in enumerate(FALLERS):                           # outer petals let go
        tau = t - (11.9 + .25 * j)
        if tau > 0:
            c = pos[i].mean((0, 1))
            pos[i] = (pos[i] - c) @ rot_axis(AXES[j], (2 + j % 3) * tau).T + c \
                + [.35 * math.sin(1.7 * tau + j), -(.5 * tau + .55 * tau ** 2),
                   .25 * math.cos(1.3 * tau + j)]
            fade[i] = 1 - ease((tau - 1.6) / 1.0)
    nrm = np.cross(np.gradient(pos, axis=2), np.gradient(pos, axis=1))
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
    lam = np.abs(nrm @ LIGHT)
    col = (RED_DARK + (RED_LIGHT - RED_DARK) * (u ** 1.4)[..., None]) * tint[:, None, None, None]
    deep = (.3 + .7 * fr ** .6)[:, None, None, None]               # the heart is darker
    rim = (abs(w) > .75) * (u > .3) * .7 + (u > .9) * .6             # lit petal edges
    col = (col * (.2 + 1.05 * lam)[..., None] * deep
           + np.array([1, .45, .5]) * rim[..., None] * (.5 + .5 * lam)[..., None])
    return pos.reshape(-1, 3), (col * fade[:, None, None, None]).reshape(-1, 3)


# ---- the gift box: body, lid, bow
def faces(half, y0, y1, top, bottom, n=20):
    g = np.linspace(-half, half, n)
    A, Y = np.meshgrid(g, np.linspace(y0, y1, max(5, int(n * (y1 - y0) / (2 * half)))))
    full = lambda v: np.full_like(A, v)
    fs = [((A, Y, full(half)), (0, 0, 1)), ((A, Y, full(-half)), (0, 0, -1)),
          ((full(half), Y, A), (1, 0, 0)), ((full(-half), Y, A), (-1, 0, 0))]
    X, Z = np.meshgrid(g, g)
    if top:
        fs.append(((X, np.full_like(X, y1), Z), (0, 1, 0)))
    if bottom:
        fs.append(((X, np.full_like(X, y0), Z), (0, -1, 0)))
    P = np.concatenate([np.stack([f[0][0].ravel(), f[0][1].ravel(), f[0][2].ravel()], -1) for f in fs])
    near = lambda v, lo, hi: (np.abs(v - lo) < .08) | (np.abs(v - hi) < .08)
    edge = (near(P[:, 0], -half, half).astype(int) + near(P[:, 1], y0, y1) + near(P[:, 2], -half, half)) >= 2
    N = np.concatenate([np.tile(f[1], (f[0][0].size, 1)) for f in fs]).astype(float)
    return P, N, edge


def ribbon(P, N):
    band = (np.abs(P[:, 0]) < .1) & (np.abs(N[:, 2]) > .5)
    band |= (np.abs(P[:, 2]) < .1) & (np.abs(N[:, 0]) > .5)
    band |= ((np.abs(P[:, 0]) < .1) | (np.abs(P[:, 2]) < .1)) & (N[:, 1] > .5)
    return band


def bow():
    """two loops and a knot, as three separate pieces"""
    th = np.linspace(0, 2 * np.pi, 110)
    loop = lambda sx: np.concatenate([np.stack([sx * (.3 + .26 * np.cos(th)) + sx * 0.02 * k,
                                                .86 + .17 * np.sin(th), 0 * th + .03 * k], -1)
                                      for k in (-1, 0, 1)])
    ball = rng.normal(size=(60, 3))
    ball = .11 * ball / np.linalg.norm(ball, axis=1, keepdims=True) + [0, .88, 0]
    return [loop(-1), loop(1), ball]


BODY_P, BODY_N, BODY_E = faces(.85, -.45, .45, True, True)
LID_P, LID_N, LID_E = faces(.92, .42, .8, True, False)
BOW = bow()
BOW_V = [unit([-1, .9, .2]), unit([1, .9, -.2]), unit([0, 1.4, .5])]
SPARKS = rng.normal(size=(80, 3))


def box_y(t):
    return 4.6 + (YREST - 4.6) * (1 - (1 - ease(t / 2.8)) ** 3)     # floats down, slows


def gift(t):
    R = rot_x(-.5) @ rot_y(.8 + .5 * t)
    out_p, out_c = [], []
    fade = 1 - ease((t - 5.2) / 2.2)                                 # dissolves into the stem

    def add(P, N, E, tint_):
        lam = np.clip((N @ R.T) @ BOXLIGHT, 0, 1)
        gold = ribbon(P, N)
        col = np.where(gold[:, None], GOLD * (.3 + .9 * lam[:, None]),
                       VIOLET * (.12 + 1.1 * lam[:, None]))
        col = np.where(E[:, None], np.maximum(col, .5) * 1.2 + .15, col) * tint_
        out_p.append(1.25 * P @ R.T + [0, box_y(t), 0]), out_c.append(col)

    add(BODY_P, BODY_N, BODY_E, fade)
    lt = t - 3.4                                                     # the lid lifts off
    lift, tilt = 1.4 * ease(lt / 1.4), .5 * ease(lt / 1.6)
    c, s = math.cos(tilt), math.sin(tilt)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    lid = (LID_P - [0, .6, 0]) @ Rz.T + [1.2 * ease(lt / 1.6), .6 + lift, 0]
    add(lid, LID_N @ Rz.T, LID_E, fade * (1 - ease((t - 4.2) / 1.2)))
    for piece, v in zip(BOW, BOW_V):                                 # bow flies off
        bt = max(t - 3.2, 0)
        p = piece + v * 1.6 * bt ** 1.5
        out_p.append(1.25 * p @ R.T + [0, box_y(t), 0])
        out_c.append(np.tile(GOLD * 1.1 * (1 - ease(bt / 1.3)), (len(p), 1)))
    return out_p, out_c


def trail(t):
    """gold sparks shed while the box floats down"""
    s = np.arange(80) / 80 * 2.8
    age = t - s
    ok = (age > 0) & (age < 1.1)
    p = np.stack([SPARKS[:, 0] * .35 * age, box_y(s) + .3 - age * .5 + SPARKS[:, 1] * .15,
                  SPARKS[:, 2] * .2], -1)
    return p[ok], np.tile(GOLD, (ok.sum(), 1)) * (1 - age[ok] / 1.1)[:, None]


# ---- stem and leaves
def tip(g):
    return np.array([.16 * math.sin(2.4 * g), YBOT + g * (YHEAD - YBOT), 0.])


def stem(g, fade):
    v = np.linspace(0, 1, 90)[:, None] * g
    ph = np.linspace(0, 2 * np.pi, 7)[None, :]
    c = np.stack([.16 * np.sin(2.4 * v), YBOT + v * (YHEAD - YBOT), 0 * v], -1)
    ring = .045 * np.stack([np.cos(ph), 0 * ph, np.sin(ph)], -1)
    nrm = np.stack([np.cos(ph), 0 * ph, np.sin(ph)], -1)
    col = GREEN * (.25 + .8 * np.clip(nrm @ LIGHT, 0, 1))[..., None] * fade
    return (c + ring).reshape(-1, 3), np.broadcast_to(col, (90, 7, 3)).reshape(-1, 3)


def leaf(v_at, side, grow, fade):
    if grow <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    lu, lw = np.meshgrid(np.linspace(0, 1, 16), np.linspace(-1, 1, 9), indexing="ij")
    base = tip(v_at)
    h, a = lu * .9 * grow, lw * .22 * grow * np.sin(np.pi * lu) ** .8
    p = np.stack([base[0] + side * .8 * h, base[1] + .45 * h - .35 * h ** 2, a], -1).reshape(-1, 3)
    col = GREEN * (.3 + .45 * lu.reshape(-1, 1)) * (.7 + .3 * np.abs(lw.reshape(-1, 1))) * fade
    return p, col


def bold_font(px):
    for path in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Monaco.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consolab.ttf",
                 "C:/Windows/Fonts/consola.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, px, index=1)
            except OSError:
                return ImageFont.truetype(path, px)
    return ImageFont.load_default(size=px)


class Scene:
    """everything that depends on the size of the letter grid"""

    def __init__(self, msg, cols, rows):
        self.msg, self.cols, self.rows = msg, cols, rows
        self.k = cols / BASE_COLS                                    # how much bigger or smaller than the original grid
        r = np.random.default_rng(3)
        n = max(10, int(90 * self.k * self.k))
        self.stars = np.zeros((rows, cols))
        self.stars[r.integers(0, rows, n), r.integers(0, cols, n)] = r.uniform(.3, 1, n)
        self.phase = r.uniform(0, 6.3, (rows, cols))
        self.jitter = r.uniform(-1.2, 1.2, (rows, cols))
        # the words, as a mask on the grid
        W, H = BASE_COLS * CW, BASE_ROWS * CH
        px = 150
        for _ in range(2):
            font = bold_font(px)
            px = int(px * min(1, 620 / font.getlength(msg)))
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).text((W / 2, H * .5), msg, font=font, fill=255, anchor="mm")
        cov = np.asarray(mask.resize((cols, rows), Image.BOX)) / 255
        rr = np.random.default_rng(2)
        cells = np.argwhere(cov > .35)
        self.cells = cells[rr.permutation(len(cells))]
        m = len(self.cells)
        self.launch = 12.6 + 1.5 * rr.random(m)
        self.start = np.array([25. * rows / BASE_ROWS, 60. * self.k]) + rr.normal(size=(m, 2)) * [4 * self.k, 8 * self.k]
        self.swirl = rr.normal(size=m) * 12 * self.k
        self.rise = (10 + 14 * rr.random(m)) * self.k
        halo = np.zeros_like(cov, bool)
        solid = cov > .35
        for dr in (-1, 0, 1):
            for dc in (-2, -1, 0, 1, 2):
                halo |= np.roll(np.roll(solid, dr, 0), dc, 1)
        self.halo = halo & ~solid

    def splat(self, points, rgb):
        """3D points -> grid of colours, nearest point wins"""
        z = points[:, 2] + D
        zs = np.maximum(z, 1e-3)
        col = np.rint(points[:, 0] / zs * F / CW * self.k + self.cols / 2 - .5).astype(int)
        row = np.rint(-points[:, 1] / zs * F / CH * self.k + self.rows / 2 - .5).astype(int)
        ok = (z > .3) & (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        grid = np.zeros((self.rows, self.cols, 3))
        order = np.argsort(-z[ok])
        grid[row[ok][order], col[ok][order]] = rgb[ok][order]
        return grid

    def words(self, t):
        """the particles: leave the dying rose, spell the message, drift away"""
        e = ease((t - self.launch) / 1.5)
        vis = t > self.launch
        d = self.cells - self.start
        perp = np.stack([-d[:, 1], d[:, 0]], -1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
        pos = self.start + d * e[:, None] + perp * (self.swirl * 4 * e * (1 - e))[:, None]
        gone = ease((t - 16.2) / 1.8)
        pos = pos - np.stack([self.rise * gone, -6 * self.k * gone * np.sin(self.rise)], -1)
        col = np.stack([np.ones_like(e), .2 + .65 * e, .2 + .3 * e], -1) * (1 - gone)
        return pos, col, vis & (gone < 1)

    def frame(self, t):
        P, C = [], []
        gp, gc = gift(t)
        P += gp
        C += gc
        if t < 3.9:
            tp, tc = trail(t)
            P.append(tp), C.append(tc)
        g = ease((t - 4.6) / 2.9)                                   # stem growth
        vanish = ease((t - 13.2) / 1.2)
        if t > 4.6 and vanish < 1:
            sp, sc = stem(max(g, .01), 1 - vanish)
            P.append(sp), C.append(sc)
            for v_at, side, start in ((.35, -1, 5.6), (.6, 1, 6.2)):
                lp, lc = leaf(v_at * g, side, ease((t - start) / 1.4), 1 - vanish)
                P.append(lp), C.append(lc)
            head = tip(g)
            if t < 8.0:                                             # the seed-spark rides the tip
                P.append(head + SPARKS[:40] * .09), C.append(np.tile(GOLD * 1.3, (40, 1)) * (1 - ease((t - 6.8) / 1.2)))
            s = ease((t - 5.6) / 2.2) * 1.5 * (1 - vanish)
            if s > .02:
                rp, rc = rose(ease((t - 6.6) / 5.0), s, .4 * t, head, t)
                P.append(rp), C.append(rc * (1 - vanish))
        grid = self.splat(np.concatenate(P), np.clip(np.concatenate(C), 0, 1))
        empty = grid.sum(-1) < 1e-3
        sky = (self.stars * (.65 + .35 * np.sin(3 * t + self.phase)) * .5)[..., None] * np.array([.9, .95, 1])
        grid = np.where(empty[..., None], sky, grid)
        pos, col, vis = self.words(t)
        r, c = np.rint(pos[:, 0]).astype(int), np.rint(pos[:, 1]).astype(int)
        ok = vis & (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        grid[r[ok], c[ok]] = np.clip(col[ok] * 1.2, 0, 1)
        lit = np.zeros_like(empty)
        lit[r[ok], c[ok]] = True
        tint_ = grid.copy()
        tint_[r[ok], c[ok]] = col[ok] * [.62, .3, .24]              # rose-gold, not white
        glow = ease((t - 14.8) / 1.0) * (1 - ease((t - 16.2) / 1.8)) * .3
        grid = np.where(self.halo[..., None] & (grid.sum(-1, keepdims=True) < .05), np.array([1, .6, .3]) * glow, grid)
        # colours -> letters
        lum = np.clip(grid, 0, 1) @ [.3, .59, .11]
        top = np.where(empty & ~lit, 9, len(RAMP) - 1)               # stars stay small letters
        idx = np.rint(np.clip(lum * 1.5, 0, 1) ** .6 * top + self.jitter * (lum > .05))
        idx = np.clip(idx, 0, top).astype(int)
        idx[lum < .03] = 0
        colour = np.clip(np.clip(tint_, 0, 1) * 1.4 + .15, 0, 1)
        return idx, (colour * 255).astype(int)


def grid_size():
    tc, tr = shutil.get_terminal_size((120, 40))
    tr -= 1
    cols = tc
    rows = int(round(cols * (BASE_ROWS * CH) / (BASE_COLS * CW) / CHAR_ASPECT))   # keep the picture's shape
    if rows > tr:
        rows = tr
        cols = int(round(rows * BASE_COLS / BASE_ROWS))
    return max(cols, 20), max(rows, 10)


def draw(idx, col):
    out = ["\x1b[H"]
    rows, cols = idx.shape
    for j in range(rows):
        last = None
        line = []
        for i in range(cols):
            ch = RAMP[idx[j, i]]
            if ch != " ":
                rgb = tuple(col[j, i])
                if rgb != last:
                    line.append("\x1b[38;2;%d;%d;%dm" % rgb)
                    last = rgb
            line.append(ch)
        out.append("".join(line))
        out.append("\x1b[0m\n" if j < rows - 1 else "\x1b[0m")
    return "".join(out)


def main():
    msg = sys.argv[1] if len(sys.argv) > 1 else "for you"
    scene = None
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")                    # own screen, hide cursor
    try:
        start = time.time()
        while True:
            cols, rows = grid_size()
            if scene is None or (scene.cols, scene.rows) != (cols, rows):
                scene = Scene(msg, cols, rows)
                sys.stdout.write("\x1b[2J")
            t0 = time.time()
            idx, col = scene.frame((t0 - start) % DURATION)
            sys.stdout.write(draw(idx, col))
            sys.stdout.flush()
            time.sleep(max(0, 1 / FPS - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
