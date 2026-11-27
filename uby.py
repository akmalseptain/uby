# Uby
# @akmalseptain · 2026. Based on the JIN2 ASCII engine (Free for learning and personal projects).
#
#   pip install pygame numpy
#   python uby.py
#
# Space pause, R restart, S screenshot, Esc quit

import sys
import time
from pathlib import Path

import numpy as np
import pygame

TAU = np.pi * 2
LOOP = 20.0         # length of one run (s)
FLOOR = -1.22

POOLS = ["1il!;:", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q"]   # dark -> bright
CHARS = " .,:~+*^01|/\\-_#()x" + "".join(POOLS)
AT = {c: i for i, c in enumerate(CHARS)}
FILL = np.array([[AT[p[k % len(p)]] for k in range(12)] for p in POOLS])

STEM, LEAF, SEPAL, PETAL, EDGE, GLINT, FIRE_R, FIRE_B, DUST, REFL = range(10)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rot_y(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[:, 0] + s * p[:, 2], p[:, 1], -s * p[:, 0] + c * p[:, 2]], 1)


# 3D flower bouquet: 7 layered blooming roses, sepals, leaves, stems, pleated wrapping cone & ribbon bow

def build_bouquet():
    pts, nrms, tags, parts = [], [], [], []
    part_counter = [10]

    def add_grid(grid, tag_arr, ref_pt=None, part_id=None):
        du = np.roll(grid, -1, 1) - np.roll(grid, 1, 1)
        dv = np.gradient(grid, axis=0)
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        if ref_pt is not None:
            c_vec = grid - ref_pt
            n *= np.sign((n * c_vec).sum(-1, keepdims=True) + 1e-9)
        pid = part_counter[0] if part_id is None else part_id
        part_counter[0] += 1
        pts.append(grid.reshape(-1, 3))
        nrms.append(n.reshape(-1, 3))
        tags.append(np.broadcast_to(tag_arr, grid.shape[:2]).reshape(-1))
        parts.append(np.full(grid.shape[0] * grid.shape[1], pid, dtype=int))

    def to_world(p, center, tilt_dir, tilt_angle):
        ca, sa = np.cos(tilt_angle), np.sin(tilt_angle)
        cd, sd = np.cos(tilt_dir), np.sin(tilt_dir)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        pr = x * cd + z * sd
        pt = -x * sd + z * cd
        pr_new = pr * ca + y * sa
        y_new = -pr * sa + y * ca
        wx = pr_new * cd - pt * sd
        wz = pr_new * sd + pt * cd
        return np.stack([wx, y_new, wz], -1) + center

    def add_rose(center, tilt_dir, tilt_angle, scale, main_tag, edge_tag):
        c = np.array(center, dtype=float)
        whorls = [
            (28, 12, 3, 0.36, 0.74, 0.10, 0.0),
            (46, 15, 5, 0.74, 0.82, 0.24, 0.7),
            (64, 18, 5, 1.14, 0.78, 0.40, 1.4),
        ]
        for nu, nv, npet, r_top, h_top, curl, phase in whorls:
            u, v = np.meshgrid(np.linspace(0, TAU, nu, endpoint=False), np.linspace(0.05, 1.0, nv))
            lobe = 0.5 + 0.5 * np.cos(npet * u + phase + v * 0.5)
            r = scale * (0.05 + r_top * (v ** 0.85) * (0.76 + 0.24 * lobe) + curl * np.maximum(0.0, v - 0.62) ** 1.5 * lobe)
            y = scale * (h_top * np.sin(v * np.pi * 0.58) * (0.84 + 0.16 * lobe) - curl * 0.48 * np.maximum(0.0, v - 0.70) ** 1.6 * lobe)
            twist = u + 0.18 * v * np.sin(npet * u + phase)
            local = np.stack([r * np.cos(twist), y, r * np.sin(twist)], -1)
            w_grid = to_world(local, c, tilt_dir, tilt_angle)
            is_lip = (v > 0.78) & (lobe > 0.30)
            t_arr = np.where(is_lip, edge_tag, main_tag)
            add_grid(w_grid, t_arr, ref_pt=c)
        # Calyx / Sepals
        u, v = np.meshgrid(np.linspace(0, TAU, 28, endpoint=False), np.linspace(0.0, 1.0, 8))
        sep_lobe = np.maximum(0.0, np.cos(5 * u)) ** 1.4
        r_sep = scale * (0.08 + 0.56 * v * (0.45 + 0.55 * sep_lobe))
        y_sep = scale * (-0.06 + 0.18 * v - 0.14 * (v ** 2) * sep_lobe)
        w_sep = to_world(np.stack([r_sep * np.cos(u), y_sep, r_sep * np.sin(u)], -1), c, tilt_dir, tilt_angle)
        add_grid(w_sep, SEPAL, ref_pt=c)

    # 1. Center Hero Rose + 6 Surrounding Roses in a dome bouquet
    add_rose([0.0, 0.48, 0.0], 0.0, 0.06, 0.33, PETAL, EDGE)
    ring_colors = [
        (FIRE_R, GLINT), (PETAL, EDGE), (EDGE, GLINT),
        (PETAL, FIRE_R), (FIRE_R, GLINT), (PETAL, EDGE)
    ]
    for k in range(6):
        ang = k * TAU / 6.0 + 0.25
        rad = 0.41
        rx, rz = rad * np.cos(ang), rad * np.sin(ang)
        ry = 0.31 + 0.025 * np.sin(k * 2.1)
        m_tag, e_tag = ring_colors[k]
        add_rose([rx, ry, rz], ang, 0.46, 0.275, m_tag, e_tag)
        u_s, v_s = np.meshgrid(np.linspace(0, TAU, 10, endpoint=False), np.linspace(0.0, 1.0, 18))
        sx = rx * (v_s ** 1.25) * 0.65 + (0.05 * np.cos(ang) * (1.0 - v_s)) + 0.030 * np.cos(u_s)
        sy = -0.88 + (ry + 0.88) * v_s
        sz = rz * (v_s ** 1.25) * 0.65 + (0.05 * np.sin(ang) * (1.0 - v_s)) + 0.030 * np.sin(u_s)
        add_grid(np.stack([sx, sy, sz], -1), STEM, ref_pt=np.array([0.0, -0.25, 0.0]), part_id=10)

    u_cs, v_cs = np.meshgrid(np.linspace(0, TAU, 10, endpoint=False), np.linspace(0.0, 1.0, 18))
    add_grid(np.stack([0.036 * np.cos(u_cs), -0.90 + 1.36 * v_cs, 0.036 * np.sin(u_cs)], -1),
             STEM, ref_pt=np.array([0.0, -0.25, 0.0]), part_id=10)

    # 2. Lush Green Leaves around the bouquet rim
    for k in range(10):
        ang = k * TAU / 10.0 + 0.15
        u_l, v_l = np.meshgrid(np.linspace(-1.0, 1.0, 14), np.linspace(0.0, 1.0, 16))
        w_leaf = 0.14 * np.sin(v_l * np.pi) * (1.0 - 0.2 * v_l)
        lx = w_leaf * u_l
        ly = 0.33 * v_l - 0.09 * (v_l ** 2)
        lz = 0.025 * (u_l ** 2) + 0.09 * v_l
        base = np.array([0.47 * np.cos(ang), 0.17, 0.47 * np.sin(ang)])
        w_leaf_grid = to_world(np.stack([lx, ly, lz], -1), base, ang, 0.78)
        add_grid(w_leaf_grid, LEAF, ref_pt=np.array([0.0, 0.18, 0.0]))

    # 3. Bouquet Wrapping Paper Cone
    u_w, v_w = np.meshgrid(np.linspace(0, TAU, 96, endpoint=False), np.linspace(0.0, 1.0, 34))
    waist = 0.28
    pleat = 0.03 * np.cos(8 * u_w + v_w * 1.2) + 0.015 * np.sin(16 * u_w)
    scallop = 0.055 * np.cos(6 * u_w) * (v_w ** 2)
    y_w = -0.86 + (1.04 + scallop) * v_w
    low_t = np.maximum(0.0, (waist - v_w) / waist)
    high_t = np.maximum(0.0, (v_w - waist) / (1.0 - waist))
    r_base = np.where(v_w < waist, 0.16 + 0.13 * (low_t ** 1.1), 0.16 + 0.55 * (high_t ** 1.05))
    r_w = r_base + pleat * (0.4 + 0.6 * v_w)
    wrap_grid = np.stack([r_w * np.cos(u_w), y_w, r_w * np.sin(u_w)], -1)
    add_grid(wrap_grid, np.where(v_w > 0.90, EDGE, DUST), ref_pt=np.array([0.0, -0.15, 0.0]))

    # Inner ruffled paper cuff
    u_c, v_c = np.meshgrid(np.linspace(0, TAU, 84, endpoint=False), np.linspace(0.0, 1.0, 14))
    y_c = -0.21 + (0.43 + 0.06 * np.sin(6 * u_c + 0.5)) * v_c
    r_c = 0.29 + 0.45 * v_c + 0.025 * np.cos(10 * u_c) * v_c
    collar_grid = np.stack([r_c * np.cos(u_c), y_c, r_c * np.sin(u_c)], -1)
    add_grid(collar_grid, np.where(v_c > 0.82, GLINT, FIRE_R), ref_pt=np.array([0.0, 0.05, 0.0]))

    # 4. Satin Ribbon Band + Symmetrical Bow Loops & Tails at waist (y = -0.56)
    y_waist = -0.56
    u_b, v_b = np.meshgrid(np.linspace(0, TAU, 52, endpoint=False), np.linspace(-0.06, 0.06, 8))
    r_b = 0.195 + 0.012 * np.cos(v_b * 24)
    add_grid(np.stack([r_b * np.cos(u_b), y_waist + v_b, r_b * np.sin(u_b)], -1), PETAL, ref_pt=np.array([0.0, y_waist, 0.0]))

    for z_sign in (1.0, -1.0):
        for side in (-1.0, 1.0):
            u_lp, v_lp = np.meshgrid(np.linspace(0, TAU, 26, endpoint=False), np.linspace(0.0, 1.0, 13))
            loop_w = 0.085 * np.sin(v_lp * np.pi)
            bx = side * (0.02 + 0.24 * v_lp)
            by = y_waist + loop_w * np.sin(u_lp) + 0.035 * np.sin(v_lp * np.pi)
            bz = z_sign * (0.19 + 0.045 * np.cos(u_lp) * np.sin(v_lp * np.pi) + 0.03 * v_lp)
            add_grid(np.stack([bx, by, bz], -1), PETAL, ref_pt=np.array([side * 0.12, y_waist, z_sign * 0.21]))

            u_t, v_t = np.meshgrid(np.linspace(-1.0, 1.0, 8), np.linspace(0.0, 1.0, 16))
            tx = side * (0.04 + 0.16 * v_t + 0.025 * np.sin(v_t * 5)) + 0.045 * u_t
            ty = y_waist - 0.03 - 0.35 * v_t
            tz = z_sign * (0.20 + 0.05 * v_t + 0.015 * np.cos(u_t * 1.5))
            add_grid(np.stack([tx, ty, tz], -1), EDGE, ref_pt=np.array([0.0, y_waist - 0.2, 0.0]))

    return np.concatenate(pts), np.concatenate(nrms), np.concatenate(tags), np.concatenate(parts)


HEART0, HN0, HTAG0, HPART0 = build_bouquet()
HEIGHT = (HEART0[:, 1] - HEART0[:, 1].min()) / (HEART0[:, 1].max() - HEART0[:, 1].min())

SPK = np.random.default_rng(13).random((900, 5))
GLITTER = np.random.default_rng(21).random((700, 5))


def beat(t):
    # gentle romantic pulse
    c = (t * 1.15) % 1.0
    return 1 + 0.04 * np.exp(-((c - 0.10) / 0.06) ** 2) + 0.025 * np.exp(-((c - 0.30) / 0.07) ** 2)


def glitter(t):
    g = GLITTER
    a = g[:, 0] * TAU + t * (0.05 + 0.08 * g[:, 1])
    r = 0.75 + 1.5 * g[:, 2] ** 0.7
    y = -1.1 + 2.4 * g[:, 3] + 0.05 * np.sin(t * 0.6 + g[:, 4] * TAU)
    p = np.stack([np.cos(a) * r, y, np.sin(a) * r * 0.6 - 0.35], 1)
    tw = np.clip(np.sin(t * (1.2 + 2.5 * g[:, 1]) + g[:, 4] * 40), 0, 1) ** 6
    glow = (0.10 + 0.85 * tw) * smooth((t - 1.0 - g[:, 3] * 3.0) / 1.5)
    kind = np.select([g[:, 4] < 0.12, g[:, 4] < 0.3], [FIRE_B, FIRE_R], GLINT)
    return p, glow, kind


def rising(t, body):
    # dust floating up off the bouquet
    k = (SPK[:, 0] * len(body)).astype(int)
    age = (t * 0.35 + SPK[:, 1]) % 1.0
    p = body[k] * (1 + 0.25 * age[:, None]) + np.stack([0 * age, 0.5 * age, 0 * age], 1)
    glow = np.sin(age * np.pi) ** 1.3 * 0.9 * smooth((t - 3.0) / 1.5)
    return p, glow, np.where(SPK[:, 3] > 0.5, FIRE_R, GLINT)


# camera, scene

def look(P):
    target, eye = np.array([0, -0.05, 0]), np.array([0.0, 1.0, 4.2])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = P - eye
    return rel @ right, rel @ up, rel @ fwd, -fwd


def scene(t):
    yaw = t * 0.55
    s = beat(t) * smooth((t - 0.2) / 1.2)
    body = rot_y(HEART0 * s, yaw)
    normal = rot_y(HN0, yaw)
    head = (t - 0.3) / 4.0 * 1.15              # grows upward from stems to blooming roses
    k = smooth((head - HEIGHT) / 0.10)
    key = np.array([-0.35, 0.85, 0.65])
    key /= np.linalg.norm(key)
    rim = np.array([np.cos(t * 0.8), 0.4, np.sin(t * 0.8)])
    rim /= np.linalg.norm(rim)
    view = look(np.zeros((1, 3)))[3]
    hk = (key + view) / np.linalg.norm(key + view)
    hr = (rim + view) / np.linalg.norm(rim + view)
    diff = np.clip(normal @ key, 0, 1)
    spec = np.clip(normal @ hk, 0, 1) ** 24 + 0.7 * np.clip(normal @ hr, 0, 1) ** 18
    shade = 0.55 + 0.65 * diff + 0.4 * spec
    kind = np.where(spec > 0.92, GLINT, HTAG0)
    tip = np.abs(head - HEIGHT) < 0.02
    kind = np.where(k < 0.96, np.where(tip, GLINT, DUST), kind)
    shade = np.where(k < 0.96, np.where(tip, 1.2, 0.0), shade)
    part = np.where(k < 0.96, -2, HPART0)

    refl = body.copy()
    refl[:, 1] = 2 * FLOOR - refl[:, 1]
    rs = np.where(k >= 0.96, 0.18 * np.clip(shade, 0, 1.2), 0)
    gp, gs, gt = glitter(t)
    rp, rg, rt = rising(t, body)
    P = np.concatenate([body, refl, gp, rp])
    sh = np.concatenate([shade, rs, gs, rg])
    tag = np.concatenate([kind, np.full(len(refl), REFL), gt, rt])
    pp_ = np.concatenate([part, np.full(len(P) - len(part), -1)])
    return P, sh, tag, pp_, {"bloom": float(s) - 0.5, "deg": float(np.degrees(yaw) % 360)}


def outline_letter(gx, gy):
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(ax > 2 * ay, AT["|"], np.where(ay > 2 * ax, np.where(gy > 0, AT["_"], AT["-"]),
                 np.where(gx * gy > 0, AT["/"], AT["\\"])))
    return np.where((ax + ay) == 0, AT["+"], c)


def rays(char, lum, tag, cy, cx, reach, rows, cols, strength=1.0):
    for dist in range(1, reach + 1):
        fade = (1 - dist / (reach + 1)) * strength
        for (dy, dx, ch) in ((0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")):
            yy, xx = cy + dy * dist, cx + dx * dist * 2
            if 0 <= yy < rows and 0 <= xx < cols and lum[yy, xx] < fade:
                char[yy, xx], lum[yy, xx], tag[yy, xx] = AT[ch], fade, GLINT
        if dist <= reach // 2:
            for (dy, dx, ch) in ((1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")):
                yy, xx = cy + dy * dist, cx + dx * dist
                if 0 <= yy < rows and 0 <= xx < cols and lum[yy, xx] < fade * 0.7:
                    char[yy, xx], lum[yy, xx], tag[yy, xx] = AT[ch], fade * 0.7, GLINT
    char[cy, cx], lum[cy, cx] = AT["*"], 1.0


def frame(t, cols, rows, aspect):
    P, shade, T, K, info = scene(t)
    x, y, z, _ = look(P)
    F = 2.9
    zz = np.maximum(z, 0.2)
    sx = (0.5 + x / zz * F * 0.5) * cols
    sy = (0.5 - y / zz * F * 0.5 * aspect) * rows
    order = np.argsort(-z)                              # far to near
    sx, sy, z, shade, T, K = sx[order], sy[order], z[order], shade[order], T[order], K[order]
    ix, iy = sx.astype(int), sy.astype(int)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

    part = np.full((rows, cols), -1)
    depth = np.full((rows, cols), 99.0)
    lum = np.zeros((rows, cols))
    tag = np.zeros((rows, cols), int)
    b = ok & (K >= 0)
    part[iy[b], ix[b]], depth[iy[b], ix[b]] = K[b], z[b]
    lum[iy[b], ix[b]], tag[iy[b], ix[b]] = shade[b], T[b]
    body = part >= 0

    # outlines: next to empty space or to a different part further back
    pp = np.pad(part, 1, constant_values=-1)
    pd = np.pad(depth, 1, constant_values=99)
    edge = np.zeros_like(body)
    gx = np.zeros((rows, cols))
    gy = np.zeros((rows, cols))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            nb = pp[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx]
            nz = pd[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx]
            out = body & ((nb < 0) | ((nb != part) & (nz > depth + 0.035)))
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    r, c = np.mgrid[0:rows, 0:cols]
    h = (r * 7919 + c * 104729) % 9973
    level = np.clip((lum * 3.2).astype(int), 0, 3)
    inside = FILL[level, (h + (t * 4 + h % 11).astype(int)) % 12]
    sparkle = body & (tag == GLINT)
    char = np.where(body, np.where(edge, outline_letter(gx, gy), inside), 0)
    char = np.where(sparkle, AT["*"], char)
    lum = np.where(body, np.where(edge, np.maximum(0.85, lum), np.clip(0.45 + 0.55 * lum / 0.9, 0.45, 1)), 0)

    # particles, reflection
    fx = ok & (K < 0) & (shade > 0.02)
    hidden = body[iy[fx], ix[fx]] & (depth[iy[fx], ix[fx]] < z[fx])
    fi, fj, fs, ft = (a[fx][~hidden] for a in (iy, ix, shade, T))
    keep = ~body[fi, fj]
    fi, fj, fs, ft = fi[keep], fj[keep], fs[keep], ft[keep]
    refl = FILL[np.clip((fs * 6).astype(int), 0, 1), (fi * 31 + fj) % 12]
    mote = np.where(fs > 0.7, AT["*"], np.where(fs > 0.35, AT["+"], AT["."]))
    char[fi, fj], lum[fi, fj], tag[fi, fj] = np.where(ft == REFL, refl, mote), np.clip(fs, 0, 1), ft

    # rays: brightest glints, falling drops, brightest dust
    score = np.where(sparkle, lum + (h % 7) * 0.01, 0)
    for n, idx in enumerate(np.argsort(score.ravel())[::-1][:4]):
        if score.ravel()[idx] <= 0:
            break
        cy, cx = divmod(int(idx), cols)
        rays(char, lum, tag, cy, cx, int(4 + 6 * (0.5 + 0.5 * np.sin(t * 7 + n * 1.7))), rows, cols)
    drop = (ft == FIRE_B) & (fs > 1.0)
    for cy, cx in zip(fi[drop], fj[drop]):
        rays(char, lum, tag, int(cy), int(cx), 5, rows, cols)
    bright = (fs > 0.9) & np.isin(ft, [GLINT, FIRE_B, FIRE_R])
    for cy, cx, v in list(zip(fi[bright], fj[bright], fs[bright]))[:5]:
        rays(char, lum, tag, int(cy), int(cx), int(2 + 3 * min(v, 1.1)), rows, cols, strength=0.6)
    stamp_ascii_banners(char, lum, tag, t, rows, cols)
    return char, lum, tag, info, int(body.sum())


ASCII_FONT = {
    "A": ["01110", "10001", "11111", "10001", "10001"],
    "B": ["11110", "10001", "11110", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "11110", "10000", "11111"],
    "F": ["11111", "10000", "11110", "10000", "10000"],
    "G": ["01111", "10000", "10011", "10001", "01111"],
    "H": ["10001", "10001", "11111", "10001", "10001"],
    "I": ["111", "010", "010", "010", "111"],
    "K": ["10010", "10100", "11000", "10100", "10010"],
    "L": ["10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001"],
    "O": ["01110", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "11110", "10000", "10000"],
    "R": ["11110", "10001", "11110", "10100", "10010"],
    "S": ["01111", "10000", "01110", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10101", "11011", "10001"],
    "Y": ["10001", "01010", "00100", "00100", "00100"],
    "?": ["01110", "10001", "00110", "00000", "00100"],
    "!": ["1", "1", "1", "0", "1"],
    ",": ["00", "00", "00", "01", "10"],
    "♥": ["0110110", "1111111", "1111111", "0111110", "0011100"],
    " ": ["00", "00", "00", "00", "00"],
}


def stamp_ascii_line(char, lum, tag, text, row0, tag_main, t, rows, cols, scale_x=1):
    glyphs_list = []
    total_w = 0
    for i, ch in enumerate(text):
        g = ASCII_FONT.get(ch, ASCII_FONT[" "])
        gw = len(g[0]) * scale_x
        glyphs_list.append((ch, g, gw, len(g[0])))
        total_w += gw + (1 if i < len(text) - 1 else 0)
    col = (cols - total_w) // 2
    t4 = int(t * 6)
    bright_pool = FILL[3]
    for ch, g, gw, raw_w in glyphs_list:
        is_heart = ch == "♥"
        for r in range(5):
            rr = row0 + r
            if not (0 <= rr < rows):
                continue
            line = g[r]
            for c in range(raw_w):
                if line[c] != "1":
                    continue
                for sx in range(scale_x):
                    cc = col + c * scale_x + sx
                    if not (0 <= cc < cols):
                        continue
                    h = (rr * 7919 + cc * 104729) % 9973
                    wave = 0.88 + 0.12 * np.sin(t * 4.0 + cc * 0.18 - r * 0.4)
                    twinkle = (h + t4) % 19 == 0
                    char[rr, cc] = AT["*"] if twinkle else bright_pool[(h + t4 + r * 3 + c) % 12]
                    lum[rr, cc] = 1.0 if twinkle else wave
                    tag[rr, cc] = GLINT if twinkle else (PETAL if is_heart else tag_main)
        col += gw + 1


def stamp_ascii_banners(char, lum, tag, t, rows, cols):
    stamp_ascii_line(char, lum, tag, "♥ UBY I LOVE YOU ♥", 1, EDGE, t, rows, cols, scale_x=1)
    stamp_ascii_line(char, lum, tag, "♥ BUKET BUNGA UBY ♥", 7, FIRE_R, t, rows, cols, scale_x=1)
    stamp_ascii_line(char, lum, tag, "UBY, MAU MAIN GA? ♥", rows - 11, EDGE, t, rows, cols, scale_x=1)


# window

TITLE = "Uby I Love You ♥ Mau Main Ga? - @akmalseptain"
SIGN = "@akmalseptain · 2026"
MSG = "Buket bunga spesial untuk Uby ♥"
MSG2 = "Uby, I love you ♥ Mau main ga?"
CW, CH, FONT_PX = 9, 14, 15
W, H = 1080, 960
COLS, ROWS = W // CW, H // CH
ASPECT = (COLS * CW) / (ROWS * CH)
TRAIL = 0.5
COLORS = np.array([[70, 214, 96], [52, 196, 84], [80, 206, 100], [255, 34, 64], [255, 120, 146], [255, 255, 255],
                   [255, 176, 204], [188, 220, 255], [255, 214, 150], [140, 60, 76]], np.float32) / 255
DIM, PINK = (110, 104, 120), (255, 122, 182)
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"


def hud(info):
    return f"bloom {abs(info['bloom']) * 100:5.1f}%   spin {info['deg']:06.2f}°"


def glyphs():
    font = pygame.font.SysFont(MONO, FONT_PX)
    atlas = []
    for ch in CHARS:
        s = pygame.Surface((CW, CH))
        g = font.render(ch, True, (255, 255, 255))
        s.blit(g, ((CW - g.get_width()) // 2, (CH - g.get_height()) // 2))
        atlas.append(pygame.surfarray.array3d(s)[:, :, 0].T.astype(np.float32) / 255)
    return np.stack(atlas)


class Canvas:
    def __init__(self, atlas):
        self.atlas = (atlas * 255).astype(np.uint8)
        self.shape = pygame.Surface((COLS * CW, ROWS * CH))
        self.trail = pygame.Surface((W, H))
        self.fade = (int(TRAIL * 255),) * 3

    def reset(self):
        self.trail.fill((0, 0, 0))

    def draw(self, t):
        char, lum, tag, info, count = frame(t, COLS, ROWS, ASPECT)
        mask = self.atlas[char.T].transpose(0, 3, 1, 2).reshape(COLS * CW, ROWS * CH)
        pygame.surfarray.blit_array(self.shape, np.repeat(mask[..., None], 3, 2))
        col = (COLORS[np.clip(tag, 0, len(COLORS) - 1)] * np.clip(lum, 0, 1)[..., None] * 255).astype(np.uint8)
        tint = pygame.transform.scale(pygame.surfarray.make_surface(col.transpose(1, 0, 2)), self.shape.get_size())
        self.shape.blit(tint, (0, 0), special_flags=pygame.BLEND_MULT)
        self.trail.fill(self.fade, special_flags=pygame.BLEND_MULT)     # previous frame fades
        self.trail.blit(self.shape, (0, 0), special_flags=pygame.BLEND_MAX)
        return self.trail, info, count


def blur(surf, k, radius):
    small = pygame.transform.smoothscale(surf, (W // k, H // k))
    if hasattr(pygame.transform, "gaussian_blur"):
        small = pygame.transform.gaussian_blur(small, max(1, radius // k))
    return pygame.transform.smoothscale(small, (W, H))


def glow_layer(surf, amount):
    layer = surf.copy()
    layer.fill((int(255 * amount),) * 3, special_flags=pygame.BLEND_MULT)
    return layer


def window_size():
    # shrink on small / scaled displays
    info = pygame.display.Info()
    k = 1.0
    if info.current_w > 0 and info.current_h > 0:
        k = min(1.0, 0.85 * info.current_h / H, 0.95 * info.current_w / W)
    return int(W * k), int(H * k)


def main():
    pygame.init()
    size = window_size()
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(TITLE)
    screen = pygame.Surface((W, H))
    small = pygame.font.SysFont(MONO, 17)
    canvas, clock = Canvas(glyphs()), pygame.time.Clock()
    t, paused = 0.0, False
    art, info, count = canvas.draw(t)
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t = 0.0
                canvas.reset()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_s:
                pygame.image.save(screen, str(Path(__file__).with_name(f"bouquet_{int(time.time())}.png")))
        dt = clock.tick(30) / 1000
        if not paused:
            t += min(dt, 1 / 15)
            if t > LOOP:
                t = 0.0
                canvas.reset()
            art, info, count = canvas.draw(t)
        screen.fill((0, 0, 0))
        screen.blit(art, (0, 0))
        screen.blit(glow_layer(blur(art, 4, 5), 0.75), (0, 0), special_flags=pygame.BLEND_ADD)
        screen.blit(glow_layer(blur(art, 8, 22), 0.45), (0, 0), special_flags=pygame.BLEND_ADD)
        y = H - 70
        screen.blit(small.render(MSG2, True, PINK), (64, y - 52))
        screen.blit(small.render(SIGN, True, (120, 112, 128)), (64, y - 26))
        screen.blit(small.render(hud(info), True, DIM), (64, y))
        screen.blit(small.render(f"letters {count:05,d}", True, DIM), (64, y + 26))
        tt = small.render(f"{'●' if int(t * 2) % 2 == 0 else ' '} t {t:05.2f}s", True, PINK)
        screen.blit(tt, (W - 64 - tt.get_width(), 30))
        window.blit(screen if size == (W, H) else pygame.transform.smoothscale(screen, size), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    sys.exit(main())
