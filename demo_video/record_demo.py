"""Perekam video demo otomatis untuk Tropical Beach Diorama (Video Demo UAS).

Jalankan dari root repo memakai python di .venv proyek:

    python demo_video/record_demo.py                     # rekam video lengkap (+ suara)
    python demo_video/record_demo.py --preview 40,92,150 # beberapa frame PNG ke demo_video/preview/
    python demo_video/record_demo.py --bench             # FPS real-time program asli (8 detik)

Cara kerjanya: Simulation dan Renderer milik proyek dijalankan dengan dt tetap
1/60 s.  Tombol modul "ditekan" pada detik ketika narasi menyebutnya, kamera
digerakkan per adegan, lalu label adegan, sorotan HUD, subtitle, dan tanda
tombol ditambahkan di atasnya.  Setiap frame dikirim ke ffmpeg bersama trek
narasi (narration.flac + timeline.json di folder ini) sehingga hasilnya satu
file MP4 1280x720 60 fps.

Angka FPS di HUD video adalah pengukuran asli: waktu kerja per frame
(simulasi + gambar) di PC yang merekam, tanpa biaya menyalin frame untuk video,
dibatasi 60 seperti vsync.  Di PC yang cukup cepat angkanya 60.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor

import numpy as np

KIT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(KIT)
sys.path.insert(0, REPO)
os.chdir(REPO)

FPS = 60
DT = 1.0 / FPS
W, H = 1280, 720
PROGRAM_WARMUP = 2.2   # main.py warms the simulation up for 2.2 s before the first frame
DEFAULT_OUT = os.path.join(REPO, "Video_Demo_Tropical_Beach_Diorama.mp4")
WARMUP_CANDIDATES = (34, 30, 38, 26, 42, 22, 46, 18)


def find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    sys.exit("ffmpeg tidak ditemukan. Jalankan dulu: python -m pip install -r demo_video/requirements.txt")


# =========================================================== schedule
TL = json.load(open(os.path.join(KIT, "timeline.json"), encoding="utf-8"))
PADS = {1: (1.2, 0.5), 2: (0.5, 0.4), 3: (0.6, 0.6), 4: (0.6, 0.9), 5: (0.6, 1.0),
        6: (0.6, 0.8), 7: (0.6, 0.5), 8: (0.6, 1.0), 9: (0.6, 2.4)}
SCENES = []
_t = 0.0
for _s in TL:
    pre, post = PADS[_s["id"]]
    alen = _s["audio_end"] - _s["audio_start"]
    at = _t + pre
    SCENES.append(dict(id=_s["id"], start=_t, audio_at=at, audio_src=_s["audio_start"],
                       audio_len=alen, audio_end=at + alen, end=at + alen + post,
                       words=[dict(w=w["w"], t=at + w["t"] - _s["audio_start"],
                                   e=at + w["e"] - _s["audio_start"]) for w in _s["words"]]))
    _t = SCENES[-1]["end"]
TOTAL = _t


def S(sid):
    return SCENES[sid - 1]


def wt(sid, i):
    return S(sid)["words"][i]["t"]


def we(sid, i):
    return S(sid)["words"][i]["e"]


def scene_at(t):
    for s in SCENES:
        if t < s["end"]:
            return s
    return SCENES[-1]


# ---------------------------------------------------------- subtitles
# (scene, first word, last word, cleaned text of what was said)
SUBS_RAW = [
    (1, 0, 3, "Halo, kami dari Kelompok 6."),
    (1, 4, 10, "Di sini akan mendemokan proyek Tropical Beach Diorama,"),
    (1, 11, 22, "pulau tropis 3 dimensi yang kami buat dengan Python, raylib, dan NumPy."),
    (1, 23, 28, "Nah, di sini ada 4 modul animasi,"),
    (1, 29, 38, "dan semua kontrol itu tertulis di menu bantuan, tombol H."),
    (2, 0, 4, "Di sebelah kiri ada HUD,"),
    (2, 5, 18, "yang isinya ada FPS, waktu per frame, dan minimal 1 pengukuran untuk setiap modul."),
    (2, 19, 28, "Semua modul memakai nilai dt yang sama dari game loop."),
    (3, 0, 11, "Modul A adalah kapal layar yang berjalan di kurva Catmull-Rom tertutup."),
    (3, 12, 21, "Dengan tabel panjang busur, lajunya tetap sama di seluruh lintasan."),
    (3, 22, 29, "Tombol 1 dan tombol 2 mengubah laju kapal,"),
    (3, 30, 36, "dan HUD menunjukkan laju serta progres lintasannya."),
    (4, 0, 4, "Modul C adalah pohon kelapa."),
    (4, 5, 9, "Pohon ini punya 19 pelepah,"),
    (4, 10, 23, "dan setiap pelepah adalah rantai pegas dan massa yang dihitung dengan Euler semi-implisit."),
    (4, 24, 27, "Tombol G memberi hembusan."),
    (4, 28, 33, "Pelepahnya terlempar, lalu pegas menariknya kembali."),
    (4, 34, 42, "Lalu tombol 3 dan 4 mengubah kekakuan dari pegasnya."),
    (4, 43, 51, "Makin lunak pegasnya, makin besar simpangan yang terbaca di HUD."),
    (5, 0, 4, "Modul D punya dua bagian."),
    (5, 5, 16, "Yang pertama adalah api unggun dari sistem partikel: api, percikan, dan bara."),
    (5, 17, 25, "Lalu tombol 5 dan 6 itu mengatur laju emisinya."),
    (5, 26, 38, "Saat emisinya 0, api padam dan jumlah partikel di HUD turun sampai 0."),
    (6, 0, 10, "Yang kedua adalah 26 burung dengan algoritma boids: separasi, alignment, kohesi."),
    (6, 11, 17, "Tombol 7 dan 8 mengubah bobot separasi."),
    (6, 18, 23, "Saat bobotnya 0, burung saling menumpuk."),
    (6, 24, 28, "Saat dinaikkan, burung merenggang,"),
    (6, 29, 36, "dan jarak antarburung di HUD itu ikut membesar."),
    (7, 0, 5, "Modul F adalah asap api unggun,"),
    (7, 6, 14, "yang dihitung dengan fluida grid Stable Fluids berukuran 56 x 28 sel."),
    (7, 15, 25, "Setiap langkah ada adveksi, difusi, dan proyeksi tekanan dengan iterasi Jacobi."),
    (8, 0, 9, "Sekarang interaksinya. Angin dari grid fluida juga dipakai di modul lain."),
    (8, 10, 17, "Dengan tombol 9 dan 0, arah angin kami balik."),
    (8, 18, 28, "Asapnya berbelok, mahkota pohon jadi condong searah angin, dan burung ikut terdorong."),
    (8, 29, 37, "Itu interaksi fluida ke pohon dan fluida ke burung."),
    (8, 38, 42, "Interaksi ketiga datang dari kapal:"),
    (8, 43, 54, "burung yang terlalu dekat dengan kapal akan menghindar ke atas atau ke samping."),
    (9, 0, 3, "Sekian dari demo kami."),
    (9, 4, 9, "Jika ada salah kata, mohon maaf."),
    (9, 10, 13, "Wassalamualaikum warahmatullahi wabarakatuh."),
]
SUBS = []
for k, (sid, a, b, text) in enumerate(SUBS_RAW):
    start = wt(sid, a) - 0.08
    end = we(sid, b) + 0.5
    if k + 1 < len(SUBS_RAW) and SUBS_RAW[k + 1][0] == sid:
        nxt = wt(sid, SUBS_RAW[k + 1][1]) - 0.08
        end = nxt if nxt - we(sid, b) < 1.2 else min(end, nxt)
    else:
        end = min(end, S(sid)["end"])
    SUBS.append((start, max(end, start + 1.0), text))

# ------------------------------------------------------------- actions
ACTIONS = [(wt(1, 38) + 0.15, "H")]
ACTIONS += [(wt(3, 22) + 0.2 + 0.35 * k, "2") for k in range(3)]
ACTIONS += [(wt(3, 30) + 0.35 * k, "1") for k in range(3)]
ACTIONS += [(wt(4, 25), "G"), (wt(4, 36), "3"), (wt(4, 36) + 0.4, "3"), (wt(4, 43), "G"),
            (S(4)["audio_end"] + 0.15, "4"), (S(4)["audio_end"] + 0.5, "4")]
ACTIONS += [(wt(5, 18) + 0.4, "5"), (wt(5, 18) + 0.8, "5"),
            (S(5)["audio_end"] + 0.3, "6"), (S(5)["audio_end"] + 0.65, "6")]
ACTIONS += [(wt(6, 11) + 0.3 + 0.12 * k, "7") for k in range(4)]
ACTIONS += [(wt(6, 24) + 0.12 * k, "8") for k in range(8)]
ACTIONS += [(wt(8, 11) + 0.12 * k, "0") for k in range(9)]
ACTIONS += [(S(9)["start"] + 0.15, "BACKSPACE"), (S(9)["start"] + 0.15, "R")]
ACTIONS.sort()
KEY_LABEL = {"BACKSPACE": "Backspace"}

# -------------------------------------------------------- HUD highlights
# section -> (top y, bottom y) inside the HUD panel drawn by core/renderer.py
SECTIONS = {"ALL": (18, 660), "GLOBAL": (78, 180), "SPLINE": (182, 259), "PARTICLES": (261, 325),
            "BOIDS": (327, 410), "FLUID": (412, 495), "SPRING": (497, 561),
            "INTERACTIONS": (563, 646), "WIND": (473, 493), "SHIPBOIDS": (623, 643)}
HIGHLIGHTS = [(S(2)["audio_at"], wt(2, 8) - 0.2, "ALL"), (wt(2, 8) - 0.2, wt(2, 12), "GLOBAL")]
_mods = ["SPLINE", "PARTICLES", "BOIDS", "FLUID", "SPRING"]
_a, _b = wt(2, 12), wt(2, 19)
for k, name in enumerate(_mods):
    HIGHLIGHTS.append((_a + (_b - _a) * k / 5, _a + (_b - _a) * (k + 1) / 5, name))
HIGHLIGHTS += [(wt(2, 19), S(2)["end"], "ALL"),
               (wt(3, 22) - 0.2, S(3)["end"], "SPLINE"),
               (wt(4, 24) - 0.2, S(4)["end"], "SPRING"),
               (wt(5, 17) - 0.2, S(5)["end"], "PARTICLES"),
               (wt(6, 11) - 0.2, S(6)["end"], "BOIDS"),
               (S(7)["audio_at"], S(7)["end"], "FLUID"),
               (wt(8, 10) - 0.2, wt(8, 29), "WIND"),
               (wt(8, 29), wt(8, 38) - 0.2, "INTERACTIONS"),
               (wt(8, 38) - 0.2, S(8)["end"], "SHIPBOIDS")]

BANNERS = {
    2: ("HUD: PENGUKURAN DI LAYAR", "FPS untuk seluruh program + minimal satu besaran per modul"),
    3: ("MODUL A  |  KURVA & GERAK TERKENDALI (P5-P7)",
        "Kapal di jalur Catmull-Rom tertutup   |   tombol 1 / 2: laju kapal"),
    4: ("MODUL C  |  PEGAS & KAIN (P15-P16)",
        "Pohon kelapa, 19 pelepah pegas-massa   |   G: hembusan   |   3 / 4: kekakuan"),
    5: ("MODUL D  |  PARTIKEL (P17)", "Api unggun: api, percikan, bara   |   tombol 5 / 6: laju emisi"),
    6: ("MODUL D  |  KAWANAN BOIDS (P18)",
        "26 burung: separasi, alignment, kohesi   |   tombol 7 / 8: bobot separasi"),
    7: ("MODUL F  |  FLUIDA GRID (P22)", "Asap api unggun: Stable Fluids 56 x 28 sel, iterasi Jacobi"),
    8: ("INTERAKSI ANTARMODUL", "Angin fluida -> pohon dan burung   |   tombol 9 / 0: angin sekitar"),
}
BANNER_8B = ("INTERAKSI KETIGA  |  KAPAL -> BURUNG",
             "Burung menghindari kapsul di sekitar kapal (tinggi 3,4 m, radius 4 m)")
PHASE_8B = wt(8, 38) - 0.4


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def fade(t, t0, t1, fin=0.35, fout=0.35):
    if t < t0 or t > t1:
        return 0.0
    return min(1.0, (t - t0) / fin if fin else 1.0, (t1 - t) / fout if fout else 1.0)


# =============================================================== camera
OPEN_POS = np.array([-7.5, 7.2, 19.0])
OPEN_TGT = np.array([-1.6, 3.0, 0.0])
BLEND = 1.8


class Director:
    def __init__(self, sim):
        self.sim = sim
        self.flock_c = sim.flock.positions.mean(axis=0).copy()
        self.ship_p = np.array(sim.ship.position, dtype=float)
        self.ship_v = np.array(sim.ship.velocity, dtype=float)

    def step(self):
        a = 1.0 - math.exp(-DT * 1.2)
        self.flock_c += (self.sim.flock.positions.mean(axis=0) - self.flock_c) * a
        b = 1.0 - math.exp(-DT * 6.0)
        self.ship_p += (np.asarray(self.sim.ship.position) - self.ship_p) * b
        v = np.asarray(self.sim.ship.velocity, dtype=float)
        if np.linalg.norm(v) > 1e-6:
            self.ship_v += (v - self.ship_v) * b

    def _ship_frame(self):
        p = self.ship_p.copy()
        p[1] = 0.0
        r = np.array([p[0], 0.0, p[2]])
        r /= max(np.linalg.norm(r), 1e-6)
        v = self.ship_v.copy()
        v[1] = 0.0
        v /= max(np.linalg.norm(v), 1e-6)
        return p, r, v

    def scene_cam(self, sid, t):
        s = S(sid)
        u = (t - s["start"]) / max(s["end"] - s["start"], 1e-6)
        if sid == 1:
            return OPEN_POS + np.array([1.4, 0.3, 0.6]) * u, OPEN_TGT + np.array([0.5, 0.1, 0.0]) * u, 48.0
        if sid == 2:
            return (OPEN_POS + np.array([1.4, 0.3, 0.6]) + np.array([1.2, 0.4, 0.8]) * u,
                    OPEN_TGT + np.array([0.5, 0.1, 0.0]) + np.array([0.6, 0.1, 0.0]) * u, 48.0)
        if sid == 3:
            p, r, v = self._ship_frame()
            return p + r * 6.8 + np.array([0, 2.9, 0]) - v * 3.2, p + np.array([0, 1.3, 0]) + v * 1.2, 50.0
        if sid == 4:
            return (np.array([-0.6, 6.3, 11.6]) + np.array([-0.8, 0.2, -0.6]) * u,
                    np.array([-4.0, 6.0, 1.2]), 50.0)
        if sid == 5:
            return (np.array([5.3, 2.8, 7.8]) + np.array([-0.5, 0.0, -0.6]) * u,
                    np.array([2.55, 1.45, 1.95]), 46.0)
        if sid == 6:
            c = self.flock_c
            r = np.array([c[0], 0.0, c[2]])
            r /= max(np.linalg.norm(r), 1e-6)
            return c + r * 8.5 + np.array([0, 2.2, 0]), c - np.array([0, 0.6, 0]), 55.0
        if sid == 7:
            return (np.array([1.6, 4.9, 14.6]) + np.array([-0.6, 0.1, -0.5]) * u,
                    np.array([0.9, 4.1, 1.95]), 52.0)
        if sid == 8:
            wide = (np.array([-0.8, 7.0, 19.5]) + np.array([0.4, 0.0, -0.4]) * u,
                    np.array([-0.8, 4.6, 1.5]), 52.0)
            p, r, v = self._ship_frame()
            ship = (p + r * 12.0 + np.array([0, 6.2, 0]) - v * 2.5, p + np.array([0, 3.0, 0]), 58.0)
            a = smoothstep((t - PHASE_8B) / 1.6)
            return tuple(lerp(wide[i], ship[i], a) for i in range(3))
        return OPEN_POS, OPEN_TGT, 48.0

    def camera(self, t):
        s = scene_at(t)
        cur = self.scene_cam(s["id"], t)
        if s["id"] > 1 and t - s["start"] < BLEND:
            prev = self.scene_cam(s["id"] - 1, t)
            a = smoothstep((t - s["start"]) / BLEND)
            cur = tuple(lerp(prev[i], cur[i], a) for i in range(3))
        return cur


def lerp(a, b, x):
    return a + (b - a) * x


# ============================================================ simulation
def press(sim, key, state):
    """Same effect and on-screen notice as main.handle_module_keys()."""
    if key == "1" or key == "2":
        v = sim.adjust_ship_speed(sim.SHIP_SPEED_STEP if key == "2" else -sim.SHIP_SPEED_STEP)
        return f"[A] Ship speed  {v:.2f} m/s"
    if key == "3" or key == "4":
        scale = sim.adjust_spring_stiffness(1 if key == "4" else -1)
        return f"[C] Frond stiffness  x{scale:.2f}  (k = {sim.palm.leaf_system.params.stiffness:.0f})"
    if key == "G":
        sim.gust_palm()
        return "[C] Gust: fronds kicked, springs pull them back"
    if key == "5" or key == "6":
        return f"[D] Fire emission  x{sim.adjust_fire(1 if key == '6' else -1):.1f}"
    if key == "7" or key == "8":
        v = sim.adjust_separation(sim.SEPARATION_STEP if key == "8" else -sim.SEPARATION_STEP)
        return f"[D] Boid separation weight  {v:.1f}"
    if key == "9" or key == "0":
        v = sim.adjust_wind(sim.WIND_STEP if key == "0" else -sim.WIND_STEP)
        return f"[F] Ambient wind  {v:+.2f} m/s"
    if key == "BACKSPACE":
        sim.reset_controls()
        return "Module parameters reset to config.py"
    if key == "H":
        state["help"] = not state["help"]
    return None


def make_sim(warmup):
    from config import DEFAULT_APP, SEED
    from core.simulation import Simulation
    sim = Simulation(DEFAULT_APP, seed=SEED)
    sim.warmup(PROGRAM_WARMUP + warmup)
    return sim


def capsule_inside(sim):
    from modules.boids import SHIP_MAST_HEIGHT
    base = np.asarray(sim.ship.position, dtype=float)
    rel = sim.flock.positions - base
    tt = np.clip(rel[:, 1] / SHIP_MAST_HEIGHT, 0.0, 1.0)
    closest = base + tt[:, None] * np.array([0.0, SHIP_MAST_HEIGHT, 0.0])
    d = np.linalg.norm(sim.flock.positions - closest, axis=1)
    return d


# ================================================================= plan
def run_plan(warmup, until):
    sim = make_sim(warmup)
    state = {"help": True}
    acts = list(ACTIONS)
    rows = []
    n = int(until * FPS)
    for f in range(n):
        t = f * DT
        while acts and acts[0][0] <= t:
            press(sim, acts.pop(0)[1], state)
        sim.update(DT)
        if f % 6 == 0:
            d = capsule_inside(sim)
            rows.append((round(t, 2), round(float(d.min()), 2), int((d < 4.0).sum())))
    return rows


# ============================================================== render
def build_renderer(sim, clock):
    import pyray as pr
    pr.get_time = lambda: clock[0]          # notices follow the video clock, not wall time
    pr.set_trace_log_level(pr.LOG_WARNING)
    from config import DEFAULT_APP
    from core.renderer import Renderer

    class VideoRenderer(Renderer):
        def setup(self):
            self.rt = pr.load_render_texture(W, H)
            fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
            self.fonts = {}
            for key, name, size in (("title", "segoeuib.ttf", 40), ("bold", "segoeuib.ttf", 24),
                                    ("sub", "seguisb.ttf", 25), ("small", "segoeui.ttf", 19),
                                    ("key", "segoeuib.ttf", 20)):
                path = os.path.join(fonts, name)
                if os.path.exists(path):
                    font = pr.load_font_ex(path, size, None, 0)
                    pr.set_texture_filter(font.texture, pr.TEXTURE_FILTER_BILINEAR)
                else:   # not Windows: raylib's built-in font still works, just plainer
                    font = pr.get_font_default()
                self.fonts[key] = (font, size)

        def frame(self, camera, fps, frame_ms, show_help, overlay3d, overlay2d):
            from core.renderer import build_leaf_mesh, build_palm_shadow, build_bird_mesh
            sim = self.simulation
            self.ocean.update(sim.ocean.mesh)
            leaves = build_leaf_mesh(sim.palm)
            self.palm.update(sim.palm.trunk_mesh)
            self.leaves.update(leaves)
            self.palm_shadow.update(build_palm_shadow(sim.palm, leaves))
            self.birds.update(build_bird_mesh(sim.flock, sim.time))
            self.grass.update(self.grass_model.mesh_at(sim.time, sim.fire_wind))
            self.cloth.update(sim.ship.cloth_mesh)
            self.flame.update(sim.campfire.flame_mesh_at(sim.time, sim.fire_wind))
            self.camera.position = pr.Vector3(*[float(v) for v in camera.position])
            self.camera.target = pr.Vector3(*[float(v) for v in camera.target()])
            self.camera.up = pr.Vector3(0.0, 1.0, 0.0)
            self.camera.fovy = float(camera.fov)
            pr.begin_texture_mode(self.rt)
            self._draw_sky()
            pr.begin_mode_3d(self.camera)
            pr.rl_disable_backface_culling()
            self._draw_opaque()
            self._draw_palm_shadow()
            self._draw_wake()
            self._draw_smoke(camera.position)
            self._draw_fire_and_particles()
            pr.rl_enable_backface_culling()
            overlay3d(self)
            pr.end_mode_3d()
            self._draw_vignette()
            self._draw_hud(camera, fps, frame_ms, show_help)
            overlay2d(self)
            pr.end_texture_mode()

        def grab(self):
            from raylib import ffi
            img = pr.load_image_from_texture(self.rt.texture)
            data = bytes(ffi.buffer(img.data, W * H * 4))
            pr.unload_image(img)
            return data

        def show(self, message=None):
            pr.begin_drawing()
            pr.clear_background(pr.BLACK)
            pr.draw_texture_rec(self.rt.texture, pr.Rectangle(0, 0, W, -H), pr.Vector2(0, 0), pr.WHITE)
            if message:
                pr.draw_rectangle(0, H // 2 - 40, W, 80, pr.Color(0, 0, 0, 200))
                self.text("bold", message, W / 2, H // 2 - 14, pr.Color(246, 197, 110, 255), center=True)
            pr.end_drawing()

        # ------------------------------------------------------ 2-D helpers
        def text(self, key, s, x, y, color, center=False):
            font, size = self.fonts[key]
            if center:
                x -= pr.measure_text_ex(font, s, size, 0.5).x / 2
            pr.draw_text_ex(font, s, pr.Vector2(x, y), size, 0.5, color)

        def width(self, key, s):
            font, size = self.fonts[key]
            return pr.measure_text_ex(font, s, size, 0.5).x

        def wrap(self, key, s, maxw):
            lines, cur = [], ""
            for word in s.split():
                trial = (cur + " " + word).strip()
                if self.width(key, trial) <= maxw or not cur:
                    cur = trial
                else:
                    lines.append(cur)
                    cur = word
            if cur:
                lines.append(cur)
            return lines

    sim_renderer = VideoRenderer(sim, DEFAULT_APP)
    sim_renderer.setup()
    return pr, sim_renderer


def make_overlays(pr, sim, state):
    from modules.boids import SHIP_MAST_HEIGHT
    gold = (246, 197, 110)

    def col(rgb, a):
        return pr.Color(rgb[0], rgb[1], rgb[2], int(max(0, min(255, a))))

    def overlay3d(r):
        t = state["t"]
        a = fade(t, PHASE_8B + 0.6, S(8)["end"] + 0.4, 0.6, 0.5)
        if a <= 0:
            return
        base = np.asarray(sim.ship.position, dtype=float)
        rad, hgt = 4.0, SHIP_MAST_HEIGHT
        c = col(gold, 125 * a)
        # capsule outline: rings + meridians
        for yy in (0.0, hgt * 0.5, hgt):
            pr.draw_circle_3d(pr.Vector3(base[0], base[1] + yy, base[2]), rad, pr.Vector3(1, 0, 0), 90.0, c)
        prof = []
        for k in range(9):
            ang = -math.pi / 2 + math.pi / 2 * k / 8
            prof.append((rad * math.cos(ang), rad * math.sin(ang)))
        bottom = [(x, y) for x, y in prof]
        top = [(x, hgt - y) for x, y in reversed(prof)]
        path = bottom + top
        path = [(x, y) for x, y in path]
        for m in range(12):
            phi = math.tau * m / 12
            cx, cz = math.cos(phi), math.sin(phi)
            pts = [pr.Vector3(base[0] + x * cx, base[1] + y, base[2] + x * cz) for x, y in path]
            for p0, p1 in zip(pts, pts[1:]):
                pr.draw_line_3d(p0, p1, col(gold, 70 * a))
        # birds that are inside the avoidance zone right now
        d = capsule_inside(sim)
        for i in np.where(d < rad)[0]:
            p = sim.flock.positions[i]
            pr.draw_sphere_wires(pr.Vector3(*[float(v) for v in p]), 0.45, 4, 8, col((255, 92, 80), 230 * a))

    def banner(r, t, title, sub, a):
        if a <= 0:
            return
        cx = 816
        wbox = max(r.width("bold", title), r.width("small", sub)) + 44
        x0 = cx - wbox / 2
        pr.draw_rectangle_rounded(pr.Rectangle(x0, 58, wbox, 66), 0.25, 8, pr.Color(6, 16, 24, int(200 * a)))
        pr.draw_rectangle(int(x0 + 14), 66, 4, 50, col(gold, 255 * a))
        r.text("bold", title, x0 + 28, 63, col(gold, 255 * a))
        r.text("small", sub, x0 + 28, 93, col((236, 240, 238), 245 * a))

    def overlay2d(r):
        t = state["t"]
        s = scene_at(t)
        # --- HUD highlight
        for t0, t1, name in HIGHLIGHTS:
            a = fade(t, t0, t1, 0.25, 0.25)
            if a > 0:
                y0, y1 = SECTIONS[name]
                pulse = 0.65 + 0.35 * math.sin((t - t0) * 5.0)
                x0, w0 = (18, 336) if name == "ALL" else (24, 324)
                pr.draw_rectangle_lines_ex(pr.Rectangle(x0 - 3, y0 - 3, w0 + 6, y1 - y0 + 6), 3,
                                           col(gold, 255 * a * pulse))
        # --- scene banner
        if s["id"] in BANNERS:
            if s["id"] == 8:
                a1 = fade(t, s["start"] + 0.2, PHASE_8B, 0.4, 0.3)
                a2 = fade(t, PHASE_8B + 0.3, s["end"], 0.4, 0.3)
                banner(r, t, *BANNERS[8], a1)
                banner(r, t, *BANNER_8B, a2)
            else:
                banner(r, t, *BANNERS[s["id"]], fade(t, s["start"] + 0.2, s["end"], 0.4, 0.3))
        # --- opening title card
        a = fade(t, 0.25, 7.0, 0.6, 0.6)
        if a > 0:
            cx, y0, wbox, hbox = 628, 214, 500, 150
            pr.draw_rectangle_rounded(pr.Rectangle(cx - wbox / 2, y0, wbox, hbox), 0.16, 8,
                                      pr.Color(6, 16, 24, int(205 * a)))
            r.text("title", "TROPICAL BEACH DIORAMA", cx, y0 + 18, col(gold, 255 * a), center=True)
            r.text("small", "Demo Proyek Akhir (UAS) Animasi Komputer", cx, y0 + 74,
                   col((236, 240, 238), 245 * a), center=True)
            r.text("small", "Kelompok 6   |   Python, raylib, NumPy", cx, y0 + 102,
                   col((170, 214, 220), 240 * a), center=True)
        # --- key cap of the last key pressed
        if state["key_t"] is not None and t - state["key_t"] < 1.3 and state["key"] not in ("R",):
            a = fade(t, state["key_t"], state["key_t"] + 1.3, 0.08, 0.35)
            label = "Tombol " + KEY_LABEL.get(state["key"], state["key"])
            wk = r.width("key", label) + 28
            x0 = 1262 - wk
            pr.draw_rectangle_rounded(pr.Rectangle(x0, 134, wk, 38), 0.3, 8, col((246, 197, 110), 235 * a))
            r.text("key", label, x0 + 14, 141, col((20, 24, 30), 255 * a))
        # --- subtitles
        for t0, t1, text in SUBS:
            a = fade(t, t0, t1, 0.12, 0.12)
            if a > 0:
                lines = r.wrap("sub", text, 820)
                lh = 32
                hbox = lh * len(lines) + 16
                y0 = 612 - hbox
                wbox = max(r.width("sub", ln) for ln in lines) + 36
                pr.draw_rectangle_rounded(pr.Rectangle(816 - wbox / 2, y0, wbox, hbox), 0.2, 8,
                                          pr.Color(0, 0, 0, int(165 * a)))
                for i, ln in enumerate(lines):
                    r.text("sub", ln, 816, y0 + 8 + i * lh, col((255, 255, 255), 255 * a), center=True)
        # --- end card + fades
        a = fade(t, S(9)["audio_end"] - 0.6, TOTAL + 1.0, 0.8, 0.01)
        if a > 0:
            pr.draw_rectangle(0, 0, W, H, pr.Color(4, 10, 16, int(150 * a)))
            r.text("title", "TERIMA KASIH", 640, 290, col(gold, 255 * a), center=True)
            r.text("small", "Kelompok 6   |   Tropical Beach Diorama   |   Animasi Komputer",
                   640, 346, col((236, 240, 238), 245 * a), center=True)
        k = max(1.0 - t / 0.6, (t - (TOTAL - 0.7)) / 0.7, 0.0)
        if k > 0:
            pr.draw_rectangle(0, 0, W, H, pr.Color(0, 0, 0, int(255 * min(1.0, k))))

    return overlay3d, overlay2d


def build_audio_track(ffmpeg: str, path: str) -> None:
    """Put each scene's narration at its slot on the video timeline (silence between)."""
    raw = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error",
                          "-i", os.path.join(KIT, "narration.flac"),
                          "-f", "s16le", "-ac", "1", "-ar", "48000", "-"],
                         capture_output=True, check=True).stdout
    sr = 48000
    src = np.frombuffer(raw, np.int16)
    mix = np.zeros(int(round(TOTAL * sr)), np.int16)
    for s in SCENES:
        a = int(round(s["audio_src"] * sr))
        n = int(round(s["audio_len"] * sr))
        at = int(round(s["audio_at"] * sr))
        piece = src[a:a + n][:max(0, mix.size - at)]
        mix[at:at + piece.size] = piece
    with wave.open(path, "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(sr)
        o.writeframes(mix.tobytes())


def report(out: str, work: np.ndarray, cap_ms: float, code: int) -> None:
    fps = np.minimum(60.0, 1000.0 / np.maximum(work, 1e-3))
    at60 = float(np.mean(work <= 1000.0 / 60.0 + 0.5))
    size = os.path.getsize(out) / 1e6 if os.path.exists(out) else 0.0
    print("", flush=True)
    print("================ SELESAI ================")
    print(f"file      : {out}")
    print(f"ukuran    : {size:.1f} MB, durasi {TOTAL:.1f} s, 1280x720 60 fps, ffmpeg exit {code}")
    print(f"kerja/frame (simulasi + gambar): rata-rata {work.mean():.1f} ms, p95 {np.percentile(work, 95):.1f} ms"
          f"  (biaya salin frame {cap_ms:.1f} ms tidak dihitung)")
    print(f"FPS di HUD: rata-rata {fps.mean():.1f}, minimum {fps.min():.0f}; "
          f"{at60:.0%} frame <= 16.7 ms (= 60 FPS)")
    if at60 < 0.95:
        print("Catatan: sebagian frame lebih lambat dari 16.7 ms, jadi HUD tidak selalu 60. "
              "Tutup aplikasi berat lain (browser, game) lalu rekam ulang.")
    print("=========================================", flush=True)


def plan_score(warmup: float) -> float:
    """Share of the 'interaksi ketiga' shot in which a bird is inside the ship's avoidance zone."""
    rows = run_plan(warmup, S(8)["end"])
    a, b = PHASE_8B + 0.6, S(8)["end"]
    seg = [r for r in rows if a <= r[0] <= b]
    return sum(1 for r in seg if r[2] > 0) / max(1, len(seg))


def choose_warmup() -> float:
    """The flock is chaotic, so pick a warm-up in which birds really meet the ship on cue."""
    print("Memilih warm-up: mencari saat burung mendekati kapal ketika narasi 'interaksi ketiga' "
          "(tanpa jendela, sekitar 1 menit) ...", flush=True)
    first = WARMUP_CANDIDATES[0]
    score = plan_score(first)
    print(f"  warm-up {first:g} s -> burung di zona kapal {score:.0%} dari durasi adegan", flush=True)
    if score >= 0.85:
        return first
    rest = list(WARMUP_CANDIDATES[1:])
    workers = max(1, min(len(rest), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        scores = dict(zip(rest, ex.map(plan_score, rest)))
    scores[first] = score
    for w in rest:
        print(f"  warm-up {w:g} s -> {scores[w]:.0%}", flush=True)
    best = max(scores, key=scores.get)
    print(f"  dipakai warm-up {best:g} s", flush=True)
    return best


def run_render(warmup, stills=None, out=None):
    """Render the video (out) or a few PNG frames (stills, in video seconds)."""
    from core.camera import FlyCamera
    sim = make_sim(warmup)
    clock = [0.0]
    pr, ren = build_renderer(sim, clock)
    state = {"help": True, "t": 0.0, "key": None, "key_t": None}
    director = Director(sim)
    overlay3d, overlay2d = make_overlays(pr, sim, state)
    acts = list(ACTIONS)
    cam = FlyCamera.looking_at(position=OPEN_POS, target=OPEN_TGT, speed=6.2, fov=48.0)
    n = int(round(TOTAL * FPS))
    proc = None
    if out:
        ffmpeg = find_ffmpeg()
        tmp = tempfile.mkdtemp(prefix="demo_video_")
        audio = os.path.join(tmp, "narration_mix.wav")
        fast = os.path.join(tmp, "video_fast.mkv")
        build_audio_track(ffmpeg, audio)
        # Pass 1 (while measuring): a light encoder on 2 threads, so it does not
        # steal CPU from the simulation and distort the FPS shown in the HUD.
        proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                                 "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
                                 "-i", "-", "-vf", "vflip", "-c:v", "libx264", "-preset", "ultrafast",
                                 "-crf", "16", "-threads", "2", "-pix_fmt", "yuv420p", fast],
                                stdin=subprocess.PIPE)
        print(f"Merekam {TOTAL:.1f} s video ({n} frame). Jendela raylib akan terbuka; "
              "biarkan sampai menutup sendiri.", flush=True)
    work, caps = [], []
    cap_ms = None
    want = sorted(stills or [])
    t_wall = time.perf_counter()
    fps_shown, ms_shown = 60, 1000.0 / 60
    for f in range(n):
        t = f * DT
        clock[0] = t
        state["t"] = t
        while acts and acts[0][0] <= t:
            key = acts.pop(0)[1]
            msg = press(sim, key, state)
            if msg:
                ren.notify(msg)
            state["key"], state["key_t"] = key, t
        drawing = proc is not None or (want and t >= want[0] - 1e-9)
        t0 = time.perf_counter()
        sim.update(DT)
        director.step()
        pos, tgt, fov = director.camera(t)
        d = tgt - pos
        cam.position = pos
        cam.yaw = math.atan2(d[0], d[2])
        cam.pitch = math.atan2(d[1], math.hypot(d[0], d[2]))
        cam.fov = fov
        if not drawing:
            continue
        ren.frame(cam, fps_shown, ms_shown, state["help"], overlay3d, overlay2d)
        data = ren.grab()
        total_ms = (time.perf_counter() - t0) * 1000.0
        if f % 20 == 0 or cap_ms is None:
            # a second read-back with the GPU idle = pure capture cost, not part of the program
            c0 = time.perf_counter()
            ren.grab()
            c = (time.perf_counter() - c0) * 1000.0
            cap_ms = c if cap_ms is None else 0.8 * cap_ms + 0.2 * c
        work.append(max(1.0, total_ms - cap_ms))
        caps.append(cap_ms)
        recent = work[-30:]
        mean_ms = sum(recent) / len(recent)
        fps_shown = int(min(60, round(1000.0 / max(mean_ms, 1e-3))))
        ms_shown = max(1000.0 / 60, mean_ms)
        if proc:
            proc.stdin.write(data)
        else:
            arr = np.frombuffer(data, np.uint8).reshape(H, W, 4)[::-1, :, :3]
            path = os.path.join(KIT, "preview", f"frame_{t:06.2f}.png")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_png(path, arr)
            print("  ", os.path.relpath(path, REPO), flush=True)
            want.pop(0)
            if not want:
                break
        ren.show()
        if f % 600 == 0:
            el = time.perf_counter() - t_wall
            print(f"frame {f}/{n}  video {t:6.1f}s  wall {el:6.1f}s  work {mean_ms:5.1f} ms", flush=True)
    code = 0
    if proc:
        proc.stdin.close()
        proc.wait()
        code = proc.returncode
        if code == 0:
            # Pass 2 (after measuring): final compression + narration
            print("Mengompres video akhir dan menambahkan suara (1-3 menit) ...", flush=True)
            final = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                                      "-i", fast, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                                      "-c:v", "libx264", "-preset", "slow", "-crf", "24",
                                      "-pix_fmt", "yuv420p",
                                      "-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
                                      "-c:a", "aac", "-b:a", "160k", "-ac", "2",
                                      "-movflags", "+faststart", out])
            # keep the window responsive, otherwise Windows marks it "Not Responding"
            started = time.perf_counter()
            while final.poll() is None:
                ren.show(f"Mengompres video akhir ... {time.perf_counter() - started:.0f} s  "
                         "(jangan tutup jendela ini)")
                time.sleep(0.1)
            code = final.returncode
        shutil.rmtree(tmp, ignore_errors=True)
    if work and proc:
        report(out, np.array(work), np.mean(caps), code)
    os._exit(0 if code == 0 else 1)


def run_bench(warmup, seconds=8.0):
    """Real-time run of the project's own Renderer.draw (the path main.py uses), for comparison."""
    import pyray as pr
    from config import DEFAULT_APP, MAX_FRAME_DT
    from core.camera import FlyCamera
    from core.renderer import Renderer
    sim = make_sim(warmup)
    ren = Renderer(sim, DEFAULT_APP)
    cam = FlyCamera.looking_at(position=OPEN_POS, target=OPEN_TGT, speed=6.2, fov=48.0)
    frames, sim_draw = 0, []
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < seconds:
        dt = min(pr.get_frame_time(), MAX_FRAME_DT)
        t0 = time.perf_counter()
        sim.update(dt)
        ren.draw(cam, pr.get_fps(), dt * 1000.0, False)
        sim_draw.append((time.perf_counter() - t0) * 1000.0)
        frames += 1
    wall = time.perf_counter() - t_start
    print(f"bench: {frames} frames in {wall:.1f} s => {frames / wall:.1f} FPS on screen (vsync on); "
          f"raylib get_fps={pr.get_fps()}; cpu side sim+draw mean {np.mean(sim_draw[30:]):.1f} ms", flush=True)
    os._exit(0)


def write_png(path, arr):
    import zlib, struct
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rekam video demo Tropical Beach Diorama.")
    ap.add_argument("--out", default=DEFAULT_OUT, help="file MP4 keluaran")
    ap.add_argument("--warmup", type=float, default=None,
                    help="detik simulasi sebelum frame pertama (default: dipilih otomatis)")
    ap.add_argument("--preview", type=str, default=None,
                    help="detik video, dipisah koma: simpan frame PNG ke demo_video/preview/")
    ap.add_argument("--bench", action="store_true", help="ukur FPS real-time program asli (8 detik)")
    args = ap.parse_args()
    if args.bench:
        run_bench(args.warmup or 0.0)
    warmup = args.warmup if args.warmup is not None else choose_warmup()
    if args.preview:
        run_render(warmup, stills=[float(x) for x in args.preview.split(",")])
    else:
        run_render(warmup, out=os.path.abspath(args.out))
