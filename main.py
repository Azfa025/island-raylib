"""Tropical beach diorama - UAS Computer Animation.

Run the interactive scene:
    python main.py

Headless integration / performance check (no OpenGL needed):
    python main.py --headless --seconds 8

Optional screenshot (requires a working desktop OpenGL context):
    python main.py --screenshot preview.png --frames 120
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import numpy as np

from config import DEFAULT_APP, MAX_FRAME_DT, SEED
from core.camera import FlyCamera
from core.simulation import Simulation


def _fmt_vec(v) -> str:
    return f"({v[0]:6.2f}, {v[1]:6.2f}, {v[2]:6.2f})"


def handle_module_keys(pr, sim: Simulation) -> str | None:
    """One keyboard control per animation module (listed in the H overlay).

    Holding a +/- key repeats it.  Returns a short message for the on-screen
    notice, or None when no module key was pressed this frame.
    """
    def hit(key, repeat=True) -> bool:
        return pr.is_key_pressed(key) or (repeat and pr.is_key_pressed_repeat(key))

    # A - spline: ship speed
    if hit(pr.KEY_ONE) or hit(pr.KEY_TWO):
        step = sim.SHIP_SPEED_STEP if pr.is_key_down(pr.KEY_TWO) else -sim.SHIP_SPEED_STEP
        return f"[A] Ship speed  {sim.adjust_ship_speed(step):.2f} m/s"
    # C - spring-mass: frond stiffness, and a gust that kicks the fronds
    if hit(pr.KEY_THREE, False) or hit(pr.KEY_FOUR, False):
        scale = sim.adjust_spring_stiffness(1 if pr.is_key_down(pr.KEY_FOUR) else -1)
        k = sim.palm.leaf_system.params.stiffness
        return f"[C] Frond stiffness  x{scale:.2f}  (k = {k:.0f})"
    if hit(pr.KEY_G, False):
        sim.gust_palm()
        return "[C] Gust: fronds kicked, springs pull them back"
    # D - particles: emission rate
    if hit(pr.KEY_FIVE, False) or hit(pr.KEY_SIX, False):
        scale = sim.adjust_fire(1 if pr.is_key_down(pr.KEY_SIX) else -1)
        return f"[D] Fire emission  x{scale:.1f}"
    # D - boids: separation weight
    if hit(pr.KEY_SEVEN) or hit(pr.KEY_EIGHT):
        step = sim.SEPARATION_STEP if pr.is_key_down(pr.KEY_EIGHT) else -sim.SEPARATION_STEP
        return f"[D] Boid separation weight  {sim.adjust_separation(step):.1f}"
    # F - fluid: ambient wind (also reaches the palm, birds and flames)
    if hit(pr.KEY_NINE) or hit(pr.KEY_ZERO):
        step = sim.WIND_STEP if pr.is_key_down(pr.KEY_ZERO) else -sim.WIND_STEP
        return f"[F] Ambient wind  {sim.adjust_wind(step):+.2f} m/s"
    if hit(pr.KEY_BACKSPACE, False):
        sim.reset_controls()
        return "Module parameters reset to config.py"
    return None


def run_headless(seconds: float, seed: int) -> int:
    sim = Simulation(seed=seed)
    sim.warmup(1.0)
    steps = max(1, int(round(seconds * 60.0)))
    timings = {key: 0.0 for key in sim.timings}
    t0 = time.perf_counter()
    for _ in range(steps):
        sim.update(1.0 / 60.0)
        for key in timings:
            timings[key] += sim.timings[key]
    wall = time.perf_counter() - t0
    metrics = sim.metrics()

    print("=" * 68)
    print("UAS TROPICAL BEACH DIORAMA - HEADLESS INTEGRATION CHECK")
    print("=" * 68)
    print(f"steps              : {steps} at 60 Hz  ({seconds:.2f} s simulated)")
    print(f"wall time          : {wall:.3f} s  ({wall / steps * 1000:.2f} ms/frame)")
    print()
    print(f"GLOBAL   sim/frame : {wall / steps * 1000:7.2f} ms")
    print(f"         camera     : free-fly (not instantiated headless)")
    print(f"SPLINE   speed     : {metrics['ship_speed']:.3f} m/s")
    print(f"         progress  : {metrics['ship_progress'] * 100:7.2f} %")
    print(f"PARTICLES active   : {metrics['particles']}")
    print(f"BOIDS    count     : {metrics['birds']}")
    print(f"         avg vel   : {_fmt_vec(metrics['flock_velocity'])} m/s")
    print(f"FLUID    grid      : {metrics['fluid_grid']}")
    print(f"         step time : {metrics['fluid_ms']:7.2f} ms")
    print(f"         max dens  : {sim.fluid.max_density:7.3f}")
    print(f"SPRING   max disp  : {metrics['leaf_displacement']:7.3f} m")
    print(f"WIND     at fire   : {_fmt_vec(metrics['fire_wind'])} m/s")
    print()
    print("module averages:")
    for key, value in timings.items():
        print(f"  {key:<10} {value / steps:7.2f} ms")
    print("=" * 68)

    checks = {
        "fluid finite": bool(np.all(np.isfinite(sim.fluid.u)) and
                             np.all(np.isfinite(sim.fluid.v)) and
                             np.all(np.isfinite(sim.fluid.density))),
        "ship on path": bool(np.isfinite(sim.ship.position).all()),
        "leaves finite": bool(np.all(np.isfinite(sim.palm.leaf_system.positions))),
        "birds finite": bool(np.all(np.isfinite(sim.flock.positions))),
        "particles finite": bool(np.all(np.isfinite(sim.particles.positions))),
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        return 1
    return 0


def run_window(seed: int, screenshot: str | None, frames: int, show_help: bool) -> int:
    # Imported here so --headless can run on machines without an OpenGL context.
    import pyray as pr
    from core.renderer import Renderer

    config = DEFAULT_APP
    simulation = Simulation(config, seed=seed)
    simulation.warmup(2.2)
    try:
        renderer = Renderer(simulation, config)
    except Exception as exc:  # noqa: BLE001 - present a useful CLI error
        print("ERROR: could not initialise the raylib/OpenGL window.", file=sys.stderr)
        print(f"       {exc}", file=sys.stderr)
        print("       Run 'python main.py --headless --seconds 8' to verify the", file=sys.stderr)
        print("       simulation on a headless machine.", file=sys.stderr)
        return 1

    camera = FlyCamera.looking_at(
        position=(-7.5, 7.2, 19.0),
        target=(-1.6, 3.0, 0.0),
        speed=6.2,
        fov=48.0,
    )
    mouse_captured = True
    frame_index = 0
    exit_code = 0
    interactive = screenshot is None
    try:
        while not pr.window_should_close():
            dt = min(pr.get_frame_time(), MAX_FRAME_DT)
            fps = pr.get_fps()
            frame_ms = dt * 1000.0

            if interactive:
                if pr.is_key_pressed(pr.KEY_ESCAPE):
                    break
                if pr.is_key_pressed(pr.KEY_H):
                    show_help = not show_help
                if pr.is_key_pressed(pr.KEY_R):
                    camera.reset()
                if pr.is_key_pressed(pr.KEY_TAB):
                    mouse_captured = not mouse_captured
                    if mouse_captured:
                        pr.disable_cursor()
                    else:
                        pr.enable_cursor()
                message = handle_module_keys(pr, simulation)
                if message:
                    renderer.notify(message)

            mouse_dx = mouse_dy = 0.0
            if interactive and mouse_captured:
                delta = pr.get_mouse_delta()
                mouse_dx = max(-90.0, min(90.0, float(delta.x)))
                mouse_dy = max(-90.0, min(90.0, float(delta.y)))

            forward_axis = 0.0
            strafe_axis = 0.0
            vertical_axis = 0.0
            boost = False
            if interactive:
                forward_axis = (1.0 if pr.is_key_down(pr.KEY_W) else 0.0) - \
                               (1.0 if pr.is_key_down(pr.KEY_S) else 0.0)
                strafe_axis = (1.0 if pr.is_key_down(pr.KEY_D) else 0.0) - \
                              (1.0 if pr.is_key_down(pr.KEY_A) else 0.0)
                vertical_axis = (1.0 if pr.is_key_down(pr.KEY_Q) else 0.0) - \
                                (1.0 if pr.is_key_down(pr.KEY_E) else 0.0)
                boost = (pr.is_key_down(pr.KEY_LEFT_SHIFT) or
                         pr.is_key_down(pr.KEY_RIGHT_SHIFT))

            camera.update(dt, forward_axis=forward_axis, strafe_axis=strafe_axis,
                          vertical_axis=vertical_axis, mouse_dx=mouse_dx,
                          mouse_dy=mouse_dy, boost=boost)
            simulation.update(dt)
            frame_index += 1
            shot = None
            if screenshot is not None and frame_index >= frames:
                shot = screenshot
            renderer.draw(camera, fps, frame_ms, show_help, screenshot=shot)
            if shot is not None:
                print(f"screenshot written to {shot}", flush=True)
                break
    except Exception:  # noqa: BLE001 - report a clean traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        renderer.close()
        # The raylib/GLFW Python binding on this build can access-violate while
        # Python tears down its CFFI objects after the window is closed.  All
        # GPU resources are already released, so terminate the process now.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tropical beach 3D diorama")
    parser.add_argument("--headless", action="store_true",
                        help="run the simulation without opening a window")
    parser.add_argument("--seconds", type=float, default=8.0,
                        help="headless simulation duration (default 8)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--screenshot", type=str, default=None,
                        help="write a screenshot after --frames frames")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--no-help", action="store_true",
                        help="start with the controls overlay hidden")
    args = parser.parse_args(argv)

    if args.headless:
        return run_headless(args.seconds, args.seed)
    return run_window(args.seed, args.screenshot, args.frames, not args.no_help)


if __name__ == "__main__":
    raise SystemExit(main())
