# Tropical Beach Diorama - UAS Computer Animation

An interactive, real-time 3D miniature tropical island built with **Python 3**,
**raylib (pyray)** and **NumPy**. It demonstrates the animation algorithms from
the course: Catmull-Rom splines, spring-mass systems, a custom particle system,
Reynolds boids, and a grid-based Eulerian fluid.

The scene contains exactly one coconut palm, one purple campfire, one sailing
ship, a flock of birds, animated turquoise water, rising smoke, rocks, grass and
a layered rock diorama pedestal. All geometry is procedural and rendered as real
3D triangles; no 2D sprite billboards are used for the environment.

![Interactive diorama](docs/screenshot.png)

*Actual raylib capture at 1280x720. A second,
headless software-rendered preview is in `docs/preview.png`.*

---

## 1. Quick start

### Use the repository's existing environment (Windows)

```powershell
cd D:\Kuliah\animasi_komputer\UAS
..\.venv\Scripts\python.exe main.py
```

The repository already has Python 3.14, raylib 6.2.0.0 and NumPy 2.5.4 installed
in `D:\Kuliah\animasi_komputer\.venv`.

### Fresh environment

```powershell
cd D:\Kuliah\animasi_komputer\UAS
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Tested with **Python 3.14.7**, **raylib 6.2.0.0** and **NumPy 2.5.4** on
Windows 11 / Intel UHD Graphics (OpenGL 3.3). The code uses Python 3.10+ syntax.

### Headless verification (no window / no GPU required)

```powershell
python main.py --headless --seconds 8
```

This runs the entire simulation, prints every required measurement, and checks
that the fluid, ship, leaves, birds and particles remain finite.

### Reproducible screenshot

```powershell
python main.py --screenshot docs\screenshot.png --frames 120 --no-help
```

Screenshot mode disables input so the camera is deterministic. (The screenshot
is taken inside the frame, before the buffer swap.)

### Offline software preview

```powershell
python tools\preview.py --out docs\preview.png --seconds 4
```

This rasterises the exact same `MeshData` with a NumPy z-buffer. It is a
development aid for machines without OpenGL and is not the interactive app.

### Demo video (UAS)

```powershell
python -m pip install -r demo_video\requirements.txt
python demo_video\record_demo.py
```

Records the narrated 2:46 demo video (every module and every interaction, with
subtitles) to `Video_Demo_Tropical_Beach_Diorama.mp4`. See
[demo_video/README.md](demo_video/README.md).

---

## 2. Controls

The mouse is captured at startup. Press `TAB` to release or recapture it.

| Input | Action |
|---|---|
| `W` / `S` | Move forward / backward along the **full 3D view vector** (vertical component included) |
| `A` / `D` | Strafe left / right relative to camera yaw |
| `Q` / `E` | Move up / down along world `+Y` |
| `SHIFT` | Boost movement speed (x2.8) |
| Mouse | Yaw + pitch look, sensitivity 0.0024, pitch clamped to +/-89 degrees |
| `TAB` | Release / recapture the mouse |
| `R` | Reset the camera to the opening composition |
| `H` | Show / hide the controls overlay |
| `ESC` | Exit |

**Module controls.** Each animation module has its own keys, and each one changes
real simulation state, not only the picture. The current value is shown in the
HUD (gold once it differs from `config.py`), and a short notice appears at the
bottom of the screen after each key press. `1`/`2`, `7`/`8` and `9`/`0` repeat
while held.

| Input | Module | What changes in the simulation | Range |
|---|---|---|---|
| `1` / `2` | A - Spline | ship speed along the arc-length table (`Ship.speed`) | 0.25-4.0 m/s, step 0.25 |
| `3` / `4` | C - Spring-mass | stiffness of every frond spring (structural, bending, root, shape memory) | x0.25, x0.5, x1, x1.5, x2 |
| `G` | C - Spring-mass | gust: adds a velocity kick to every frond mass; the springs pull them back | 4.5 m/s at the tips |
| `5` / `6` | D - Particles | emission rate of flames, sparks and embers; the flame mesh, its glow and the smoke source follow it | x0 (fire dies out) to x3 |
| `7` / `8` | D - Boids | separation weight of the flock rules | 0-9, step 0.9 (default 3.6) |
| `9` / `0` | F - Fluid | ambient wind of the grid; it also reaches the palm, the birds and the fire | -3 to +3 m/s, step 0.5 |
| `BACKSPACE` | all | reset every module parameter to `config.py` | |

The key mapping lives in `handle_module_keys()` in `main.py`; the methods it calls
(`Simulation.adjust_ship_speed`, `adjust_spring_stiffness`, `gust_palm`,
`adjust_fire`, `adjust_separation`, `adjust_wind`, `reset_controls`) are in
`core/simulation.py` and are tested in `tests/test_controls.py`.

W/S deliberately does **not** flatten the forward vector onto XZ. Looking down
and pressing `W` descends as well as moves forward. The camera math and its unit
tests are in `core/camera.py` and `tests/test_camera.py`.

![Controls overlay](docs/help.png)

*The help overlay (`H`) lists the camera keys and the module keys. The same
screen also shows every required HUD metric and the current module values.*

---

## 3. What is on screen

* One prominent coconut palm with 19 spring-mass fronds (young upright ones in
  the centre, two dry ones hanging at the bottom), fluttering leaflets, a ringed
  trunk that sways, roots, ripe and green coconuts, and a moving shadow on the sand.
* One purple campfire: stone ring, charred logs, emissive coals, licking
  teardrop flames, additive flame/spark/ember particles, and smoke generated
  from the Eulerian fluid density.
* One wooden sailing ship with a hull, deck, cabin, lantern, mast, boom,
  breathing mainsail and jib, rigging, waving flag and a fading wake. It follows a closed
  Catmull-Rom route with arc-length constant speed, tangent orientation and
  wave-driven pitch/roll/bobbing.
* A flock of 26 boids with separation, alignment, cohesion, ship avoidance,
  palm-crown avoidance, soft island bounds, and fluid wind response. The wings
  have two joints and alternate between flapping and gliding.
* Turquoise ocean with three analytic wave trains, depth tinting, shore foam,
  animated surf and a sandy diorama rim.
* Golden sand, rocks, bushes, wind-blown grass tufts, flowers, starfish, coconuts, driftwood
  and low-poly clouds.
* An on-screen debug HUD with every required measurement.

---

## 4. Architecture

```
UAS/
  main.py                     entry point, input, loop, headless mode
  config.py                   palette, world layout and every tunable parameter
  core/
    mathx.py                  vector, Catmull-Rom, smoothstep, bilinear helpers
    terrain.py                island height and analytic ocean wave functions
    geometry.py               MeshBuilder + MeshData, baked lambert shading
    camera.py                 pure free-fly camera mathematics
    simulation.py             module ownership, update order, interactions, timings
    renderer.py               the only pyray file: 3D passes, effects, debug HUD
  modules/
    spline.py                 closed Catmull-Rom + cumulative arc-length LUT
    spring_mass.py            single chain reference + batched 19-frond crown
    particles.py              pre-allocated NumPy particle pools
    boids.py                  Reynolds flock with obstacles and wind
    fluid.py                  stable-fluids grid, wind sampling, smoke source
  environment/
    beach.py                  terrain mesh, rocks, vegetation, diorama pedestal
    ocean.py                  animated non-indexed ocean mesh
    palm.py                   swaying trunk, coconuts, frond geometry, palm shadow
    grass.py                  grass tufts bending with the wind
    campfire.py               fire pit, animated flames, density -> smoke puffs
    ship.py                   ship mesh, moving sails/flag, route, buoyancy, wake
    birds.py                  batched low-poly bird triangles
    clouds.py                 distant cloud clusters
  tests/                      62 unittest checks, no OpenGL required
  tools/preview.py            NumPy software rasteriser
  docs/screenshot.png         actual raylib capture
  docs/help.png               controls overlay
  docs/preview.png            offline software preview
  requirements.txt
  README.md
```

**Separation of concerns**

* `modules/*` and all geometry/state files are pure NumPy/Python; they never
  import pyray. This is what lets the mathematics run under `unittest` and in
  `--headless` mode without a graphics device.
* `core/renderer.py` is the single rendering boundary. It uploads static meshes
  once and reuses pre-sized dynamic buffers for everything that deforms.
* `config.py` owns all tunable values. Behaviour is not hidden in magic
  constants inside update loops.
* Every module exposes measurable state used by the HUD and headless report.

---

## 5. Animation algorithms

### 5.1 Catmull-Rom spline and the ship

Uniform Catmull-Rom segment from `P1` to `P2`:

```
P(t) = 0.5 * [ 2P1
             + (-P0 + P2) t
             + (2P0 - 5P1 + 4P2 - P3) t^2
             + (-P0 + 3P1 - 3P2 + P3) t^3 ]
```

The analytic derivative is used for the tangent. For the closed route around
the island, the path is pre-sampled at 56 samples/segment, every sample-to-sample
distance is accumulated into an arc-length table, and the ship is moved by
`distance += speed * dt`. Looking up a travelled distance gives approximately
constant world-space speed (`1.55 m/s`), independent of segment length.

The ship yaw comes from `atan2(tangent.x, tangent.z)`. Pitch and roll come from
sampling the analytic ocean height at the bow, stern, port and starboard, plus a
small smooth bobbing sine. The wake is a fading ribbon built from the recent
stern trail. The unit test checks chord-length variation under 1%.

### 5.2 Spring-mass palm

The palm stacks three motions, from slow to fast:

1. **Trunk:** the crown offset `x` is one damped spring driven by the wind,
   `x'' = -k x - c x' + gain * wind` (`k = 5`, `c = 0.7`). Every trunk vertex moves
   by `x * (height / total height)^2`, like a beam clamped at the base.
2. **Fronds:** spring-mass chains whose roots are carried by the trunk (below).
3. **Leaflets:** a small travelling sine in `build_leaf_mesh`.

Each frond is a chain of six movable point masses with a pinned root:

* structural springs between `i` and `i+1` (`k = 250`),
* bending springs between `i` and `i+2` (`k = 70`) that preserve the initial arc,
* a torsional root spring (`k = 260`) that keeps the frond arch instead of
  letting it hinge straight down,
* a weak shape-memory spring (`k = 16` at the stem, fading to the tip) that pulls
  each mass back to the grown arch, so wind does not sweep the crown to one side,
* gravity, viscous damping (`c = 1.45`), wind drag and turbulent flutter,
* semi-implicit (symplectic) Euler with 3 substeps per 60 Hz frame.

The crown is simulated as batched `(19 fronds, 7 nodes, 3)` arrays. Wind is
sampled once per frame and reused by all substeps. Fronds are placed with the
golden angle, from youngest to oldest. Each frame a Catmull-Rom curve is drawn
through the seven masses to get a smooth rib with 26 samples, and every sample
carries a folded leaflet on both sides. Maximum displacement (relative to the
swaying crown) is reported in the HUD.

The palm shadow is the same geometry projected along the sun direction onto
`island_height(x, z)`, so it moves with the leaves.

### 5.3 Particle system and boids

**Particles.** State is stored in pre-allocated NumPy arrays: position, velocity,
acceleration, age, lifetime, size, base colour, kind and phase. A ring buffer
spawns three families:

| Family | Rate | Behaviour |
|---|---|---|
| Flame | 80/s | buoyancy, turbulence, lavender -> deep purple, additive billboards |
| Spark | 12/s | upward burst, gravity, fast flicker |
| Ember | 5.5/s | slow buoyant drift with the wind |

There are no Python particle objects and no allocation in the update loop.
The final alpha/size are computed from the normalised age. A small emissive
flame mesh, bent by a travelling wave that grows with height, guarantees a
readable purple silhouette at a distance.
The lifecycle test emits, disables emission, and verifies every particle dies
within its lifetime.

**Boids.** Reynolds steering with pairwise NumPy matrices (26 birds is small):

```
separation = -sum( (Pj - Pi) / |Pj - Pi|^2 )
alignment  = mean( Vj ) - Vi
cohesion   = mean( Pj ) - Pi
```

Each force is clamped, accelerations are limited to `12 m/s^2`, speeds are
clamped to `3.1 ... 6.8 m/s`, and the result is integrated with the shared dt.
Additional forces: fluid wind drag, a weak global centroid pull, soft radial and
altitude bounds, a palm-crown sphere, an island sphere, and a **moving ship
capsule** (with anticipation and an upward bias). Flock polarisation and average
velocity are displayed.

### 5.4 Grid-based Eulerian fluid

`modules/fluid.py` implements the Stable Fluids pipeline (Stam, 1999):

```
add buoyancy / ambient wind
  -> advect velocity (semi-Lagrangian backtrace)
  -> diffuse velocity (Jacobi)
  -> pressure projection (22 Jacobi iterations, open top/sides)
  -> advect density
  -> diffuse density
  -> dissipate
  -> inject smoke at the fire
```

The grid is a vertical slice through the campfire: **56 x 28** cells over
`14 m x 7 m` (approx. 0.255 m cells). Velocity is stored in **world m/s**, so
other modules can use it directly. Density is injected at the bottom centre with
a Gaussian source; buoyancy raises it, the ambient wind (`-1.05 m/s`, gusting)
bends it, and dissipation lets it fade. The pressure projection measurably
reduces divergence (tested).

The rendered smoke is derived from the actual density grid: every cell above a
density threshold contributes a soft volumetric billboard, sorted back-to-front.
This makes the Eulerian simulation visible without using one large rectangular
quad.

### 5.5 Free-fly camera

```
forward = ( sin(yaw) cos(pitch), sin(pitch), cos(yaw) cos(pitch) )
right   = ( -cos(yaw), 0, sin(yaw) )
move    = forward * W/S + right * D/A + world_up * Q/E
position += normalize(move) * speed * (SHIFT ? 2.8 : 1) * dt
```

Pitch is limited to +/-89 degrees, yaw wraps to `[-pi, pi]`, mouse delta is
clamped to avoid window-focus jumps, and all translation uses the shared dt.
The unit tests explicitly verify that downward-looking W movement has a negative
Y component and that strafing is perpendicular to forward.

### 5.6 Ocean, terrain and ship buoyancy

The ocean is a polar, non-indexed mesh of 48 x 24 quads (4608 triangles). Three
sine waves are attenuated near the island and at the diorama rim. Vertex colours
blend shallow turquoise, mid cyan and deep blue, with animated foam at the
shoreline and rim. The ship's buoyancy samples the same `wave_height()` function,
so the visual water and the physics agree.

---

## 6. Required interactions (real simulation state)

1. **Fluid grid -> spring-mass leaves.** `Simulation.update()` passes
   `FluidGrid.wind_at(x, y)` into every frond node. Changing the fire plume or
   ambient wind changes the leaf node velocities, not just their appearance.
2. **Fluid grid -> boids.** `FluidGrid.wind_at_many(x, y, z)` is passed into
   `Flock.update()` and enters the steering acceleration as relative wind drag.
3. **Ship -> boids.** The ship position and velocity are passed into the flock;
   a moving vertical capsule repels nearby birds, with an anticipatory sideways
   component and upward bias.
4. **Ocean -> ship** (extra): wave height and slope drive the ship's bobbing,
   pitch and roll.
5. **Fluid -> particles** (extra): the fire particles are dragged by the sampled
   wind at the fire.

The mathematical effect is verified by unit tests (wind changes bird velocity,
ship avoidance increases distance, wind changes the leaf equilibrium) and by the
headless integration test.

The wind key (`9`/`0`, module F) makes these interactions visible during a demo:
reversing the ambient wind turns the smoke, bends the palm crown the other way,
drags the flames and shifts the flock, because all of them read the same fluid
grid.

---

## 7. Debug interface

The left HUD is always drawn; `H` toggles the larger controls help panel.

| Group | Measurements |
|---|---|
| GLOBAL | FPS, frame time (ms), simulation total (ms), camera position |
| SPLINE | ship speed, path progress bar and percentage |
| PARTICLES | active particle count, emission rate multiplier |
| BOIDS | bird count, average flock velocity vector, separation weight / nearest-neighbour distance |
| FLUID | grid resolution (56 x 28), per-step time (ms), ambient wind |
| SPRING-MASS | maximum frond displacement (m), frond stiffness multiplier and `k` |
| INTERACTIONS | sampled wind at the fire, and live status of the three interactions |

Each group header also names its module keys (for example `keys 1 / 2`), and a
value changed with those keys is drawn in gold. A crosshair, title chip, compact
control hint and a short notice after each module key complete the overlay.

---

## 8. Performance

The frame rate depends on the laptop. At 1280x720 with no MSAA:

| Machine | Live frame rate |
|---|---|
| Laptops of two team members | steady **60 FPS** (the `TARGET_FPS` cap) |
| Laptop with AMD Radeon integrated graphics, on battery, Balanced power plan | about **45 FPS** (22.3 ms mean frame, 25.8 ms p95, measured over 13 s) |

The program is the same on all three machines, so the lower rate comes from the
weaker laptop, not from the code. On that laptop:

* Headless simulation: **6.7-9.6 ms/frame** depending on host load
  (for example fluid 1.88, palm 0.99, boids 0.94, ocean 2.33, particles 0.46,
  ship 0.11 ms over 480 steps).
* The rest of the 22 ms frame is drawing and uploading the dynamic meshes
  (ocean, fronds, birds, grass, sails, flames) every frame, which costs more on
  integrated graphics and a CPU in battery mode.
* Startup static mesh build is about 1.5 s.

Optimisations used:

* static geometry uploaded once to VBOs;
* ocean, palm, birds, grass, sails and flames use pre-sized dynamic buffers (`update_mesh_buffer`);
* batched frond simulation and wind sampling across all 19 fronds;
* float32 arrays for per-frame ocean and frond geometry;
* vectorised particles and boid pairwise math;
* 56x28 fluid instead of 64x32, 48x24 ocean instead of 64x32;
* MSAA disabled (4x MSAA was the main cause of frame-time loss on Intel UHD);
* max frame dt clamped to 1/30 s and fluid substepped to preserve stability.

Performance varies with the host load and GPU. The HUD is the authoritative live
measurement. For a live demo, use one of the laptops that reach 60 FPS, or plug
the weaker laptop into its charger and select the best-performance power mode.

---

## 9. Tests

```powershell
cd D:\Kuliah\animasi_komputer\UAS
python -m unittest discover -s tests -v
```

**62 tests pass** (about 60 s; most of it is `test_controls.py`, which runs
several short simulations) and require no window or GPU:

| Test file | What is checked |
|---|---|
| `test_spline.py` | interpolation of control points, closed seams, C1 tangent continuity, finite-difference tangent, approximately constant arc-length speed, open curves |
| `test_camera.py` | full 3D W direction (including downward), diagonal normalization, dt scaling, strafe perpendicularity, Q/E world Y, boost, pitch clamp, yaw wrap, look-at |
| `test_spring_mass.py` | connected chain, pinned root, stability under calm and strong wind, wind changes equilibrium, batched crown |
| `test_palm.py` | trunk sway is bounded and keeps moving, fixed trunk base, fronds follow the crown, crown is not swept to one side, constant mesh size, shadow above the sand, fixed grass roots |
| `test_particles.py` | emission, three families, finite state, flames rise, complete lifecycle, ring-buffer capacity |
| `test_boids.py` | flock stability/polarisation, separation pushes apart, alignment turns headings, wind changes velocity, ship avoidance |
| `test_fluid.py` | injection, smoke rise, pressure projection reduces divergence, 1200-step stability, low-frame-rate stability, directional wind, vectorised/scalar sampler agreement, dt accumulation |
| `test_simulation.py` | full 2-second integration, finite state, metrics present, ship path movement, fluid->palm and fluid->boid wind path, dynamic leaf/bird mesh builds |
| `test_controls.py` | every module key: ship speed changes the distance travelled, softer fronds bend further, the gust kicks and the springs recover, emission scale changes the particle count (x0 lets the fire die out: particles, flame mesh, glow and smoke source), the flame follows the emission smoothly, separation weight changes bird spacing, reversed wind reaches the fire and the palm, reset restores `config.py`, and the key mapping in `main.py` |

Additional manual verification: the live raylib window was launched and captured
with `--screenshot ... --frames 120 --no-help`; the resulting `docs/screenshot.png`
is the actual OpenGL output. The headless report passes all finite-state checks.

---

## 10. Academic references

* **Catmull, E. and Rom, R.** (1974). *A Class of Local Interpolating Splines.*
  Computer Aided Geometric Design.
* **Parent, R.** (2012). *Computer Animation: Algorithms and Techniques*,
  3rd edition. Morgan Kaufmann. (Course textbook; curve interpolation, particles,
  behavioral animation, fluid animation.)
* **Stam, J.** (1999). *Stable Fluids.* Proceedings of SIGGRAPH 1999.
* **Reynolds, C. W.** (1987). *Flocks, Herds, and Schools: A Distributed
  Behavioral Model.* Proceedings of SIGGRAPH 1987.
* Course material: **Pertemuan 7** (Catmull-Rom and control of speed),
  **Pertemuan 14** (Euler / Verlet / RK4 integration), **Pertemuan 15**
  (spring-mass systems).
* **raylib** documentation and examples, https://www.raylib.com
* **NumPy** documentation, https://numpy.org/doc

No external art assets, models, textures or starter code were used. Every mesh
is generated procedurally by the project; all animation algorithms are
implemented here.

---

## 11. Known limitations and notes

* The fluid is a **2D vertical Eulerian slice** (x, y), as specified for the
  campfire smoke. Rendering it as depth-offset soft billboards gives a volumetric
  reading without pretending it is a full 3D Navier-Stokes solve.
* Lighting is baked per vertex (Lambert + warm/cool tint); there are no real-time
  shadow maps. Only the palm casts a moving (planar projected) shadow. Contact darkening around the palm and fire is baked into sand.
* Bird obstacle avoidance uses spheres and a vertical ship capsule, not triangle
  collision.
* Fronds are independent spring chains; they do not collide with each other or
  the trunk.
* The sky is a stylised gradient and the clouds are low-poly geometry; there is
  no HDR/atmospheric scattering.
* `os._exit()` is used after releasing raylib resources because the raylib 6.2
  Python CFFI binding on this Python 3.14 build can access-violate during Python
  interpreter teardown after `CloseWindow`. The GPU resources are explicitly
  unloaded first, and the process exits with the intended code.
* The software preview (`tools/preview.py`) is an approximate z-buffer renderer:
  no shaders, no MSAA, simplified particle blending. It is not used by the app.
* `raylib` 5.x has different C signatures for `DrawMesh`,
  `ImageDrawCircleGradient`, `DrawCircleGradient` and `UpdateMeshBuffer`.
  `requirements.txt` therefore pins raylib 6.2.0.0.

---

## 12. Troubleshooting

**`ModuleNotFoundError: No module named 'pyray'`**
```powershell
python -m pip install -r requirements.txt
```
The `raylib` wheel provides both `pyray` and `raylib`.

**GLFW / OpenGL window fails to initialise**
Run the headless check first:
```powershell
python main.py --headless --seconds 8
```
If that passes, the project code is fine; the machine needs an OpenGL 3.3 desktop
session (or a GPU driver update). Remote/headless sessions often have no GLFW
display.

**Black screenshot**
Use the built-in screenshot mode, which reads the framebuffer before the buffer
swap:
```powershell
python main.py --screenshot docs\shot.png --frames 60 --no-help
```

**FPS below 60**
This happens on lower-end laptops; two of the team's laptops run at a steady
60 FPS and one with integrated graphics runs at about 45 FPS (see section 8).
Plug in the charger and choose the best-performance power mode (laptops slow
down on battery), close other GPU/CPU-heavy applications, use the default
1280x720 window, and ensure raylib 6.2.0.0 is installed. The HUD's `Simulation`
line separates CPU simulation from rendering. MSAA is intentionally disabled
for integrated graphics.

**The program exits on close**
That is the explicit `os._exit` teardown workaround described above; all meshes,
textures, materials and the window are released first. Exit code is 0.

---

## 13. License / academic use

Created for the UAS (final examination) of the Computer Animation course.
Free to study, run and modify for academic purposes. Third-party libraries retain
their own licenses (raylib is zlib-licensed; NumPy is BSD-licensed).
