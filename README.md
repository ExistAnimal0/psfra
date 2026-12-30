# PSFRA — Physics Solver For Robotics Applications

A self-made physics engine, ISAAC-style ambitions, from-scratch core.
Pure Python + numpy, 2D **and 3D** rigid bodies, built for robotics
experiments and evolutionary training of neural-net agents.

```
bodies ── materials (grip, deformation) ── joints (arms, motors, limits)
  │
  ├── thrusters with rotation-thrust curves (wire a PID or an NN to them)
  ├── cameras (RGB render, feed yolo/torch straight in)
  ├── python scripts with full imports, hooked into the step loop
  └── evolution: top-5 × 10 children + 25 random × 2 children,
      plus the "delta" operator (bottom/top NN delta × x on the winner)
```

## Quick start

```bash
cd /home/joao/Projects/psfra
PY=/home/joao/Projects/.venv/bin/python   # or any python3 with numpy + Pillow

$PY -m psfra demo --frames demo.gif                 # random-brain lander
$PY -m psfra evolve --generations 10 --frames r.gif # evolved landers
$PY -m psfra evolve --mode delta                    # the delta operator
$PY -m psfra script examples/pid_thruster.py        # PID -> propeller

$PY -m psfra demo3d --frames demo3d.gif             # 3D random-brain lander
$PY -m psfra evolve3d --generations 10 --frames r3d.gif
$PY -m psfra script3d my_3d_script.py               # 3D world + script

$PY -m psfra script examples/pid_thruster.py --view 8000      # watch it live
$PY -m psfra script examples/showcase.py --realtime --view 8000  # a busy scene

$PY -m unittest discover -s tests                   # 82 tests (2D + 3D + viewer)
```

## Live preview

There is no window-manager GUI. `psfra/viewer.py` serves a running world to a
browser as an MJPEG stream, using only the stdlib (`http.server`) — so it works
over ssh, on a headless box, or inside a container.

```bash
$PY -m psfra script examples/showcase.py --realtime --view 8000
```

That scene is the one worth watching: a supported ramp feeding balls and blocks
of mixed materials into a pit, a two-link servo arm sweeping overhead, a PID
hover, and a hopper dropping a new body every few seconds.

Open `http://127.0.0.1:8000/`. The run keeps serving its final frame until
Ctrl-C. `--frames` still writes the GIF; both can be used together.

**`--realtime` matters for viewing.** By default `World.run` burns through
simulation time as fast as the CPU allows, so a live stream settles within a
second. `--realtime` paces the loop to wall-clock (`World.run(seconds,
realtime=True)`), which is what makes it watchable.

From library code the viewer hangs on the same `on_step` hook the cameras use:

```python
from psfra import Camera, Viewer, World

world = World()
world.add_ground()
world.add_box(1.0, 1.0, pos=(0.0, 3.0))
cam = Camera(width=640, height=400)

with Viewer(cam.render) as view:      # prints the URL
    world.run(10.0, on_step=view.step)
    view.wait()                       # hold the last frame until Ctrl-C
```

`Viewer(render, host="127.0.0.1", port=8000, fps=12, quality=80)` takes any
callable that returns a PIL image — wrap `cam.follow` in it to track a body.
Endpoints: `/` (page), `/stream` (MJPEG), `/latest` (one JPEG), `/info` (JSON:
frames, time, bodies). `port=0` picks a free port. Nothing in the solver is
touched; the simulation runs in the main thread and the HTTP thread only reads
the newest frame.

## Library use

```python
import numpy as np
from psfra import (World, Body, Polygon, box_verts, Circle, Material,
                   RevoluteJoint, Thruster, ThrustCurve, PID, MLP, Agent,
                   Camera, Evolver, EvolveConfig)

world = World(gravity=(0, -9.81))
world.add_ground()
box = world.add_box(1.0, 1.0, pos=(0, 5), material=Material("rubber-ish", friction=1.1))
ball = world.add_circle(0.4, pos=(2, 6), material=Material("bouncy", restitution=0.9))

arm_base = world.add_box(0.5, 0.5, pos=(0, 1), static=True)
arm = world.add_box(2.0, 0.2, pos=(1.2, 1))
joint = world.add_joint(arm_base, arm, anchor=(0.25, 1),
                        motor={"target": 0.8, "kp": 200, "kd": 20},
                        limits=(-1.5, 1.5))

world.run(5.0)
```

### 3D

The 3D engine mirrors the 2D one — same materials, thrusters, agents,
evolver and scripts, with quaternions, sphere/box shapes, ball and
revolute joints, and a perspective camera.

```python
import numpy as np
from psfra import (World3D, Box3D, Sphere3D, Body3D, Thruster3D, ThrustCurve,
                   Camera3D, qaxis_angle, MLP, Agent)

world = World3D(gravity=(0, 0, -9.81))
world.add_ground(size=(60, 60))
crate = world.add_box((1, 1, 1), pos=(0, 0, 5), material=None)
ball = world.add_sphere(0.4, pos=(2, 0, 6))

# joints: ball (free-spin pin) and revolute (hinge with motor + limits)
world.add_ball_joint(body_a, body_b, anchor=(0, 0, 1))
hinge = world.add_revolute(base, arm, anchor=(0, 0, 1), axis=(0, 0, 1),
                           motor={"target": 1.0, "kp": 40, "kd": 4},
                           limits=(-1.5, 1.5))

t = Thruster3D(crate, anchor_local=(0, 0, -0.5), direction_local=(0, 0, 1),
               curve=ThrustCurve([0, 1000], [0, 45]))
t.input = 600
world.add_thruster(t)

cam = Camera3D(pos=(7, -9, 5), target=(0, 0, 1))
img = cam.render(world)          # PIL image; render_array for vision models

# the 3D landing task is a drop-in template for evolution:
from psfra.tasks3d import NN_SIZES, make_landing_agent, landing_episode
agent = make_landing_agent(MLP(NN_SIZES).params)
score = landing_episode(agent)
```

3D collision: sphere/sphere, sphere/box (incl. centre-inside-box), and
box/box via 15-axis SAT (6 face normals + 9 edge crosses) with
reference/incident face clipping — up to 4 contact points per pair.
Pure edge-edge overlap is not yet supported (returns no contact).

### Materials

`Material(name, friction, restitution, density, deformation, color)` —
`friction` is grip (0 = ice, ~1 = rubber), `deformation` 0..1 makes
contacts soft (lower Baumgarte beta, bigger slop → bodies sink in).
Presets: `RUBBER ICE STEEL WOOD FOAM GLASS`, or `psfra.materials.get(name)`.
The same materials drive both engines (density is 2D area / 3D volume
based; pass `density=` to 3D shapes for mass).

### Arms

Chain `RevoluteJoint`s between bodies (3D: `RevoluteJoint3D` adds axis
alignment). The motor is a PD servo on the relative angle
(`{"target": rad, "kp", "kd", "max_torque"}`) or on relative angular
velocity (`{"omega": ...}`); `limits=(lo, hi)` clamps the joint.
Retarget from a script each step with `joint.set_motor(...)`.

### Thrusters / propellers

```python
thr = Thruster(body, anchor_local=(0, -0.3), direction_local=(0, 1),
               curve=ThrustCurve([0, 500, 1000], [0, 12, 30]),
               rpm_range=(0, 1000))
thr.input = 400          # rpm setpoint — you, a PID, or an NN write this
```

`direction_local` is the direction of the force on the body. The curve is
piecewise-linear and clamped; the input clamps to `rpm_range`. Wire a PID
(`psfra.PID`) to hold altitude — see `examples/pid_thruster.py`.
`Thruster3D` is identical with 3D anchors/directions.

### Cameras & scripts

`Camera(x, y, zoom, width, height).render(world)` → PIL image;
`render_array` → RGB uint8 array for vision models. `Camera3D` adds
perspective projection, back-face culling, Lambert shading and a ground
grid. Scripts are Python files with optional `setup(world)` /
`step(world, dt)` / `teardown()` and full import access (yolo, torch,
cv2 — whatever's installed):

```python
world.add_script(path="my_script.py")
```

A script owns its world: `setup` builds the ground and bodies. The CLI
`script`/`script3d` commands start from an **empty** world and add nothing
for you — call `world.add_ground()` in `setup` if you need one.
### Evolution

`Evolver(make_agent, episode, nn_sizes, cfg)` runs generations of:

- **breed** (default, from the emails): top 5 scorers get **10** mutated
  children each, 25 random others get **2** each → 100 children.
- **delta** (idea 3): pick n random bots from the bottom and n from the
  top, `delta = mean(top NNs) − mean(bottom NNs)`; the winning bot gets a
  child with `delta·x` added to *every* weight, plus x more children of
  the top-x with random mutations (mixed into a normal breed generation).

`EvolveConfig` tunes pop size, counts, mutation sigma/rate, elite keeping.
`psfra.tasks` and `psfra.tasks3d` ship landing tasks
(`make_landing_agent`, `landing_episode`) as templates — the evolver is
dimension-agnostic, so the same operators train 2D and 3D brains.

## Contact depth

Resting bodies sink to their material's slop — `0.005 + 0.05 * deformation`
metres — and never past it. Soft pairs like foam visibly compress; rigid
pairs stay within 5 mm.

A deeper overlap cannot be fixed by impulses: the normal impulse is clamped
at zero, so a body that ends up inside another stays there and drifts
through it. Both worlds therefore run `repair_overlaps` after position
integration — it re-detects only pairs whose overlap exceeds their own slop
by more than 2 cm, pushes them apart along the current normal weighted by
inverse mass, leaves jointed pairs to their joints, and leaves anything
under the slop untouched.

True tunnelling is handled by adaptive substepping, not by a swept test.
`World._substeps` / `World3D._substeps` ask: how far does the fastest body
travel this step, in units of its own smallest half-width? If it would cross
half of itself in one substep, the step is split into more substeps — so a
body moving 0.5 m per step through a 0.4 m wall is detected the moment it
enters, and stops, instead of passing clean through. `World(ccd=False)`
disables it; `World(ccd_substeps=n)` bounds the count (default 8), so a
1000 m/s body costs a fixed ceiling rather than an unbounded step, and any
overlap left past that ceiling is repaired as above. Slow worlds cost
nothing: nothing is fast enough to trigger a split.

## Layout

```
psfra/materials.py   grip, bounce, density, deformation + presets
psfra/shapes.py      Circle, Polygon (CCW, centred), geometry helpers
psfra/bodies.py      rigid body state, mass from density, forces
psfra/collision.py   circle/polygon SAT + clipping manifolds
psfra/solver.py      sequential impulses, Coulomb friction, soft contacts,
                     deep-overlap repair
psfra/joints.py      revolute joints, PD motors, limits
psfra/thrusters.py   ThrustCurve + Thruster (rpm setpoint → force)
psfra/control.py     PID
psfra/nn.py          flat-genome MLP (tanh), mutate/save/load
psfra/agents.py      body + NN + actuators, obs/act loop
psfra/camera.py      PIL software renderer
psfra/viewer.py      live browser preview (stdlib http.server, MJPEG)
psfra/scripts.py     exec'd python with imports, setup/step hooks
psfra/world.py       the step loop (thrusters → motors → solve → integrate)
psfra/evolution.py   breed + delta operators, Evolver
psfra/tasks.py       thruster-landing task template

psfra/quat3.py       quaternion helpers (Hamilton, rotate, integrate)
psfra/shapes3d.py    Sphere3D, Box3D (mass properties, faces)
psfra/bodies3d.py    rigid body with quaternion orientation
psfra/collision3d.py sphere/box/box: 15-axis SAT + face clipping
psfra/solver3d.py    3D sequential impulses, friction cone, deep-overlap repair
psfra/joints3d.py    ball + revolute (alignment, motor, limits)
psfra/thrusters3d.py Thruster3D
psfra/camera3d.py    perspective renderer (painter's algorithm)
psfra/world3d.py     the 3D step loop
psfra/tasks3d.py     3D thruster-landing task template
```

## Roadmap (from the emails and later ideas)

- 3D edge-edge collision contact generation (box/box edge cases)
- deformation as real soft-body squash in the render
- yolo/AI hooks: camera arrays into scripts, connections between agents
- depth-estimation model trained on PSFRA-rendered synthetic videos
- richer agent sensors (raycasts, proprioception packs)