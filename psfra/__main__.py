"""PSFRA command line.

    python -m psfra demo    [--seed 0] [--frames out.gif] [--view 8000]
    python -m psfra evolve  [--generations 10] [--pop 100] [--mode breed|delta]
                            [--seed 0] [--out best.npz] [--frames out.gif]
    python -m psfra script  PATH [--seconds 10] [--frames out.gif] [--view 8000]
                            [--realtime]

    python -m psfra demo3d   [--seed 0] [--frames out.gif]
    python -m psfra evolve3d [--generations 10] [--pop 100] [--mode breed|delta]
                             [--seed 0] [--out best3d.npz] [--frames out.gif]
    python -m psfra script3d PATH [--seconds 10] [--frames out.gif] [--view 8000]
                             [--realtime]
"""
import argparse
import sys

import numpy as np


def _save_gif(frames, path, duration_ms=50):
    if not frames:
        return
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0)
    print(f"wrote {path} ({len(frames)} frames)")


def _serve(render, port):
    """Start the browser preview on `port` and return the Viewer."""
    from .viewer import Viewer
    viewer = Viewer(render, port=port)
    viewer.start()
    return viewer


# rad/s for yaw, pitch, zoom; 'r' resets the view
_ORBIT = {"a": -1.1, "d": 1.1, "w": 0.7, "s": -0.7, "q": -0.9, "e": 0.9}


def _orbit_from_keys(viewer, cam, dt):
    """Turn the served view with whichever keys the browser holds down."""
    if viewer is None or not hasattr(cam, "orbit"):
        return
    keys = viewer.held()
    if "r" in keys:
        cam.reset()
        return
    dyaw = sum(_ORBIT[k] for k in keys if k in ("a", "d"))
    dpitch = sum(_ORBIT[k] for k in keys if k in ("w", "s"))
    dzoom = sum(_ORBIT[k] for k in keys if k in ("q", "e"))
    if dyaw or dpitch or dzoom:
        cam.orbit(dyaw * dt, dpitch * dt, dzoom * dt)


def cmd_demo(args):
    from .nn import MLP
    from .camera import Camera
    from .tasks import (NN_SIZES, landing_episode, make_landing_agent)

    rng = np.random.default_rng(args.seed)
    agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
    cam = Camera(x=0.0, y=5.0, zoom=45.0, width=480, height=360)
    def render(world):
        cam.follow(agent.body.pos)
        return cam.render(world)

    viewer = _serve(render, args.view) if args.view else None
    frames = []

    def on_step(world):
        img = render(world)
        if viewer is not None:
            viewer.step(world)
        if args.frames:
            frames.append(img.copy())

    score = landing_episode(agent, on_step=on_step)
    print(f"random-brain lander: score {score:.2f}, "
          f"landed at y={agent.body.pos[1]:.2f}")
    if args.frames:
        _save_gif(frames[::2], args.frames)
    if viewer is not None:
        viewer.wait()


def cmd_evolve(args):
    from .evolution import Evolver, EvolveConfig
    from .tasks import NN_SIZES, landing_episode, make_landing_agent

    cfg = EvolveConfig(pop_size=args.pop, mutation_sigma=args.sigma,
                       seed=args.seed)
    ev = Evolver(make_landing_agent, landing_episode, NN_SIZES,
                 cfg=cfg, mode=args.mode)
    print(f"evolving: pop={args.pop} gens={args.generations} mode={args.mode}")

    def report(stats):
        print(f"  gen {stats['gen']:3d}  best {stats['best']:7.2f}  "
              f"mean {stats['mean']:7.2f}  worst {stats['worst']:7.2f}")

    history, _ = ev.run(generations=args.generations, on_generation=report)

    best = max(history, key=lambda s: s["best"])
    print(f"best score {best['best']:.2f} at gen {best['gen']}")
    if args.out:
        from .nn import MLP
        MLP(NN_SIZES, params=best["best_params"]).save(args.out)
        print(f"saved best brain to {args.out}")
    if args.frames:
        from .camera import Camera
        from .tasks import landing_episode, make_landing_agent
        from .nn import MLP
        rng = np.random.default_rng(args.seed + 999)
        agent = make_landing_agent(best["best_params"], rng)
        cam = Camera(x=0.0, y=5.0, zoom=45.0, width=480, height=360)
        frames = []

        def on_step(world):
            cam.follow(agent.body.pos)
            frames.append(cam.render(world).copy())

        landing_episode(agent, on_step=on_step)
        _save_gif(frames[::2], args.frames)


def cmd_script(args):
    from .world import World
    from .camera import Camera

    # the script owns the world; nothing is pre-seeded
    world = World()
    world.add_script(path=args.path)

    cam = Camera(x=0.0, y=2.0, zoom=50.0, width=640, height=400)
    viewer = _serve(cam.render, args.view) if args.view else None
    frames = []

    def on_step(w):
        _orbit_from_keys(viewer, cam, w.dt)
        img = cam.render(w)
        if viewer is not None:
            viewer.step(w)
        if args.frames:
            frames.append(img.copy())

    world.run(args.seconds,
              on_step=on_step if (viewer or args.frames) else None,
              realtime=args.realtime)
    print(f"ran {args.seconds}s of script {args.path}")
    if args.frames:
        _save_gif(frames[::4], args.frames)
    if viewer is not None:
        viewer.wait()


# ------------------------------------------------------------------ 3D ----

def cmd_demo3d(args):
    from .nn import MLP
    from .camera3d import Camera3D
    from .tasks3d import NN_SIZES, landing_episode, make_landing_agent

    rng = np.random.default_rng(args.seed)
    agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
    cam = Camera3D(pos=(8.0, -10.0, 6.0), target=(0.0, 0.0, 4.0),
                   width=480, height=360)
    def render(world):
        cam.follow(agent.body.pos)
        return cam.render(world)

    viewer = _serve(render, args.view) if args.view else None
    frames = []

    def on_step(world):
        _orbit_from_keys(viewer, cam, world.dt)
        img = render(world)
        if viewer is not None:
            viewer.step(world)
        if args.frames:
            frames.append(img.copy())

    score = landing_episode(agent, on_step=on_step)
    print(f"random-brain 3D lander: score {score:.2f}, "
          f"landed at z={agent.body.pos[2]:.2f}")
    if args.frames:
        _save_gif(frames[::2], args.frames)
    if viewer is not None:
        viewer.wait()


def cmd_evolve3d(args):
    from .evolution import Evolver, EvolveConfig
    from .tasks3d import NN_SIZES, landing_episode, make_landing_agent

    cfg = EvolveConfig(pop_size=args.pop, mutation_sigma=args.sigma,
                       seed=args.seed)
    ev = Evolver(make_landing_agent, landing_episode, NN_SIZES,
                 cfg=cfg, mode=args.mode)
    print(f"evolving 3D: pop={args.pop} gens={args.generations} mode={args.mode}")

    def report(stats):
        print(f"  gen {stats['gen']:3d}  best {stats['best']:7.2f}  "
              f"mean {stats['mean']:7.2f}  worst {stats['worst']:7.2f}")

    history, _ = ev.run(generations=args.generations, on_generation=report)

    best = max(history, key=lambda s: s["best"])
    print(f"best score {best['best']:.2f} at gen {best['gen']}")
    if args.out:
        from .nn import MLP
        MLP(NN_SIZES, params=best["best_params"]).save(args.out)
        print(f"saved best brain to {args.out}")
    if args.frames:
        from .nn import MLP
        from .camera3d import Camera3D
        rng = np.random.default_rng(args.seed + 999)
        agent = make_landing_agent(best["best_params"], rng)
        cam = Camera3D(pos=(8.0, -10.0, 6.0), target=(0.0, 0.0, 4.0),
                       width=480, height=360)
        frames = []

        def on_step(world):
            cam.follow(agent.body.pos)
            frames.append(cam.render(world).copy())

        landing_episode(agent, on_step=on_step)
        _save_gif(frames[::2], args.frames)


def cmd_script3d(args):
    from .world3d import World3D
    from .camera3d import Camera3D

    # the script owns the world; nothing is pre-seeded
    world = World3D()
    world.add_script(path=args.path)

    cam = Camera3D(pos=(7.0, -8.0, 5.0), target=(0.0, 0.0, 2.0),
                   width=640, height=400)
    viewer = _serve(cam.render, args.view) if args.view else None
    frames = []

    def on_step(w):
        _orbit_from_keys(viewer, cam, w.dt)
        img = cam.render(w)
        if viewer is not None:
            viewer.step(w)
        if args.frames:
            frames.append(img.copy())

    world.run(args.seconds,
              on_step=on_step if (viewer or args.frames) else None,
              realtime=args.realtime)
    print(f"ran {args.seconds}s of script {args.path}")
    if args.frames:
        _save_gif(frames[::4], args.frames)
    if viewer is not None:
        viewer.wait()


def main(argv=None):
    p = argparse.ArgumentParser(prog="psfra",
                                description="PSFRA physics engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="random-brain thruster landing demo")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--frames", help="save an animated gif")
    d.add_argument("--view", type=int, help="serve live in a browser on this port")
    d.set_defaults(fn=cmd_demo)

    e = sub.add_parser("evolve", help="evolve NN lander brains")
    e.add_argument("--generations", type=int, default=10)
    e.add_argument("--pop", type=int, default=100)
    e.add_argument("--mode", choices=["breed", "delta"], default="breed")
    e.add_argument("--sigma", type=float, default=0.1)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", help="save best brain (.npz)")
    e.add_argument("--frames", help="replay best brain as a gif")
    e.set_defaults(fn=cmd_evolve)

    s = sub.add_parser("script", help="run a world with a python script")
    s.add_argument("path")
    s.add_argument("--seconds", type=float, default=10.0)
    s.add_argument("--frames", help="save an animated gif")
    s.add_argument("--view", type=int, help="serve live in a browser on this port")
    s.add_argument("--realtime", action="store_true",
                   help="pace the loop to wall-clock time (watchable)")
    s.set_defaults(fn=cmd_script)

    d3 = sub.add_parser("demo3d", help="random-brain 3D landing demo")
    d3.add_argument("--seed", type=int, default=0)
    d3.add_argument("--frames", help="save an animated gif")
    d3.add_argument("--view", type=int, help="serve live in a browser on this port")
    d3.set_defaults(fn=cmd_demo3d)

    e3 = sub.add_parser("evolve3d", help="evolve 3D NN lander brains")
    e3.add_argument("--generations", type=int, default=10)
    e3.add_argument("--pop", type=int, default=100)
    e3.add_argument("--mode", choices=["breed", "delta"], default="breed")
    e3.add_argument("--sigma", type=float, default=0.1)
    e3.add_argument("--seed", type=int, default=0)
    e3.add_argument("--out", help="save best 3D brain (.npz)")
    e3.add_argument("--frames", help="replay best brain as a gif")
    e3.set_defaults(fn=cmd_evolve3d)

    s3 = sub.add_parser("script3d", help="run a 3D world with a python script")
    s3.add_argument("path")
    s3.add_argument("--seconds", type=float, default=10.0)
    s3.add_argument("--frames", help="save an animated gif")
    s3.add_argument("--view", type=int, help="serve live in a browser on this port")
    s3.add_argument("--realtime", action="store_true",
                   help="pace the loop to wall-clock time (watchable)")
    s3.set_defaults(fn=cmd_script3d)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()