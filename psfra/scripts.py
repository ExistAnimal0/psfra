"""Python scripts with full import access, hooked into the world.

A script is just a Python file (or string) with optional `setup(world)`,
`step(world, dt)` and `teardown()` functions. Normal imports work, so you
can run yolo, torch, opencv, whatever — inside the simulation.
"""
import math

import numpy as np


class Script:
    def __init__(self, source=None, path=None, name=None):
        if path is not None:
            with open(path) as f:
                self.code = f.read()
            self.name = name or str(path)
        elif source is not None:
            self.code = source
            self.name = name or "<string>"
        else:
            raise ValueError("Script needs source or path")
        self.ns = None
        self._setup = None
        self._step = None
        self._teardown = None

    def bind(self, world):
        ns = {
            "world": world,
            "__name__": f"psfra.script.{self.name}",
            "math": math,
            "np": np,
            "numpy": np,
        }
        exec(compile(self.code, self.name, "exec"), ns)
        self.ns = ns
        self._setup = ns.get("setup")
        self._step = ns.get("step")
        self._teardown = ns.get("teardown")
        return self

    def setup(self, world):
        if self._setup is not None:
            self._setup(world)

    def step(self, world, dt):
        if self._step is not None:
            self._step(world, dt)

    def teardown(self):
        if self._teardown is not None:
            self._teardown()