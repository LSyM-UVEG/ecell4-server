"""Publish a bounded, disposable view of the current run at existing solver boundaries."""
import json
import math
import os
from pathlib import Path
import time


class LiveResultsWriter:
    def __init__(self, path, names, solver, world_size, edges=None, centered=False):
        from ecell4_base.core import Species
        self.path = Path(path)
        self.names = names
        self.species = [Species(name) for name in names]
        self.solver = solver
        self.world_size = world_size
        self.edges = edges or [world_size] * 3
        self.centered = centered
        self.run = None
        self.next_update = 0
        self.frame_time = None
        self.frame = {}

    def publish(self, run, current, world, positions, times):
        now = time.monotonic()
        if run == self.run and now < self.next_update:
            return
        self.run = run
        self.next_update = now + 0.5
        count = world.get_value if self.solver == "ode" else world.num_molecules
        sample = dict(run=run + 1, time=float(current), species_names=self.names,
                      counts=[count(species) for species in self.species], solver=self.solver,
                      world_size=self.world_size)
        if self.solver == "spatiocyte":
            sample["edge_lengths"] = list(world.edge_lengths())
            sample["geometry_center"] = [v / 2 for v in (sample["edge_lengths"] if self.centered else self.edges)]
            sample["world_size"] = max(sample["edge_lengths"])
        if run == 0 and times:
            if self.frame_time != times[-1]:
                latest = positions[-1]
                total = sum(len(points) for points in latest.values())
                stride = max(1, math.ceil(total / 2000))
                offset = 0
                displayed = {}
                for name, points in latest.items():
                    displayed[name] = points[(-offset) % stride::stride]
                    offset += len(points)
                self.frame_time = times[-1]
                self.frame = dict(positions=displayed, frame_time=self.frame_time, total_particles=total)
            sample.update(self.frame)
        temporary = self.path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(sample, file, allow_nan=False, separators=(",", ":"))
            os.replace(temporary, self.path)
        except OSError:
            pass  # A missed display update must not interrupt the simulation.


def live_results_source():
    return Path(__file__).with_suffix(".py").read_text(encoding="utf-8")
