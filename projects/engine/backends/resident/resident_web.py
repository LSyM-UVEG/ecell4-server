"""Adapt the editor's sampling contract to a resident instance, without HTTP dependencies."""
import math
import os
import sys
import numpy as np
from lsym_resident import IMPLEMENTATION, PreparedModel


class Run:
    def __init__(self, engine, world, names, interval, info):
        self.engine = engine
        self.edges = list(world.edge_lengths())
        self.names = names
        self.columns = [engine.prepared.index[name] for name in names]
        self.interval = interval
        self.info = info
        self.clock = 0.0
        self.counts = engine.counts()
        self.rows = [self.row(0.0)]

    def t(self):
        return self.clock

    def edge_lengths(self):
        return self.edges

    def num_molecules(self, species):
        name = species.serial()
        prepared = self.engine.prepared
        if name in prepared.structures:
            # Fixed sites aren't walkers. The immutable lattice includes the
            # support underneath particles that were already bound at t=0.
            # Read final counts even after the device handle has been closed.
            support = prepared.index[name]
            capacity = int(np.count_nonzero(prepared.base == -support - 1))
            occupied = sum(self.counts[s] for s, i in prepared.index.items()
                           if not prepared.model.sp[i].structure and
                           prepared.model.sp[i].location == support)
            if occupied > capacity:
                raise RuntimeError(f"Invalid resident occupancy on {name}")
            return capacity - occupied
        return self.counts[name]

    def row(self, time):
        return [time] + [self.counts[name] for name in self.names]

    def data(self):
        return self.rows

    def advance_to(self, target):
        # Merge count and position schedules. UI-only progress notifications
        # must never introduce additional partial diffusion steps.
        while self.clock < target:
            times = []
            sampled = 0
            for i in range(256):
                sample = (len(self.rows) + i) * self.interval
                coincides = abs(sample - target) <= 8 * math.ulp(target)
                times.append(target if coincides else min(sample, target))
                if sample <= target or coincides:
                    sampled += 1
                if times[-1] == target:
                    break
            counts = self.engine.sample_counts(times)
            self.clock = times[-1]
            self.counts = dict(zip(self.engine.prepared.names, counts[-1].tolist()))
            self.rows.extend([t, *row] for t, row in
                             zip(times[:sampled], counts[:sampled, self.columns].tolist()))

    def snapshot_positions(self):
        particles, xyz = self.engine.export_particles()
        index = self.engine.prepared.index
        return {name: xyz[particles['species'] == index[name]].tolist() for name in self.names}

    def finish(self):
        self.info.update(blocks=self.engine.last_blocks, metal_steps=self.engine.metal_steps,
                         events=self.engine.state().event)
        self.engine.close()


def select_execution(requested, seed, model, world, simulator, observer, names, interval):
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Invalid count interval")
    info = dict(requested=requested, seed=seed, actual='native')
    try:
        # Only the parser's shape attributes are immobile. Hidden desorption
        # intermediates are ordinary species and must retain their diffusion.
        shapes = {s.serial() for s in model.species_attributes()
                  if s.serial() not in names and not s.serial().endswith('_surface_desorb')}
        workers = int(os.getenv("ECELL_SPATIOCYTE_THREADS") or min(os.cpu_count() or 2, 4))
        if not 1 <= workers <= 256:
            raise ValueError("ECELL_SPATIOCYTE_THREADS must be in [1, 256]")
        prepared = PreparedModel(model, world, simulator, fixed_structures=shapes,
                                 geometry_threads=1 if requested == 'cpu' else workers)
        if not set(names) <= set(prepared.names):
            raise ValueError("Missing species attributes")
    except (ValueError, KeyError, ZeroDivisionError, OverflowError) as error:
        if requested != 'auto':
            raise
        info.update(reason='model', detail=str(error))
        return world, simulator, observer, info

    actual = requested
    if requested == 'auto':
        from ecell4_base.core import Species
        size = sum(world.num_molecules(Species(name)) for name in names)
        actual = ('metal' if sys.platform == 'darwin' else 'cuda') if size >= 4096 else 'cpu'
    try:
        threads = workers if actual in ('threads', 'metal') else 1
        engine = prepared.instantiate(simulator, seed, 'cpu' if actual == 'threads' else actual, threads)
    except RuntimeError as error:
        if requested != 'auto' or actual not in ('cuda', 'metal'):
            raise
        # Device initialization only. Never retry a partially executed run.
        info.update(reason='device', detail=str(error))
        actual, threads = 'threads', workers
        engine = prepared.instantiate(simulator, seed, 'cpu', workers)
    info.update(actual=actual, threads=threads, implementation=IMPLEMENTATION)
    run = Run(engine, world, names, interval, info)
    return run, run, run, info
