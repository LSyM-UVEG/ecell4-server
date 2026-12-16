"""Adapt the editor's sampling contract to a resident instance, without HTTP dependencies."""
import math
import os
import sys
import numpy as np
from lsym_resident import IMPLEMENTATION, PreparedModel


class Run:
    def __init__(self, engine, world, names, interval, info, origin=0.0):
        self.engine = engine
        self.edges = list(world.edge_lengths())
        self.names = names
        self.columns = [engine.prepared.index[name] for name in names]
        self.interval = interval
        self.info = info
        self.origin = origin
        self.clock = 0.0
        self.counts = engine.counts()
        self.rows = [self.row(0.0)]

    def t(self):
        return self.origin + self.clock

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
        return [self.origin + time] + [self.counts[name] for name in self.names]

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
            self.rows.extend([self.origin + t, *row] for t, row in
                             zip(times[:sampled], counts[:sampled, self.columns].tolist()))

    def snapshot_positions(self):
        particles, xyz = self.engine.export_particles()
        index = self.engine.prepared.index
        return {name: xyz[particles['species'] == index[name]].tolist() for name in self.names}

    def recovery_state(self):
        """Only called after a complete scheduled observation, never during a walk."""
        import base64
        import hashlib
        from lsym_resident import VERSION

        state, particles, owners = self.engine.snapshot()
        if self.engine.backend != 'cuda' or state.partial != -1 or state.error or state.time != self.clock:
            raise ValueError("CUDA is not at a recovery boundary")
        if not state.done:
            # Before the first launch the calendar is initialized and no
            # proposals exist. Mark this pristine boundary as restorable.
            if state.time or state.event:
                raise ValueError("Cannot checkpoint an unfinished CUDA walk")
            state.done = 1
        # Philox is addressed by (seed, event, slot, draw). No partial
        # stream survives a completed walk. Keep holes and IDs in slot order.
        saved = dict(version=VERSION, implementation=IMPLEMENTATION, backend='cuda',
                    platform=sys.platform, model=self.engine.prepared.fingerprint,
                    seed=state.seed, event=state.event, time=state.time,
                    state=base64.b64encode(bytes(state)).decode('ascii'),
                    slots=base64.b64encode(particles[:state.high].tobytes()).decode('ascii'),
                    owners_sha256=hashlib.sha256(owners).hexdigest(),
                    blocks=self.engine.last_blocks)
        if self.engine.prepared.source_products is not None:
            saved['source_clock'] = base64.b64encode(self.engine.source_checkpoint(state)).decode('ascii')
        return saved

    def restore_recovery(self, saved, rows):
        import base64
        import hashlib
        from lsym_resident import State, PARTICLE_DTYPE

        prepared = self.engine.prepared
        if (saved['implementation'] != IMPLEMENTATION or saved['model'] != prepared.fingerprint
                or saved['seed'] != self.info['seed']):
            raise ValueError("Incompatible CUDA recovery model, implementation or seed")
        raw = base64.b64decode(saved['state'], validate=True)
        state = State.from_buffer_copy(raw)
        slots = np.frombuffer(base64.b64decode(saved['slots'], validate=True), dtype=PARTICLE_DTYPE)
        if len(slots) != state.high or len(slots) > prepared.model.capacity:
            raise ValueError("Invalid CUDA slot count")
        for i in range(prepared.model.species):
            dt = prepared.model.sp[i].dt
            due = state.time + dt if state.active[i] else math.inf
            if state.next[i] != due:
                raise ValueError("Invalid CUDA diffusion calendar")
        # All unoccupied sites belong to the immutable lattice. Rebuild
        # ownership, then require a bitwise match before uploading anything.
        particles = np.zeros(prepared.model.capacity, dtype=PARTICLE_DTYPE)
        particles['species'] = -1
        particles[:state.high] = slots
        owners = prepared.base.copy()
        live = np.flatnonzero(slots['species'] >= 0)
        sites = slots['site'][live]
        if np.any(sites < 0) or np.any(sites >= len(owners)):
            raise ValueError("Invalid CUDA particle site")
        owners[sites] = live
        if hashlib.sha256(owners).hexdigest() != saved['owners_sha256']:
            raise ValueError("CUDA checkpoint occupancy differs from the original lattice")
        # Simulator.restore also validates the model, backend, IDs, support,
        # counts and slot ownership before the resident C++ restore.
        checkpoint = dict(saved, state=raw, particles=particles.tobytes(), owners=owners.tobytes())
        if 'source_clock' in saved:
            checkpoint['source_clock'] = base64.b64decode(saved['source_clock'], validate=True)
        self.engine.restore(checkpoint)
        self.clock = state.time
        self.counts = dict(zip(prepared.names, state.counts))
        self.rows = rows
        self.info['blocks'] = saved['blocks']

    def finish(self):
        self.info.update(blocks=self.engine.last_blocks, metal_steps=self.engine.metal_steps,
                         events=self.engine.state().event)
        self.engine.close()


def select_execution(requested, seed, model, world, simulator, observer, names, interval, *,
                     frame_time=None, source_executor=None):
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
        gpu = 'metal' if sys.platform == 'darwin' else 'cuda'
        if frame_time is not None:
            # Preserve the originating executor even below the startup
            # threshold. Old frames without metadata try the local GPU.
            actual = source_executor if source_executor in ('cpu', 'threads', gpu) else gpu
            info['source_executor'] = source_executor
        else:
            from ecell4_base.core import Species
            size = sum(world.num_molecules(Species(name)) for name in names)
            actual = gpu if size >= 4096 else 'cpu'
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
    if frame_time is not None:
        info.update(source_time=frame_time, continuation="positions", rng_restored=False)
    run = Run(engine, world, names, interval, info, origin=frame_time or 0.0)
    return run, run, run, info
