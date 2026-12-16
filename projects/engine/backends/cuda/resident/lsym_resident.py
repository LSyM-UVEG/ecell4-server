"""Explicit resident simulation API; independent of the HTTP server.

Conversion accepts a static, single HCP space at t=0. Resident checkpoints use
their own versioned format. They are not native Spatiocyte exact checkpoints.
No unsupported model silently falls back to another algorithm or to the CPU.
"""
import ctypes as C
import hashlib
import math
import os
import sys
from pathlib import Path
import numpy as np

VERSION='resident-experimental-v1'
IMPLEMENTATION='resident-experimental-v1-source1'
I=C.c_int; D=C.c_double; U=C.c_uint64
class Species(C.Structure):
    _fields_=[('location',I),('dimension',I),('structure',I),('pad',I),('dt',D),('alpha',D)]
class Rule(C.Structure):
    _fields_=[(n,I) for n in ('order','a','b','p','q','pad')]+[('k',D),('probability',D)]
class Model(C.Structure):
    _fields_=[(n,I) for n in ('sites','species','rules','capacity')]+[('sp',Species*32),('rr',Rule*64)]
class Particle(C.Structure):
    _fields_=[('site',I),('species',I),('id',U)]
class State(C.Structure):
    _fields_=[('seed',U),('event',U),('time',D),('end',D),('alpha',D)]+[(n,I) for n in ('high','selected','partial','done','error','rounds')]+[('counts',I*32),('active',I*32),('next',D*32)]
class SourceClock(C.Structure):
    _fields_=[('attempts',U),('rejected',U),('due',D)]
PARTICLE_DTYPE=np.dtype([('site','<i4'),('species','<i4'),('id','<u8')])
_LIB=None
def library(optional=False):
    global _LIB
    if _LIB is not None:return _LIB
    name='lsym_resident.dll' if os.name=='nt' else 'liblsym_resident.dylib' if sys.platform=='darwin' else 'liblsym_resident.so'
    candidates=[Path(os.environ['LSYM_RESIDENT_LIBRARY'])] if 'LSYM_RESIDENT_LIBRARY' in os.environ else [Path(__file__).with_name(name),Path(getattr(sys,'_MEIPASS','.'))/name]
    path=next((p for p in candidates if p.is_file()),None)
    if path is None and optional:
        return None
    if path is None:raise RuntimeError('Resident native library not installed; set LSYM_RESIDENT_LIBRARY')
    lib=C.CDLL(str(path));P=C.c_void_p
    lib.resident_error.restype=C.c_char_p
    lib.resident_create.argtypes=[C.POINTER(Model),P,P,P,I,U,I,I];lib.resident_create.restype=P
    if hasattr(lib,'resident_create_surface'):
        lib.resident_create_surface.argtypes=[*lib.resident_create.argtypes,P,I]
        lib.resident_create_surface.restype=P
    if hasattr(lib,'resident_create_sources'):
        lib.resident_create_sources.argtypes=[*lib.resident_create.argtypes,P,I,P,I]
        lib.resident_create_sources.restype=P
        lib.resident_source_clock.argtypes=[P,C.POINTER(SourceClock)]
        lib.resident_restore_sources.argtypes=[P,C.POINTER(State),P,P,C.POINTER(SourceClock)]
        if lib.resident_abi(5)!=C.sizeof(SourceClock):raise RuntimeError('Source clock ABI mismatch')
    lib.resident_destroy.argtypes=[P]
    lib.resident_run_blocks.argtypes=[P,I,D,I,I,I]
    if hasattr(lib,'resident_samples'):
        lib.resident_samples.argtypes=[P,P,I,P]
    lib.resident_last_blocks.argtypes=[P]
    lib.resident_metal_steps.argtypes=[P];lib.resident_metal_steps.restype=U
    if hasattr(lib,'resident_metal_metrics'):
        lib.resident_metal_metrics.argtypes=[P,C.POINTER(U),I]
    lib.resident_geometry.argtypes=[I,I,I,I,I,I,P,P]
    if hasattr(lib,'resident_filament'):
        lib.resident_filament.argtypes=[P,I,D,P,I,I,P]
    lib.resident_supports.argtypes=[I,I,I,I,D,P,I,I,P]
    lib.resident_unpack.argtypes=[P,I,I,I,P]
    lib.resident_place.argtypes=[C.POINTER(Model),P,I,P]
    lib.resident_export.argtypes=[P,I,I,I,D,I,P,P]
    lib.resident_read.argtypes=[P,C.POINTER(State),P,P]
    lib.resident_restore.argtypes=[P,C.POINTER(State),P,P]
    lib.resident_random_zero.restype=C.c_uint32
    for i,typ in enumerate((Model,State,Particle,Species,Rule)):
        if lib.resident_abi(i)!=C.sizeof(typ):raise RuntimeError('Resident ABI mismatch')
    if [lib.resident_random_zero(i) for i in range(4)]!=[0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8]:raise RuntimeError('Philox known-answer failure')
    _LIB=lib;return lib
def check(code):
    if code:raise RuntimeError(library().resident_error().decode())
def ptr(a):return a.ctypes.data_as(C.c_void_p)

def _filament_mask(geom, r, shape, threads):
    """Classify a bounded HCP box. Order is (column, layer, row)."""
    if len(shape) != 3 or min(shape) < 3 or math.prod(shape) > 100_000_000:
        return None
    if not isinstance(threads, int) or not 1 <= threads <= 256:
        raise ValueError("Invalid filament thread count")
    if not math.isfinite(r) or r <= 0:
        raise ValueError("Invalid filament voxel radius")
    low, high = geom.low, geom.high
    dx, dy, shift = r*math.sqrt(8/3), r*math.sqrt(3), r/math.sqrt(3)
    # Pad the sampler by one cell for the neighbor test. World edges are
    # handled by the actual world rather than assuming periodicity.
    start = [max(0, math.floor(v)-1) for v in
             (low[0]/dx, (low[1]-shift)/dy, (low[2]-r)/(2*r))]
    stop = [min(n-2, math.ceil(v)+2) for n, v in
            zip((shape[0], shape[2], shape[1]), (high[0]/dx, high[1]/dy, high[2]/(2*r)))]
    extent = [b-a for a,b in zip(start,stop)]
    if min(extent) < 1 or math.prod(extent) > 8*1024*1024:
        return None
    box = np.array(start + extent, dtype=np.int32)
    segments = getattr(geom, 'parts', (geom,))
    parts = np.array([[*p.center, *p.rotation.ravel(), p.span/2, p.curvature, p.radius]
                      for p in segments], dtype=np.float64, order='C')
    if parts.shape != (len(segments), 15):
        raise ValueError("Invalid filament segment layout")
    # Keep exceptionally small, subnormal or ill-conditioned arcs on the
    # reference path. These can lose accuracy in sin(angle)/curvature.
    if any(p.curvature and abs(p.curvature)*p.span < 1e-12 for p in segments):
        return None
    lib = library(optional=True)
    if lib is None or not hasattr(lib, 'resident_filament'):
        return None
    mask = np.empty(extent, dtype=np.uint8)
    check(lib.resident_filament(ptr(parts), len(parts), r, ptr(box), mask.size, threads, ptr(mask)))
    # A point at a decision boundary needs the exact NumPy operation shape
    # from the reference. Re-evaluate the whole affected row, not a scalar.
    for ci, li in np.argwhere(np.any(mask == 4, axis=2)):
        c, l = int(ci)+start[0], int(li)+start[1]
        z0 = ((l+c) % 2)*r
        rows = np.arange(max(0, math.floor((low[2]-z0)/(2*r))), math.ceil((high[2]-z0)/(2*r))+1)
        query = np.column_stack((np.full(len(rows), c*dx),
                                 np.full(len(rows), (c%2)*shift+l*dy), rows*(2*r)+z0))
        indices = np.flatnonzero(mask[ci, li] == 4)
        rel = indices + start[2] - rows[0]
        valid = (rel >= 0) & (rel < len(rows))
        mask[ci, li, indices] = 0
        inside = geom.distances(query) <= 0
        mask[ci, li, indices[valid][inside[rel[valid]]]] = 3
    ic, il, ir = np.nonzero(mask)
    c, l, j = ic+start[0], il+start[1], ir+start[2]
    xyz = np.column_stack((c*dx, (c%2)*shift+l*dy, j*(2*r)+((l+c)%2)*r))
    flags = mask[ic, il, ir]
    xyz.setflags(write=False)
    flags.setflags(write=False)
    return xyz, flags


def _batch_module(world):
    # The companion shares the C++ type registry of the maintained wheels.
    # Leave proxy worlds, old installations and other platforms on the
    # public per-voxel API. A broken installed module must fail visibly.
    if sys.platform not in ('win32', 'linux') or os.getenv('ECELL_FILAMENT_INSERTION') == 'scalar':
        return None
    import ecell4_base as e
    if type(world) is not e.spatiocyte.World:
        return None
    from importlib.metadata import PackageNotFoundError, version
    try:
        if version('ecell4_base') not in ('2.1.2+lsym.8', '2.1.2+lsym.8.threads', '2.1.2+lsym.8.cuda1'):
            return None
    except PackageNotFoundError:
        return None
    try:
        import _lsym_filament
    except ModuleNotFoundError as exc:
        if exc.name != '_lsym_filament':
            raise
        return None
    return _lsym_filament


def _is_membrane(geom, world, voxel, r):
    if geom.is_inside(voxel.position()) < -2*r:
        return False
    return any(geom.distances([tuple(n.position()) for n in world.list_neighbors(voxel)]) > 0)


def _insert_filament_batch(module, geom, world, volume, surface, parent, real3, r, xyz, flags):
    name = volume.serial()
    if not len(xyz):
        raise ValueError(f"{name}: voxel size leaves no cytoplasm or membrane")
    anchor = world.get_voxel_nearby(real3(*xyz[0]))
    if world.get_species_at(anchor).serial() != parent:
        raise ValueError(f"{name}: filament overlaps another region or lies outside its parent")
    # Resolve geometric ties using the same NumPy operations and actual
    # lattice neighbors. Never store a world-dependent decision in the cache.
    ties = np.flatnonzero(flags == 3)
    if len(ties):
        flags = flags.copy()
        for i in ties:
            voxel = world.get_voxel_nearby(real3(*xyz[i]))
            flags[i] = 2 if _is_membrane(geom, world, voxel, r) else 1
    try:
        count = module.insert(anchor, volume, surface, xyz, flags, r)
    except (ValueError, RuntimeError) as exc:
        raise type(exc)(f"{name}: {exc}") from exc
    return len(xyz), count


def add_filament(geom, world, volume, surface, parent, real3, r, cache, threads):
    """Publish immutable C++ geometry to the canonical world in serial order."""
    shape = tuple(world.shape())
    segments = getattr(geom, 'parts', (geom,))
    key = (shape, r, geom.low.tobytes(), geom.high.tobytes(),
           tuple((p.center.tobytes(), p.rotation.tobytes(), p.span, p.curvature, p.radius)
                 for p in segments))
    plan = cache.get(key)
    if plan is None:
        plan = _filament_mask(geom, r, shape, threads)
        if plan is None:
            return None
        # Cache only immutable numeric arrays within this generated script.
        # Each replicate owns its own voxels, molecule pools and random stream.
        if sum(a.nbytes for a in plan) <= 4*1024*1024:
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[key] = plan

    xyz, flags = plan
    module = _batch_module(world)
    if module is not None:
        return _insert_filament_batch(module, geom, world, volume, surface, parent, real3, r, xyz, flags)
    name = volume.serial()
    membrane = []
    tol = r*1e-6
    lookup, put = world.get_voxel_nearby, world.new_voxel_structure
    for (x,y,z), flag in zip(xyz.tolist(), flags.tolist()):
        voxel = lookup(real3(x,y,z))
        pos = voxel.position()
        if not (abs(pos[0]-x) <= tol and abs(pos[1]-y) <= tol and abs(pos[2]-z) <= tol):
            raise RuntimeError("The engine HCP lattice does not match the filament sampler")
        if world.get_species_at(voxel).serial() != parent or put(volume, voxel) is None:
            raise ValueError(f"{name}: filament overlaps another region or lies outside its parent")
        if flag != 1:
            membrane.append((voxel, flag))
    count = 0
    for voxel, flag in membrane:
        if flag == 3 and not _is_membrane(geom, world, voxel, r):
            continue
        if put(surface, voxel) is None:
            raise RuntimeError(f"{name}: could not construct the membrane")
        count += 1
    if not 0 < count < len(xyz):
        raise ValueError(f"{name}: voxel size leaves no cytoplasm or membrane")
    return len(xyz), count


def _geometry(shape,periodic,threads):
    sites=math.prod(shape)
    if len(shape)!=3 or min(shape)<3 or not 1<=sites<=100000000:
        raise ValueError('Invalid HCP dimensions')
    if not isinstance(threads,int) or not 1<=threads<=256:
        raise ValueError('Invalid geometry thread count')
    base=np.empty(sites,dtype=np.int32)
    neighbors=np.empty((sites,12),dtype=np.int32)
    check(library().resident_geometry(sites,*shape,bool(periodic),threads,ptr(base),ptr(neighbors)))
    return base,neighbors

class PreparedModel:
    """Immutable flat geometry/kinetics, reusable for independently seeded worlds."""
    def __init__(self,model,world,simulator,periodic=True,geometry_threads=4,fixed_structures=()):
        import ecell4_base as e
        cp=e.capture_checkpoint(simulator)
        if len(cp['spaces'])!=1 or cp['time']!=0:raise ValueError('Resident conversion requires one static HCP space at t=0')
        self.shape=tuple(world.shape());self.radius=world.voxel_radius();self.periodic=periodic
        attrs={s.serial():s for s in model.species_attributes()}
        rules=list(model.reaction_rules())
        names=set(attrs)
        for rule in rules:
            names.update(s.serial() for s in list(rule.reactants())+list(rule.products()))
        if '' in names or '__blocked__' in names:raise ValueError('Reserved species name')
        self.names=['','__blocked__']+sorted(names);self.index={s:i for i,s in enumerate(self.names)}
        if len(self.names)>32 or len(rules)>64:raise ValueError('Resident capacity: 30 named species and 64 reaction channels')
        def attribute(s,n,default):
            if s not in attrs or not attrs[s].has_attribute(n):return default
            value=attrs[s].get_attribute(n)
            return value.magnitude if hasattr(value,'magnitude') else value
        loc={s:str(attribute(s,'location','')) for s in names}
        self.structures={v for v in loc.values()}|{''}|set(fixed_structures)
        if not self.structures<=set(self.names):raise ValueError('Unknown structural support')
        if self.structures & {pool['species'] for pool in cp['spaces'][0]}:
            raise ValueError('Molecular supports are unsupported; locations must be fixed native structures')
        diffusion={s:float(attribute(s,'D',0)) for s in names}
        m=Model();m.sites=m.capacity=world.size();m.species=len(self.names);m.rules=len(rules)
        for s,idx in self.index.items():
            dimension=int(attribute(s,'dimension',3));support=self.index.get(loc.get(s,''),-1)
            if dimension not in (2,3) or support<0:raise ValueError('Unsupported species dimension/location')
            d=diffusion.get(s,0)
            if d<0 or not math.isfinite(d):raise ValueError('Invalid diffusivity')
            # The editor's legacy model generator assigns a placeholder D
            # to fixed shapes. They are native structure pools, never walkers.
            if s in fixed_structures:d=diffusion[s]=0.
            if s in self.structures and d:raise ValueError('Moving structures unsupported')
            dt=(self.radius**2/d)*(2/3 if dimension==3 else 1) if d else math.inf
            m.sp[idx]=Species(support,dimension,int(s in self.structures or s=='__blocked__'),0,dt,1)
        m.sp[1].dimension=3
        gamma=(2*math.sqrt(2)+4*math.sqrt(3)+3*math.sqrt(6)+math.sqrt(22))**2/(72*(6*math.sqrt(2)+4*math.sqrt(3)+3*math.sqrt(6)))
        probabilities={}
        self.source_products=None
        for i,rule in enumerate(rules):
            rs=[self.index[s.serial()] for s in rule.reactants()];ps=[self.index[s.serial()] for s in rule.products()];k=float(rule.k())
            if len(rs)>2 or (rs and len(ps)>2):raise ValueError('Resident first/second-order rules support at most two products')
            if any(m.sp[p].structure for p in ps):raise ValueError('Structure products unsupported')
            if not rs:
                if not ps:raise ValueError('A source must create at least one molecule')
                if not hasattr(library(),'resident_create_sources'):
                    raise ValueError('The installed resident engine does not support zero-order sources')
                # The native clock is k * world.volume(), including for a
                # membrane product. The volume is that of the native HCP grid.
                rate=k*float(world.volume())
                if not math.isfinite(rate) or rate<0:raise ValueError('Invalid source rate')
                if self.source_products is None:
                    self.source_products=np.zeros((m.rules,m.species),dtype=np.int32)
                counts=np.bincount(ps,minlength=m.species)
                if counts.max()>np.iinfo(np.int32).max:raise ValueError('Source batch too large')
                self.source_products[i]=counts
                m.rr[i]=Rule(0,-1,-1,-1,-1,0,rate,0)
                continue
            if len(rs)==2 and len(ps)==2:
                surface=ps[0]
                volume=rs[1] if rs[0]==surface else rs[0]
                if (surface!=ps[1] or surface not in rs or m.sp[surface].dimension!=2
                        or m.sp[volume].dimension!=3 or m.sp[volume].structure):
                    raise ValueError('Resident two-product collisions require A(3D) + B(2D) -> B(2D) + B(2D)')
            probability=0
            if len(rs)==2:
                a,b=rs;da,db=m.sp[a].dimension,m.sp[b].dimension;Da,Db=diffusion[self.names[a]],diffusion[self.names[b]]
                if da==db==3:factor=1/(6*math.sqrt(2)*(Da+Db)*self.radius)
                elif da==db==2:factor=gamma/(Da+Db)
                else:
                    volume_d=Da if da==3 else Db;surface=b if da==3 else a
                    factor=math.sqrt(2)/(3*volume_d*self.radius)
                    if m.sp[surface].structure:factor*=2*math.sqrt(3)*self.radius**2
                probability=k*factor;key=tuple(sorted(rs));probabilities[key]=probabilities.get(key,0)+probability
            m.rr[i]=Rule(len(rs),rs[0],rs[1] if len(rs)>1 else -1,ps[0] if ps else -1,ps[1] if len(ps)>1 else -1,0,k,probability)
        for pair,total in probabilities.items():
            for idx in pair:m.sp[idx].alpha=min(m.sp[idx].alpha,1/total if total>1 else 1)
        for idx in range(m.species):m.sp[idx].dt*=m.sp[idx].alpha
        self.model=m
        if math.prod(self.shape)!=m.sites:raise ValueError('Inconsistent native HCP dimensions')
        self.base,self.neighbors=_geometry(self.shape,periodic,geometry_threads)
        for name in sorted(self.structures-{''}):
            # Real3 exposes exactly three coordinates. Iterating past the
            # third used to raise and catch a pybind exception for every site.
            parts=world.list_particles(e.core.Species(name))
            positions=(p.position() for _,p in parts)
            xyz=np.fromiter(((v[0],v[1],v[2]) for v in positions),
                            dtype=(np.float64,3),count=len(parts))
            check(library().resident_supports(m.sites,*self.shape,self.radius,ptr(xyz),
                                               len(parts),self.index[name],ptr(self.base)))
        # Restore the support under initially occupied mobile particles.
        for pool in cp['spaces'][0]:
            sites=np.fromiter((p[0] for p in pool['particles']),dtype=np.int64)
            if np.any(sites<0) or np.any(sites>=m.sites):raise ValueError('Initial site out of range')
            self.base[sites]=-self.index[pool['location']]-1
        digest=hashlib.sha256(bytes(m))
        digest.update(self.base)
        digest.update(self.neighbors)
        if self.source_products is not None:
            self.source_products.setflags(write=False)
            digest.update(b'zero-order-sources-v1')
            digest.update(np.float64(world.volume()).tobytes())
            digest.update(self.source_products)
            for name in self.names:
                encoded=name.encode('utf-8')
                digest.update(len(encoded).to_bytes(4,'little')+encoded)
        self.capture_distance=cp.get('surface_capture_distance',0.)
        self.contacts=None
        if self.capture_distance:
            digest.update(b'surface-capture-v1')
            digest.update(np.float64(self.capture_distance).tobytes())
            for rule in m.rr[:m.rules]:
                if rule.order!=2:continue
                a,b=m.sp[rule.a],m.sp[rule.b]
                if (a.dimension==b.dimension==2 and not a.structure and not b.structure
                        and a.location==b.location and self.capture_distance>2*self.radius):
                    if not periodic or not a.location:
                        raise ValueError('Surface capture requires a fixed membrane on the native periodic lattice')
                    self.contacts=np.frombuffer(world._surface_contacts(),dtype=np.int32)
                    if not m.sites<len(self.contacts)<=np.iinfo(np.int32).max:
                        raise ValueError('Invalid native surface capture table')
                    digest.update(self.contacts)
                    break
        self.fingerprint=digest.hexdigest()
        # Sample each occupied pool against the native neighbor API.
        for pool in cp['spaces'][0]:
            for site,_,_ in pool['particles'][:3]:
                voxel=world.get_voxel_nearby(e.core.Real3(*self.position(int(site))))
                native=[self.coordinate(n.position()) for n in world.list_neighbors(voxel)]
                if native!=list(self.neighbors[site]):raise ValueError('HCP neighbor conversion differs from native world')
    def coordinate(self,pos):
        x,y,z=pos[0],pos[1],pos[2];r=self.radius;col,row,_=self.shape
        c=int(math.floor(x/(r*math.sqrt(8/3))+.5));l=int(math.floor((y-(c%2)*r/math.sqrt(3))/(r*math.sqrt(3))+.5));rr=int(math.floor((z/r-(l+c)%2)/2+.5))
        return rr+1+row*(c+1+col*(l+1))
    def position(self,site):
        col,row,_=self.shape;c=site//row%col-1;l=site//(row*col)-1;r=site%row-1
        return (c*self.radius*math.sqrt(8/3),(c%2)*self.radius/math.sqrt(3)+l*self.radius*math.sqrt(3),(2*r+(l+c)%2)*self.radius)
    def instantiate(self,simulator,seed,backend='cuda',threads=1):
        import ecell4_base as e
        cp=e.capture_checkpoint(simulator)
        if cp['time']!=0 or len(cp['spaces'])!=1:raise ValueError('Initial state must be t=0 in one space')
        if cp.get('surface_capture_distance',0.)!=self.capture_distance:
            raise ValueError('Initial surface capture distance changed')
        pools=cp['spaces'][0]
        count=sum(len(pool['particles']) for pool in pools)
        if count>self.model.capacity:raise ValueError('Too many initial particles')
        p=np.empty(count,dtype=PARTICLE_DTYPE)
        offset=0
        lib=library()
        for pool in pools:
            if not pool['particles']:continue
            rows=np.ascontiguousarray(pool['particles'],dtype=np.int64)
            if rows.shape!=(len(pool['particles']),3):raise ValueError('Invalid initial particle data')
            if lib.resident_unpack(ptr(rows),len(rows),self.index[pool['species']],self.model.sites,ptr(p[offset:])):
                raise ValueError(lib.resident_error().decode())
            offset+=len(rows)
        owner=self.base.copy()
        if lib.resident_place(C.byref(self.model),ptr(p),len(p),ptr(owner)):
            raise ValueError(lib.resident_error().decode())
        return Simulator(self,p,owner,seed,backend,threads)

class Simulator:
    def __init__(self,prepared,particles,owner,seed,backend,threads):
        if backend not in ('cpu','cuda','metal') or not 1<=threads<=256:raise ValueError('Invalid executor')
        if backend=='cuda' and sys.platform=='darwin':raise ValueError('CUDA is unavailable on macOS')
        if backend=='metal' and sys.platform!='darwin':raise ValueError('Metal requires macOS')
        if not isinstance(seed,int) or not 0<=seed<2**64:raise ValueError('Seed must be an unsigned 64-bit integer')
        self.prepared=prepared;self.backend=backend;self.threads=threads
        args=(C.byref(prepared.model),ptr(owner),ptr(prepared.neighbors),ptr(particles),
              len(particles),seed,{'cpu':0,'cuda':1,'metal':2}[backend],threads)
        if prepared.source_products is not None:
            sites=(None,0) if prepared.contacts is None else (ptr(prepared.contacts),len(prepared.contacts))
            terms=prepared.source_products
            self.handle=library().resident_create_sources(*args,*sites,ptr(terms),terms.size)
        elif prepared.contacts is None:
            self.handle=library().resident_create(*args)
        else:
            if not hasattr(library(),'resident_create_surface'):
                raise RuntimeError('The installed resident engine does not support physical surface capture')
            self.handle=library().resident_create_surface(*args,ptr(prepared.contacts),len(prepared.contacts))
        if not self.handle:check(-1)
    def close(self):
        if self.handle:library().resident_destroy(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        if getattr(self,'handle',None):self.close()
    def run_until(self,until,lanes=256,host_threads=1,blocks=0):
        run_batch([self],until,lanes,host_threads,blocks)
    def sample_counts(self,boundaries):
        """Return rows in model order. Validate the whole group before moving."""
        self._ensure_open()
        times=np.ascontiguousarray(boundaries,dtype=np.float64)
        if times.ndim!=1 or not 1<=len(times)<=256:
            raise ValueError('Expected 1 to 256 observation times')
        counts=np.empty((len(times),self.prepared.model.species),dtype=np.int32)
        lib=library()
        if hasattr(lib,'resident_samples'):
            check(lib.resident_samples(self.handle,ptr(times),len(times),ptr(counts)))
        else:
            if not np.all(np.isfinite(times)) or times[0]<=self.state().time or np.any(np.diff(times)<=0):
                raise ValueError('Non-increasing sampling time')
            for i,t in enumerate(times):
                self.run_until(t)
                counts[i]=self.state().counts[:counts.shape[1]]
        return counts
    @property
    def last_blocks(self):
        self._ensure_open()
        return library().resident_last_blocks(self.handle)
    @property
    def metal_steps(self):
        self._ensure_open()
        return library().resident_metal_steps(self.handle)
    def metal_metrics(self):
        self._ensure_open()
        if self.backend!='metal' or not hasattr(library(),'resident_metal_metrics'):
            raise RuntimeError('Metal metrics require the current Metal library')
        counters=(U*5)()
        check(library().resident_metal_metrics(self.handle,counters,len(counters)))
        return dict(zip(('submissions','generated','ordered','wait_ns','gpu_ns'),counters))
    def _ensure_open(self):
        if not self.handle:raise RuntimeError('Resident simulator is closed')
    def state(self):
        self._ensure_open()
        state=State();check(library().resident_read(self.handle,C.byref(state),None,None));return state
    def counts(self):return dict(zip(self.prepared.names,self.state().counts))
    def export_particles(self):
        """Return live (site, species, id) records and float64 XYZ in slot order."""
        high=self.state().high
        particles=np.empty(high,dtype=PARTICLE_DTYPE)
        xyz=np.empty((high,3),dtype=np.float64)
        n=library().resident_export(self.handle,*self.prepared.shape,self.prepared.radius,
                                    high,ptr(particles),ptr(xyz))
        if n<0:check(n)
        return particles[:n],xyz[:n]
    def snapshot(self):
        self._ensure_open()
        state=State();p=np.empty(self.prepared.model.capacity,dtype=PARTICLE_DTYPE);o=np.empty(self.prepared.model.sites,dtype=np.int32)
        check(library().resident_read(self.handle,C.byref(state),ptr(p),ptr(o)))
        return state,p,o
    def source_clock(self):
        self._ensure_open()
        if self.prepared.source_products is None:return None
        clock=SourceClock()
        check(library().resident_source_clock(self.handle,C.byref(clock)))
        return clock
    def source_checkpoint(self,state):
        clock=self.source_clock()
        if clock is None:return None
        data=bytes(clock)
        return data+hashlib.sha256(bytes.fromhex(self.prepared.fingerprint)+bytes(state)+data).digest()
    def checkpoint(self):
        s,p,o=self.snapshot()
        # A pristine, never-launched world is also a complete observation.
        if not s.done and not s.time and not s.event and s.partial==-1:
            s.done=1
        cp=dict(version=VERSION,backend=self.backend,platform=sys.platform,model=self.prepared.fingerprint,state=bytes(s),particles=p.tobytes(),owners=o.tobytes())
        if self.prepared.source_products is not None:cp['source_clock']=self.source_checkpoint(s)
        return cp
    def restore(self,cp):
        self._ensure_open()
        if any(cp[k]!=v for k,v in dict(version=VERSION,backend=self.backend,platform=sys.platform,model=self.prepared.fingerprint).items()):raise ValueError('Incompatible resident checkpoint')
        if len(cp['state'])!=C.sizeof(State):raise ValueError('Invalid checkpoint state length')
        s=State.from_buffer_copy(cp['state']);p=np.frombuffer(cp['particles'],dtype=PARTICLE_DTYPE);o=np.frombuffer(cp['owners'],dtype=np.int32)
        has_source=self.prepared.source_products is not None
        if ('source_clock' in cp)!=has_source:raise ValueError('Missing or unexpected source clock')
        if has_source:
            raw=cp['source_clock']
            if not isinstance(raw,bytes) or len(raw)!=C.sizeof(SourceClock)+32 or (
                    hashlib.sha256(bytes.fromhex(self.prepared.fingerprint)+bytes(s)+raw[:-32]).digest()!=raw[-32:]):
                raise ValueError('Invalid source clock checksum')
            clock=SourceClock.from_buffer_copy(raw)
            if (clock.rejected>clock.attempts or clock.attempts>s.event or
                (s.time==0 and (clock.attempts or clock.due!=0)) or
                (s.time>0 and not clock.due>s.time)):
                raise ValueError('Invalid source clock')
        if len(p)!=self.prepared.model.capacity or len(o)!=self.prepared.model.sites:raise ValueError('Invalid checkpoint sizes')
        if not 0<=s.high<=len(p) or s.partial!=-1 or not s.done or s.error or not math.isfinite(s.time) or s.time<0 or s.event>=2**32:raise ValueError('Invalid checkpoint state')
        live_indices=np.flatnonzero(p[:s.high]['species']>=0);live=p[live_indices]
        if np.any(live['site']<0) or np.any(live['site']>=len(o)) or np.any(live['species']>=self.prepared.model.species):raise ValueError('Checkpoint particle out of range')
        if len(set(live['id']))!=len(live) or np.any(live['id']==0) or len(set(live['site']))!=len(live):raise ValueError('Checkpoint duplicate ID/site')
        if np.count_nonzero(o>=0)!=len(live) or not np.array_equal(o[live['site']],live_indices):raise ValueError('Checkpoint occupancy mismatch')
        for sp in range(self.prepared.model.species):
            if s.counts[sp]!=np.count_nonzero(live['species']==sp) or math.isnan(s.next[sp]) or s.next[sp]<s.time:raise ValueError('Checkpoint counts/calendar mismatch')
        expected=self.prepared.base.copy();expected[live['site']]=live_indices
        if not np.array_equal(expected,o):raise ValueError('Checkpoint support mismatch')
        for item in live:
            if self.prepared.base[item['site']]!=-self.prepared.model.sp[item['species']].location-1:raise ValueError('Checkpoint species support mismatch')
        if has_source:
            check(library().resident_restore_sources(self.handle,C.byref(s),ptr(p),ptr(o),C.byref(clock)))
        else:
            check(library().resident_restore(self.handle,C.byref(s),ptr(p),ptr(o)))
def run_batch(simulators,until,lanes=256,host_threads=1,blocks=0):
    if not simulators:raise ValueError('Empty simulation batch')
    if not isinstance(blocks,int) or not 0<=blocks<2**31:raise ValueError('Invalid CUDA block count')
    for sim in simulators:sim._ensure_open()
    if len({s.backend for s in simulators})!=1:raise ValueError('Mixed executors in one batch')
    if len({sim.handle for sim in simulators})!=len(simulators):raise ValueError('A batch must contain distinct independent worlds')
    handles=(C.c_void_p*len(simulators))(*(s.handle for s in simulators))
    check(library().resident_run_blocks(handles,len(simulators),until,lanes,host_threads,blocks))
