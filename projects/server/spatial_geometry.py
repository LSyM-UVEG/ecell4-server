"""Spatial model helpers shared by validation and standalone Python export."""
import math


SURFACE_TYPES = {"PlanarSurface", "TriangleMesh"}
FILAMENT_TYPES = {"CurvedFilament", "FilamentPath"}


def voxel_radius(raw):
    cfg = raw.get("simulation") or raw.get("config") or {}
    explicit = cfg.get("voxel_radius", cfg.get("voxelRadius"))
    if explicit is not None:
        return float(explicit)
    return min((float(s.get("radius", 0.005)) for s in raw.get("species", [])), default=0.025)


def vector(value, label, positive=False):
    if not isinstance(value, list) or len(value) != 3 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        or (positive and v <= 0) for v in value
    ):
        raise ValueError(f"{label} needs three finite {'positive ' if positive else ''}coordinates")
    return value


def validate_geometry(structure):
    shape = structure["shape"]
    kind, params = shape["type"], shape.get("params", {})
    if kind == "FilamentPath":
        thickness, segments = params.get("thickness"), params.get("segments")
        finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        if not finite(thickness) or thickness <= 0:
            raise ValueError("Filament diameter must be positive and finite")
        if not isinstance(segments, list) or not 1 <= len(segments) <= 16:
            raise ValueError("Filament path needs 1 to 16 segments")
        for segment in segments:
            if not isinstance(segment, dict) or not all(finite(segment.get(k)) for k in ("length", "curvature")) or segment["length"] <= 0:
                raise ValueError("Each filament segment needs positive length and finite curvature")
            if abs(segment["curvature"]) * thickness / 2 >= 1:
                raise ValueError("Each curvature radius must exceed half the diameter")
        if not math.isfinite(sum(s["length"] for s in segments)) or sum(abs(s["length"] * s["curvature"]) for s in segments) > math.pi + 1e-12:
            raise ValueError("The sum of absolute filament bends must not exceed 180 degrees")
    if kind == "CurvedFilament":
        length, thickness, curvature = (params.get(k) for k in ("length", "thickness", "curvature"))
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (length, thickness, curvature)):
            raise ValueError("Filament dimensions and curvature must be finite numbers")
        if not 0 < thickness < length:
            raise ValueError("Filament length must exceed its positive thickness")
        if abs(curvature) * (length - thickness) > math.pi + 1e-12 or abs(curvature) * thickness / 2 >= 1:
            raise ValueError("Filament must bend at most 180 degrees without self-intersection")
    if kind == "Box":
        vector(params.get("size"), "Box size", True)
    if kind in SURFACE_TYPES:
        faces = params.get("triangles")
        if not isinstance(faces, list) or not faces:
            raise ValueError("A surface needs triangles")
        for face in faces:
            if not isinstance(face, list) or len(face) != 3:
                raise ValueError("A triangle needs three vertices")
            a, b, c = [vector(p, "Triangle") for p in face]
            u, v = [x-y for x, y in zip(b, a)], [x-y for x, y in zip(c, a)]
            if not any(u[i]*v[(i+1)%3] != u[(i+1)%3]*v[i] for i in range(3)):
                raise ValueError("The mesh contains a degenerate triangle")
    if "rotation" in params:
        rows = params["rotation"]
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError("Rotation needs three rows")
        for row in rows:
            vector(row, "Rotation row")
        if any(abs(sum(a*b for a,b in zip(u,v)) - int(i==j)) > 1e-8
               for i,u in enumerate(rows) for j,v in enumerate(rows)):
            raise ValueError("The rotation matrix must be orthonormal")
    if kind in ("Cylinder", "CylindricalSurface"):
        axis = vector(params.get("axis", [0,0,1]), "Cylinder axis")
        if abs(math.hypot(*axis)-1) > 1e-8:
            raise ValueError("The cylinder axis must have unit length")


# Spatiocyte's native PlanarSurface occupies an infinite plane; MeshSurface
# depends on VTK. Rasterize just the finite triangles onto this world's HCP grid.
SURFACE_SOURCE = '''
def add_triangle_surface(world, name, parent, faces, voxel_radius):
    species = Species(name, voxel_radius, voxel_radius, parent, 2)
    edges = tuple(world.edge_lengths())
    empty = PlanarSurface(Real3(0, 0, 2*edges[2]), Real3(1, 0, 0), Real3(0, 1, 0))
    world.add_structure(species, empty)
    placed = set()
    for face in faces:
        a, b, c = np.asarray(face, dtype=float)
        if any(any(x < 0 or x >= length for x, length in zip(vertex, edges)) for vertex in (a, b, c)):
            raise ValueError(f"{name}: triangle extends outside the world")
        steps = max(1, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-a), np.linalg.norm(c-b)) / voxel_radius)))
        for i in range(steps+1):
            for j in range(steps+1-i):
                point = a + (i*(b-a) + j*(c-a))/steps
                voxel = world.get_voxel_nearby(Real3(*point))
                key = tuple(voxel.position())
                if key in placed:
                    continue
                if world.get_voxel_at(voxel)[1].serial() != parent or world.new_voxel_structure(species, voxel) is None:
                    raise ValueError(f"{name}: surface overlaps another region or lies outside its parent")
                placed.add(key)
    return len(placed)
'''

PLACEMENT_SOURCE = '''
def place_in_shape(world, species, location, shape, amount, surface=False):
    # Sample actual available sites without replacement. This also terminates
    # when a requested subregion is empty or over capacity.
    radius = world.voxel_radius()
    sites = []
    for _, particle in world.list_particles(Species(location)):
        point = particle.position()
        distance = shape.is_inside(point)
        if distance <= 0 and (not surface or distance >= -2*radius):
            sites.append(point)
    if len(sites) < amount:
        raise ValueError(f"{species.serial()}: requested {amount} molecules but only {len(sites)} sites in the initial region")
    for _ in range(amount):
        i = world.rng().uniform_int(0, len(sites)-1)
        point = sites[i]
        sites[i] = sites[-1]
        sites.pop()
        if world.new_particle(species, point) is None:
            raise ValueError("Initial site is already occupied")
'''


# The STL/preview approximates this same closed contour. Geometry is sampled
# from the continuous solid, not from individual rods or internal membranes.
CURVED_SOURCE = '''
_filament_cache = {}

class CurvedFilamentGeometry:
    def __init__(self, center, length, thickness, curvature, rotation):
        import math
        self.center = np.asarray(tuple(center), dtype=float)
        self.rotation = np.asarray(rotation, dtype=float)
        self.radius = thickness / 2
        self.span = length - thickness
        self.curvature = curvature
        self.half_angle = abs(curvature) * self.span / 2
        x = self.span / 2 if not curvature else abs(math.sin(self.half_angle) / curvature)
        y = 0 if not curvature else 2 * math.sin(self.half_angle / 2)**2 / curvature
        low = [-x - self.radius, min(0, y) - self.radius, -self.radius]
        high = [x + self.radius, max(0, y) + self.radius, self.radius]
        import itertools
        corners = np.asarray(list(itertools.product(*zip(low, high)))) @ self.rotation.T + self.center
        self.low, self.high = corners.min(axis=0), corners.max(axis=0)

    def distances(self, points):
        p = (np.asarray(points) - self.center) @ self.rotation
        k = self.curvature
        if k == 0:
            x = np.clip(p[..., 0], -self.span / 2, self.span / 2)
            y = np.zeros_like(x)
        else:
            a = np.clip(np.arctan2(k * p[..., 0], 1 - k * p[..., 1]), -self.half_angle, self.half_angle)
            x, y = np.sin(a) / k, 2 * np.sin(a / 2)**2 / k
        return np.sqrt((p[..., 0]-x)**2 + (p[..., 1]-y)**2 + p[..., 2]**2) - self.radius

    def is_inside(self, point):
        return float(self.distances(tuple(point)))

    def add_to_world(self, world, name, parent, voxel_radius):
        import math
        r = voxel_radius
        edges = np.asarray(tuple(world.edge_lengths()))
        if np.any(self.low < 2*r) or np.any(self.high > edges - 2*r):
            raise ValueError(f"{name}: enlarge WORLD or move the filament; its bounding box needs a two-voxel-radius margin")
        if self.radius <= 2*r:
            raise ValueError(f"{name}: thickness must exceed four voxel radii")
        volume = Species(name, r, r, parent, 3)
        surface = Species(name + "_surface", r, r, name, 2)
        # Register both structure pools even when no molecules use the membrane.
        empty = Sphere(Real3(*(edges*2)), r)
        world.add_structure(volume, empty)
        world.add_structure(surface, empty.surface())
        # Native helpers classify the geometry and can insert both ordered pools.
        # Standalone exports retain the original independent Python path.
        import os
        if os.getenv("ECELL_FILAMENT_BACKEND", "auto") != "python":
            try:
                from lsym_resident import add_filament
            except ImportError:
                add_filament = None
            if add_filament is not None:
                workers = int(os.getenv("ECELL_FILAMENT_THREADS") or min(4, os.cpu_count() or 1))
                result = add_filament(self, world, volume, surface, parent, Real3, r, _filament_cache, workers)
                if result is not None:
                    return result
        # Coordinates of the native HCP lattice, including its alternating rows.
        dx, dy, stagger = r * math.sqrt(8/3), r * math.sqrt(3), r / math.sqrt(3)
        voxels = []
        for col in range(max(0, math.floor(self.low[0]/dx)), math.ceil(self.high[0]/dx)+1):
            x = col*dx
            offset_y = (col % 2)*stagger
            for layer in range(max(0, math.floor((self.low[1]-offset_y)/dy)), math.ceil((self.high[1]-offset_y)/dy)+1):
                y = offset_y + layer*dy
                offset_z = ((layer+col) % 2)*r
                rows = np.arange(max(0, math.floor((self.low[2]-offset_z)/(2*r))), math.ceil((self.high[2]-offset_z)/(2*r))+1)
                points = np.column_stack((np.full(len(rows), x), np.full(len(rows), y), rows*(2*r)+offset_z))
                for point in points[self.distances(points) <= 0]:
                    voxel = world.get_voxel_nearby(Real3(*map(float, point)))
                    if not np.allclose(tuple(voxel.position()), point, rtol=0, atol=r*1e-6):
                        raise RuntimeError("The engine HCP lattice does not match the filament sampler")
                    if world.get_voxel_at(voxel)[1].serial() != parent or world.new_voxel_structure(volume, voxel) is None:
                        raise ValueError(f"{name}: filament overlaps another region or lies outside its parent")
                    voxels.append(voxel)
        membrane_count = 0
        for voxel in voxels:
            if self.is_inside(voxel.position()) < -2*r:
                continue
            neighbors = world.list_neighbors(voxel)
            if any(self.distances([tuple(n.position()) for n in neighbors]) > 0):
                if world.new_voxel_structure(surface, voxel) is None:
                    raise RuntimeError(f"{name}: could not construct the membrane")
                membrane_count += 1
        if not 0 < membrane_count < len(voxels):
            raise ValueError(f"{name}: voxel size leaves no cytoplasm or membrane")
        return len(voxels), membrane_count
'''

# Piecewise constant curvature, C1 joins, a single solid and two external caps.
# Internal segment ends are used only for the distance calculation. Membership
# and membrane sites are classified against the complete union, never per piece.
PATH_SOURCE = '''
def filament_path_frame(segments, distance):
    import math
    point, angle = np.zeros(3), 0.0
    remaining = max(0.0, min(sum(s["length"] for s in segments), distance))
    for segment in segments:
        step, k = min(remaining, segment["length"]), segment["curvature"]
        x = step if k == 0 else math.sin(k*step)/k
        y = 0 if k == 0 else 2*math.sin(k*step/2)**2/k
        point += [math.cos(angle)*x-math.sin(angle)*y, math.sin(angle)*x+math.cos(angle)*y, 0]
        angle += k*step
        remaining -= step
        if remaining <= 0:
            break
    return point, angle

class FilamentPathGeometry(CurvedFilamentGeometry):
    def __init__(self, center, thickness, segments, rotation):
        import itertools, math
        self.center = np.asarray(tuple(center), dtype=float)
        self.rotation = np.asarray(rotation, dtype=float)
        self.radius = thickness/2
        self.span = sum(s["length"] for s in segments)
        self.segments = segments
        offset, _ = filament_path_frame(segments, self.span/2)
        self.parts, extrema = [], []
        distance = 0.0
        for segment in segments:
            length, k = segment["length"], segment["curvature"]
            point, angle = filament_path_frame(segments, distance + length/2)
            turn = np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
            self.parts.append(CurvedFilamentGeometry(self.rotation @ (point-offset) + self.center,
                length+thickness, thickness, k, self.rotation @ turn))
            candidates = [distance, distance+length]
            _, a0 = filament_path_frame(segments, distance)
            if k:
                a1 = a0+k*length
                for q in range(math.ceil(min(a0,a1)/(math.pi/2)), math.floor(max(a0,a1)/(math.pi/2))+1):
                    candidates.append(distance+(q*math.pi/2-a0)/k)
            extrema.extend(filament_path_frame(segments, s)[0]-offset for s in candidates)
            distance += length
        low, high = np.min(extrema,axis=0)-self.radius, np.max(extrema,axis=0)+self.radius
        corners = np.asarray(list(itertools.product(*zip(low,high)))) @ self.rotation.T + self.center
        self.low, self.high = corners.min(axis=0), corners.max(axis=0)

    def distances(self, points):
        return np.minimum.reduce([part.distances(points) for part in self.parts])
'''
