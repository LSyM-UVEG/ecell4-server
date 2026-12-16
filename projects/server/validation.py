"""Validate the numeric contract before passing values to the native solvers."""
import math
import re
from spatial_geometry import SURFACE_TYPES, FILAMENT_TYPES, validate_geometry, voxel_radius
from rng_state import validate_rng_state

UNITS = {"length": "um", "time": "s", "substance": "molecule"}
SOLVERS = {"ode", "gillespie", "spatiocyte"}


def number(value, label, minimum=0, positive=False, integer=False):
    try:
        if isinstance(value, bool) or value is None or value == "":
            raise ValueError()
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label}: enter a finite number") from None
    if not math.isfinite(result) or result < minimum or (positive and result == minimum):
        raise ValueError(f"{label}: must be finite and {'greater than' if positive else 'at least'} {minimum}")
    if integer and (not result.is_integer() or result > 2**31 - 1):
        raise ValueError(f"{label}: enter an integer between {minimum} and {2**31 - 1}")
    return result


def validate_request(raw):
    if raw.get("units", UNITS) != UNITS:
        raise ValueError("Use um, s and molecule units; convert values before importing")
    cfg = raw.get("simulation") or raw.get("config") or {}
    solver = cfg.get("solver", "ode")
    if solver not in SOLVERS:
        raise ValueError("Choose ODE, Gillespie or Spatiocyte")
    if not isinstance(cfg.get("save_random_state", False), bool):
        raise ValueError("Save random state must be true or false")
    if solver == "ode" and cfg.get("save_random_state", False):
        raise ValueError("ODE does not use a random generator")
    if not isinstance(cfg.get("checkpoints_enabled", False), bool):
        raise ValueError("Enable checkpoints must be true or false")
    if cfg.get("checkpoints_enabled"):
        interval = number(cfg.get("checkpoint_interval", 60), "Checkpoint interval (s)", positive=True)
        if cfg.get("checkpoint_clock", "wall") not in ("wall", "simulation"):
            raise ValueError("Checkpoint clock must be wall or simulation")
        if cfg.get("checkpoint_clock") == "simulation":
            start = float((raw.get("initial_state") or {}).get("source_time", 0))
            if start + float(cfg.get("duration", 10)) + interval == start + float(cfg.get("duration", 10)):
                raise ValueError("Checkpoint interval is too small at this simulation time")
        observers = raw.get("observers", [])
        if len(observers) > 1 or any(o.get("type") != "FixedIntervalNumberObserver" for o in observers):
            raise ValueError("Checkpoints support the default observer or one FixedIntervalNumberObserver")
    number(cfg.get("duration", 10), "Duration (s)", positive=True)
    for snake, camel, default in (("repeat_count", "repeatCount", 1), ("num_snapshots", "numSnapshots", 20)):
        number(cfg.get(snake, cfg.get(camel, default)), camel, minimum=1, integer=True)
    if not isinstance(cfg.get("center_on_lattice", False), bool):
        raise ValueError("Lattice centering must be true or false")
    if cfg.get("center_on_lattice") and solver != "spatiocyte":
        raise ValueError("Lattice centering requires Spatiocyte")
    if cfg.get("snapshot_interval") is not None:
        interval = number(cfg["snapshot_interval"], "Snapshot interval (s)", positive=True)
        duration = float(cfg.get("duration", 10))
        start = float((raw.get("initial_state") or {}).get("source_time", 0))
        if duration / interval > 2**31 - 1 or start + duration + interval == start + duration:
            raise ValueError("Snapshot interval is too small")
    seed = cfg.get("random_seed", cfg.get("randomSeed"))
    if seed not in (None, ""):
        number(seed, "Random seed", integer=True)
    voxel = cfg.get("voxel_radius", cfg.get("voxelRadius", 0.025))
    if voxel is not None:
        number(voxel, "Voxel radius (um)", positive=True)
    capture = cfg.get("surface_capture_distance", cfg.get("surfaceCaptureDistance"))
    if capture is not None:
        if solver != "spatiocyte":
            raise ValueError("Surface capture requires Spatiocyte")
        distance = number(capture, "Surface capture distance (um)", positive=True)
        if distance < 2 * voxel_radius(raw):
            raise ValueError("Surface capture distance must be at least one voxel diameter")
    edges = cfg.get("edge_lengths", cfg.get("edgeLengths"))
    if edges is None:
        number(cfg.get("volume", 1), "Volume (um^3)", positive=True)
        edges = [float(cfg.get("volume", 1))**(1/3)] * 3
    if not isinstance(edges, list) or len(edges) != 3:
        raise ValueError("World dimensions must have three lengths in um")
    for edge in edges:
        number(edge, "World length (um)", positive=True)
    if solver == "spatiocyte" and min(edges) <= 2 * voxel_radius(raw):
        raise ValueError("World length must exceed the voxel diameter")

    species = raw.get("species", [])
    ids, names = set(), set()
    for sp in species:
        sid = sp.get("id")
        name = re.sub(r"[^a-zA-Z0-9_]", "_", sp.get("name") or sid or "")
        if not sid or sid in ids or not name or name in names:
            raise ValueError("Species IDs and normalized names must be unique and nonempty")
        ids.add(sid)
        names.add(name)
        number(sp.get("radius", 0.005), f"{name} radius (um)", positive=True)
        number(sp.get("D", sp.get("diffusion", 1)), f"{name} diffusion (um^2/s)")
        if sp.get("dimension", 3) not in (2, 3):
            raise ValueError(f"{name}: dimension must be 2 or 3")
    if not species:
        raise ValueError("Add at least one species")
    sites = raw.get("structure_sites", [])
    molecular_ids = set(ids)
    for site in sites:
        if solver != "spatiocyte" or site.get("dimension") != 2:
            raise ValueError("Free surface sites require Spatiocyte and dimension 2")
        if not site.get("id") or site["id"] in ids or not site.get("name") or site["name"] in names:
            raise ValueError("Free site IDs and names must be distinct from molecules")
        ids.add(site["id"])
        names.add(site["name"])
    site_ids = ids - molecular_ids
    for rxn in raw.get("reactions", []):
        reactants, products = rxn.get("reactants", []), rxn.get("products", [])
        if not reactants and not products:
            raise ValueError("Connect each reaction to at least one species")
        if any(sid not in ids for sid in reactants + products):
            raise ValueError("A reaction refers to a missing species")
        if site_ids.intersection(reactants + products):
            partners = [sp for sp in species if sp["id"] in reactants]
            formed = [sp for sp in species if sp["id"] in products]
            if (len(reactants) != 2 or len(products) != 1 or len(site_ids.intersection(reactants)) != 1
                    or len(partners) != 1 or partners[0].get("dimension", 3) != 3
                    or len(formed) != 1 or formed[0].get("dimension", 3) != 2 or rxn.get("reversible")):
                raise ValueError("Free site adsorption requires site + volume molecule -> surface molecule; define release separately")
        if len(reactants) > 2 or (rxn.get("reversible") and len(products) > 2):
            raise ValueError("The editor supports reactions of order 0, 1 or 2")
        number(rxn.get("k"), f"Reaction {rxn.get('id')} k")
        if rxn.get("reversible"):
            number(rxn.get("kr"), f"Reaction {rxn.get('id')} kr")

    structures = raw.get("structures", [])
    by_name = {re.sub(r"[^a-zA-Z0-9_]", "_", s.get("name") or s["id"]): s for s in structures}
    molecular_names = {re.sub(r"[^a-zA-Z0-9_]", "_", s.get("name") or s["id"]) for s in species}
    if len(by_name) != len(structures) or molecular_names.intersection(by_name):
        raise ValueError("Structure names must be unique and distinct from species names")
    for site in sites:
        location = site.get("location")
        structure = by_name.get(location)
        if not structure or (structure.get("parent_name") and structure.get("region_mode") != "independent" and structure["shape"]["type"] not in SURFACE_TYPES):
            raise ValueError("Free sites must refer to a physical diffusion region")
        expected = location if structure["shape"]["type"] in SURFACE_TYPES else location + "_surface"
        if site["name"] != expected:
            raise ValueError("Free site name must match its native surface")
    for sp in species:
        if sp.get("name", sp["id"]) in {n + "_surface" for n in by_name}:
            raise ValueError("A surface vacancy must be declared in structure_sites, not as a molecule")
    for name, structure in by_name.items():
        seen = {name}
        parent = structure.get("parent_name")
        while parent:
            if parent in seen or parent not in by_name:
                raise ValueError("Invalid or cyclic structure hierarchy")
            seen.add(parent)
            parent = by_name[parent].get("parent_name")
        shape = structure.get("shape", {})
        if shape.get("type") not in ("Sphere", "Rod", "Box", "PlanarSurface", "TriangleMesh", "SphericalSurface", "Cylinder", "CylindricalSurface", "CurvedFilament", "FilamentPath"):
            raise ValueError("Unsupported structure shape")
        if shape.get("type") in FILAMENT_TYPES:
            if solver != "spatiocyte":
                raise ValueError("Curved filaments require Spatiocyte")
            if structure.get("parent_name") and structure.get("region_mode") != "independent":
                raise ValueError("A curved filament must be an independent cell compartment")
        if structure.get("parent_name") and by_name[structure["parent_name"]]["shape"]["type"] in FILAMENT_TYPES and structure.get("region_mode") != "independent" and shape.get("type") not in SURFACE_TYPES:
            raise ValueError("Shapes inside a curved filament must be independent compartments")
        params = shape.get("params", {})
        validate_geometry(structure)
        if shape["type"] not in SURFACE_TYPES | {"Box"}:
            number(params.get("radius"), f"{name} radius (um)", positive=True)
        for key in ("length", "half_height"):
            if key in params:
                number(params[key], f"{name} {key} (um)", positive=True)
        center = params.get("center", params.get("origin", [0, 0, 0]))
        if len(center) != 3:
            raise ValueError("Structure position requires three coordinates")
        for value in center:
            number(value, f"{name} coordinate (um)", minimum=-math.inf)
    for sp in species:
        if sp.get("location") and sp["location"] not in by_name:
            raise ValueError(f"{sp['name']}: unknown location")
    for ic in raw.get("initial_conditions", raw.get("initialConditions", [])):
        if ic.get("species_id", ic.get("speciesId")) not in molecular_ids:
            raise ValueError("An initial condition refers to a missing species")
        number(ic.get("amount"), "Initial amount (molecules)", integer=solver != "ode")
        if ic.get("location") and ic["location"] not in by_name:
            raise ValueError("An initial condition refers to a missing location")

    if solver == "spatiocyte":
        def region(name):
            while name and by_name[name].get("parent_name") and by_name[name].get("region_mode") != "independent" and by_name[name]["shape"]["type"] not in SURFACE_TYPES:
                name = by_name[name]["parent_name"]
            return name
        for sp in species:
            regions = {region(ic.get("location") or sp.get("location")) for ic in raw.get("initial_conditions", [])
                       if ic.get("species_id") == sp["id"]}
            if sp.get("location"):
                regions.add(region(sp["location"]))
            if len(regions) > 1:
                raise ValueError(f"{sp['id']}: each native population needs one diffusion region")
            if any(r and by_name[r]["shape"]["type"] in SURFACE_TYPES for r in regions) and sp.get("dimension", 3) != 2:
                raise ValueError(f"{sp['id']}: use a surface species (dimension 2) on a plane or mesh")

    for observer in raw.get("observers", []):
        if observer.get("type") not in ("FixedIntervalNumberObserver", "FixedIntervalTrajectoryObserver", "FixedIntervalHDF5Observer"):
            raise ValueError("Unsupported observer type")
        number(observer.get("interval", 1), "Observer interval (s)", positive=True)

    frame = raw.get("initial_state")
    if frame is not None:
        validate_frame(frame, raw, edges)


def validate_frame(frame, raw, edges):
    if frame.get("source_executor") not in (None, "native", "cpu", "threads", "cuda", "metal"):
        raise ValueError("Invalid source frame executor")
    if frame.get("structure_sites", []) != raw.get("structure_sites", []):
        raise ValueError("Frame free surface sites have changed")
    if bool(frame.get("center_on_lattice")) != bool(raw.get("simulation", {}).get("center_on_lattice")):
        raise ValueError("Frame lattice centering has changed")
    if frame.get("units") != UNITS:
        raise ValueError("Frame units must be um, s and molecule")
    solver = raw["simulation"]["solver"]
    if frame.get("solver") != solver:
        raise ValueError("Use the same solver as the selected frame")
    if not isinstance(frame.get("restore_random_state", True), bool):
        raise ValueError("Restore random state must be true or false")
    if frame.get("random_state") is not None:
        validate_rng_state(frame["random_state"])
        if solver == "ode":
            raise ValueError("ODE frames cannot contain random state")
        if frame.get("restore_random_state", True) and int(float(raw["simulation"].get("repeat_count", raw["simulation"].get("repeatCount", 1)))) != 1:
            raise ValueError("Restoring a saved random state requires one repeat; disable restoration to run an ensemble")
    start = number(frame.get("source_time"), "Source frame time (s)")
    duration = number(raw["simulation"].get("duration", 10), "Duration (s)", positive=True)
    snapshots = raw["simulation"].get("num_snapshots", raw["simulation"].get("numSnapshots", 20))
    intervals = max(1000, int(float(snapshots)))
    if not math.isfinite(start + duration) or start + duration / intervals <= start:
        raise ValueError("The additional duration is outside the time precision supported at this frame")
    for observer in raw.get("observers", []):
        if start + float(observer.get("interval", 1)) <= start:
            raise ValueError("The observer interval is too small at this frame time")
    if frame.get("species") != raw["species"]:
        raise ValueError("Frame species, dimensions, diffusion, radius or locations have changed; select manual conditions")
    if frame.get("edge_lengths") != edges or frame.get("structures") != raw.get("structures", []):
        raise ValueError("Frame geometry has changed; restore the original world or select manual conditions")
    ids = {sp["id"] for sp in raw["species"]}
    counts = frame.get("counts", {})
    if set(counts) != ids:
        raise ValueError("Frame must contain a count for every species")
    for sid, value in counts.items():
        number(value, f"Frame count {sid}", integer=solver != "ode")
    if solver == "spatiocyte":
        voxel = voxel_radius(raw)
        if frame.get("voxel_radius") != voxel:
            raise ValueError("Frame voxel radius differs from the current lattice")
        positions = frame.get("positions", {})
        if set(positions) != ids:
            raise ValueError("Spatial frame must contain positions for every species")
        for sid, points in positions.items():
            if len(points) != counts[sid]:
                raise ValueError("Frame counts and positions disagree")
            for point in points:
                if len(point) != 3:
                    raise ValueError("Frame positions require x, y and z")
                for axis, value in enumerate(point):
                    number(value, "Frame coordinate (um)")
                    # The HCP lattice may slightly extend the requested box.
                    if value > edges[axis] + 2 * voxel:
                        raise ValueError("Frame position is outside the world")
