import json
import math
import re
import copy
import secrets
import sys
from pathlib import Path
from spatial_geometry import voxel_radius, SURFACE_TYPES, SURFACE_SOURCE, PLACEMENT_SOURCE, CURVED_SOURCE, PATH_SOURCE, FILAMENT_TYPES
from validation import validate_request, UNITS
from rng_state import script_source as rng_script_source
from storage_paths import storage_script_source
from checkpoints import script_source as checkpoint_script_source, snapshot_schedule, sampling_source
from live_results import live_results_source

class ECell4Parser:
    def __init__(self, config):
        if isinstance(config, str):
            config = json.loads(config)
        self.raw = config
        self.species = []
        self.structureSites = config.get("structure_sites", [])
        self.reactions = []
        self.initialConditions = []
        self.structures = []
        self.simulation = {}
        self.observers = []
        self.resume_checkpoint = None
        self.checkpoint_digest = None
        self.resident = False
        self.checkpoint_directory = None
        self.live_file = None
        self._parse()

    def _parse(self):
        self._parseSpecies()
        self._parseReactions()
        self._parseInitialConditions()
        self._parseStructures()
        self._parseSimulation()
        self._parseObservers()

    def _parseSpecies(self):
        for sp in self.raw.get("species", []):
            self.species.append({
                "id": sp["id"],
                "name": self._safeName(sp.get("name") or sp["id"]),
                "radius": self._num(sp.get("radius")),
                "D": self._num(sp.get("D") if sp.get("D") is not None else sp.get("diffusion")),
                "location": self._safeName(sp.get("location")),
                "dimension": self._int(sp.get("dimension") if sp.get("dimension") is not None else 3),
            })

    def _parseReactions(self):
        for rxn in self.raw.get("reactions", []):
            k = self._num(rxn.get("k")) or 0
            kr = self._num(rxn.get("kr")) or 0
            reversible = rxn.get("reversible", False)
            if reversible and kr <= 0:
                reversible = False

            self.reactions.append({
                "id": rxn["id"],
                "reactants": rxn.get("reactants", []),
                "products": rxn.get("products", []),
                "k": k,
                "kr": kr,
                "reversible": reversible,
            })

    def _parseInitialConditions(self):
        raw_ic = self.raw.get("initial_conditions") or self.raw.get("initialConditions") or []
        if self.raw.get("initial_state"):
            raw_ic = self.raw["initial_state"].get("initial_conditions", [])
        for ic in raw_ic:
            self.initialConditions.append({
                "speciesId": ic.get("species_id") or ic.get("speciesId"),
                "amount": self._num(ic.get("amount")) or 0,
                "location": self._safeName(ic.get("location")),
            })

    def _parseStructures(self):
        rawStructures = self.raw.get("structures", [])
        for s in rawStructures:
            shapeData = s.get("shape", {})
            shapeType = shapeData.get("type")
            params = shapeData.get("params", {})

            parsed = {
                "id": s["id"],
                "name": self._safeName(s.get("name") or s["id"]),
                "type": shapeType,
                "dimension": self._int(s.get("dimension") if s.get("dimension") is not None else 3),
                "center": params.get("center") or params.get("origin") or [0, 0, 0],
                "radius": self._num(params.get("radius")),
                "parentName": self._safeName(s.get("parent_name")),
            }

            parsed["separate"] = s.get("region_mode") == "independent" or shapeType in SURFACE_TYPES or shapeType in FILAMENT_TYPES
            if shapeType == "CurvedFilament":
                parsed.update(length=params["length"], thickness=params["thickness"], curvature=params["curvature"],
                              rotation=params.get("rotation", [[1,0,0],[0,1,0],[0,0,1]]))
            if shapeType == "FilamentPath":
                parsed.update(thickness=params["thickness"], segments=params["segments"],
                              rotation=params.get("rotation", [[1,0,0],[0,1,0],[0,0,1]]))
            if shapeType == "Box":
                parsed["size"] = params["size"]
            if shapeType in SURFACE_TYPES:
                parsed["triangles"] = params["triangles"]
            if shapeType == "Rod" or shapeType == "Box":
                parsed["length"] = self._num(params.get("length"))
                rotation = params.get("rotation")
                if rotation is not None:
                    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
                        raise ValueError("Rod rotation must be a 3 by 3 matrix")
                    rows = [[float(v) for v in row] for row in rotation]
                    if not all(math.isfinite(v) for row in rows for v in row):
                        raise ValueError("Rod rotation must contain finite values")
                    parsed["rotation"] = rows
            if shapeType in ("Cylinder", "CylindricalSurface"):
                parsed["axis"] = params.get("axis", [0, 0, 1])
                half_height = params.get("half_height")
                parsed["halfHeight"] = self._num(half_height if half_height is not None else 0.5)

            self.structures.append(parsed)

        self._sortStructures()

    def _sortStructures(self):
        byName = {s["name"]: s for s in self.structures}
        sorted_list = []
        added = set()
        visiting = set()

        def add(s):
            if s["name"] in added:
                return
            if s["name"] in visiting:
                raise ValueError("Cyclic structure hierarchy")
            visiting.add(s["name"])
            if s.get("parentName") and byName.get(s["parentName"]) and s["parentName"] not in added:
                add(byName[s["parentName"]])
            sorted_list.append(s)
            added.add(s["name"])

        for s in self.structures:
            add(s)
        self.structures = sorted_list

    def _parseSimulation(self):
        cfg = self.raw.get("simulation") or self.raw.get("config") or {}
        edge_lengths = cfg.get("edge_lengths") or cfg.get("edgeLengths")
        if not edge_lengths and self.raw.get("worldSize"):
            ws = self._num(self.raw.get("worldSize"))
            if ws:
                edge_lengths = [ws, ws, ws]

        self.simulation = {
            "duration": self._num(cfg.get("duration")) or 10,
            "startTime": self._num((self.raw.get("initial_state") or {}).get("source_time")) or 0.0,
            "saveRandomState": cfg.get("save_random_state", False),
            "checkpointsEnabled": cfg.get("checkpoints_enabled", False),
            "solver": cfg.get("solver", "ode"),
            "volume": self._num(cfg.get("volume")) or 1.0,
            "edgeLengths": edge_lengths,
            "repeatCount": self._int(cfg.get("repeat_count") if cfg.get("repeat_count") is not None else cfg.get("repeatCount")) or 1,
            "numSnapshots": self._int(cfg.get("num_snapshots") if cfg.get("num_snapshots") is not None else cfg.get("numSnapshots")) or 20,
            "randomSeed": self._int(cfg.get("random_seed") if cfg.get("random_seed") is not None else cfg.get("randomSeed")),
            "voxelRadius": self._num(cfg.get("voxel_radius") if cfg.get("voxel_radius") is not None else cfg.get("voxelRadius")),
            "surfaceCaptureDistance": self._num(cfg.get("surface_capture_distance", cfg.get("surfaceCaptureDistance"))),
        }

    def _parseObservers(self):
        rawObs = self.raw.get("observers", [])
        if len(rawObs) > 0:
            for obs in rawObs:
                self.observers.append({
                    "type": obs.get("type"),
                    "interval": self._num(obs.get("interval")) or 1.0,
                    "targets": obs.get("targets"),
                    "filenamePattern": obs.get("filename_pattern"),
                })
        if not any(o["type"] == "FixedIntervalNumberObserver" for o in self.observers):
            self.observers.append({
                "type": "FixedIntervalNumberObserver",
                "interval": self.simulation["duration"] / 1000.0,
                "targets": [sp["id"] for sp in self.species],
            })

    def generatePython(self, json_output_file=None, progress_file=None, checkpoint_directory=None, resume_checkpoint=None, live_file=None):
        validate_request(self.raw)
        cfg = self.simulation
        self.executor = "native"
        self.native_reason = None
        if cfg["solver"] == "spatiocyte" and json_output_file:
            self.executor = (self.raw.get("simulation") or self.raw.get("config") or {}).get("spatiocyte_executor", "native")
            if self.executor not in ("native", "auto", "cpu", "threads", "cuda", "metal"):
                raise ValueError("Invalid Spatiocyte executor")
            frame = self.raw.get("initial_state") or {}
            restore_rng = frame.get("random_state") and frame.get("restore_random_state", True)
            # Only positions are portable between executors. Exact continuation
            # and the native RNG keep their existing engine requirements.
            if (cfg["checkpointsEnabled"] and self.executor != "cuda") or cfg["saveRandomState"] or restore_rng:
                self.native_reason = "continuation"
            elif self.executor == "auto" and frame.get("source_executor") == "native":
                self.native_reason = "source"
            # Keep the original automatic policy for fresh models with sites.
            elif len(self.observers) != 1 or (self.structureSites and not frame and self.executor == "auto"):
                self.native_reason = "model"
            if self.native_reason and self.executor not in ("auto", "native"):
                raise ValueError("This model, observer or continuation requires native Spatiocyte")
        if self.executor == "native":
            self.native_reason = None
        self.resident = self.executor != "native" and not self.native_reason
        if ((cfg["checkpointsEnabled"] or self.resident) and cfg["solver"] != "ode"
                and self.simulation["randomSeed"] is None):
            # Future repeats must not acquire new clock-based seeds after a
            # process restart. Choose once and retain it in the saved request.
            seed = (resume_checkpoint["request"]["simulation"]["random_seed"]
                    if resume_checkpoint else secrets.randbelow(2**31))
            self.raw = copy.deepcopy(self.raw)
            self.raw.setdefault("simulation", copy.deepcopy(self.raw.get("config", {})))["random_seed"] = seed
            self.simulation["randomSeed"] = seed
        self.progress_file = progress_file
        self.live_file = live_file
        self.rng_directory = str(Path(json_output_file).resolve().parent) if json_output_file else None
        self.checkpoint_directory = str(checkpoint_directory) if checkpoint_directory else None
        self.resume_checkpoint = resume_checkpoint
        parts = [
            self._genHeader(),
            storage_script_source(),
            self._genImports(),
            self._genModel(),
        ]
        if any(s["type"] in SURFACE_TYPES for s in self.structures):
            parts.append(SURFACE_SOURCE)
        if any(s["type"] in FILAMENT_TYPES for s in self.structures):
            parts.append(CURVED_SOURCE)
        if any(s["type"] == "FilamentPath" for s in self.structures):
            parts.append(PATH_SOURCE)
        if any(ic.get("location") != self._getEffectiveLocation(ic.get("location")) for ic in self.initialConditions):
            parts.append(PLACEMENT_SOURCE)
        if live_file:
            names = [sp["name"] for sp in self.species]
            edges = self.simulation["edgeLengths"]
            side = max(map(float, edges)) if edges else self.simulation["volume"] ** (1 / 3)
            parts += [live_results_source(), f"live_view = LiveResultsWriter({str(live_file)!r}, {names!r}, {self.simulation['solver']!r}, {side!r}, {edges!r}, {self.raw.get('simulation', {}).get('center_on_lattice', False)!r})"]
        parts.append(self._genRun())
        if json_output_file:
            parts.append(self._genJsonOutput(json_output_file))
        else:
            parts.append(self._genPlot())
        return "\n".join(parts)

    def _genHeader(self):
        return '"""\nE-Cell4 simulation - auto-generated\nUnits: micrometers, seconds, molecules; D in um^2/s.\nOrdinary frames may include RNG state; exact checkpoints also preserve native events.\n"""\n'

    def _genImports(self):
        s = self.simulation["solver"]
        isSpatial = s in ("spatiocyte", "meso", "bd", "egfrd")
        lines = [
            "from ecell4.prelude import *",
            f"from ecell4_base import {s}",
            "from ecell4_base.core import *",
            "import matplotlib.pyplot as plt",
            "import numpy as np",
        ]
        if isSpatial:
            lines.append("from mpl_toolkits.mplot3d import Axes3D")
        lines.append("")
        return "\n".join(lines)

    def _genModel(self):
        lines = ["\n# --- Model ---", "model = NetworkModel()\n"]
        isSpatial = self.simulation["solver"] in ("spatiocyte", "meso", "bd", "egfrd")
        r = self._getVoxelRadius() if self.simulation["solver"] == "spatiocyte" else self._smallestRadius()
        surface_structures = self._getSurfaceStructures() if isSpatial else set()

        if isSpatial:
            for s in self.structures:
                if not s.get("parentName") or s["separate"]:
                    parent = self._getEffectiveLocation(s.get("parentName")) or ""
                    dimension = 2 if s["type"] in SURFACE_TYPES else 3
                    lines.append(f'model.add_species_attribute(Species("{s["name"]}", {r}, {r}, "{parent}", {dimension}))')
                    if s["name"] in surface_structures and dimension == 3:
                        lines.append(f'model.add_species_attribute(Species("{s["name"]}_surface", {r}, {r}, "{s["name"]}", 2))')
            if len(self.structures) > 0:
                lines.append("")

        for sp in self.species:
            spR = sp["radius"] if sp["radius"] is not None else 0.005
            spD = sp["D"] if sp["D"] is not None else 1.0
            dim = sp.get("dimension", 3)

            locations = set()
            if sp.get("location"):
                loc = self._getEffectiveLocation(sp["location"])
                if loc:
                    locations.add(loc)

            for ic in self.initialConditions:
                if ic["speciesId"] == sp["id"] and ic.get("location"):
                    loc = self._getEffectiveLocation(ic["location"])
                    if loc:
                        locations.add(loc)

            if len(locations) > 0:
                for loc in locations:
                    actual_loc = self._poolLocation(loc, dim)
                    lines.append(f'model.add_species_attribute(Species("{sp["name"]}", {spR}, {spD}, "{actual_loc}", {dim}))')
            else:
                lines.append(f'model.add_species_attribute(Species("{sp["name"]}", {spR}, {spD}, "", {dim}))')
        lines.append("")

        for rxn in self.reactions:
            rNames = [self._speciesName(id) for id in rxn["reactants"]]
            pNames = [self._speciesName(id) for id in rxn["products"]]
            nr = len(rNames)
            np_len = len(pNames)

            if nr == 2 and np_len == 1:
                lines.append(f'model.add_reaction_rule(create_binding_reaction_rule(Species("{rNames[0]}"), Species("{rNames[1]}"), Species("{pNames[0]}"), {rxn["k"]}))')
            elif nr == 1 and np_len == 2:
                rDim = self._getSpeciesDimension(rxn["reactants"][0])
                p1Dim = self._getSpeciesDimension(rxn["products"][0])
                p2Dim = self._getSpeciesDimension(rxn["products"][1])

                if isSpatial and rDim == 2 and p1Dim == 3 and p2Dim == 3:
                    intermediate = f"__{pNames[1]}_surface_desorb"
                    r_loc = self._getEffectiveLocation(self._getSpeciesLocation(rxn["reactants"][0]))
                    surf_loc = self._poolLocation(r_loc, 2) if r_loc else "Cell_surface"
                    lines.append(f'model.add_species_attribute(Species("{intermediate}", {r}, 0.01, "{surf_loc}", 2))')
                    lines.append(f'model.add_reaction_rule(create_unbinding_reaction_rule(Species("{rNames[0]}"), Species("{pNames[0]}"), Species("{intermediate}"), {rxn["k"]}))')
                    lines.append(f'model.add_reaction_rule(ReactionRule([Species("{intermediate}")], [Species("{pNames[1]}")], 10.0))')
                else:
                    lines.append(f'model.add_reaction_rule(create_unbinding_reaction_rule(Species("{rNames[0]}"), Species("{pNames[0]}"), Species("{pNames[1]}"), {rxn["k"]}))')
            elif nr == 1 and np_len == 0:
                lines.append(f'model.add_reaction_rule(create_degradation_reaction_rule(Species("{rNames[0]}"), {rxn["k"]}))')
            elif nr == 0 and np_len == 1:
                lines.append(f'model.add_reaction_rule(create_synthesis_reaction_rule(Species("{pNames[0]}"), {rxn["k"]}))')
            else:
                rList = ", ".join([f'Species("{n}")' for n in rNames])
                pList = ", ".join([f'Species("{n}")' for n in pNames])
                lines.append(f'model.add_reaction_rule(ReactionRule([{rList}], [{pList}], {rxn["k"]}))')

            if rxn["reversible"] and rxn["kr"] > 0:
                if nr == 2 and np_len == 1:
                    lines.append(f'model.add_reaction_rule(create_unbinding_reaction_rule(Species("{pNames[0]}"), Species("{rNames[0]}"), Species("{rNames[1]}"), {rxn["kr"]}))')
                elif nr == 1 and np_len == 2:
                    lines.append(f'model.add_reaction_rule(create_binding_reaction_rule(Species("{pNames[0]}"), Species("{pNames[1]}"), Species("{rNames[0]}"), {rxn["kr"]}))')
                else:
                    rList = ", ".join([f'Species("{n}")' for n in rNames])
                    pList = ", ".join([f'Species("{n}")' for n in pNames])
                    lines.append(f'model.add_reaction_rule(ReactionRule([{pList}], [{rList}], {rxn["kr"]}))')
            lines.append("")

        return "\n".join(lines)

    def _genWorld(self):
        sim = self.simulation
        solver = sim["solver"]
        lines = ["\n# --- World ---"]
        edge = sim.get("edgeLengths")
        vr = self._getVoxelRadius() if solver == "spatiocyte" else None
        vr_str = f', {vr}' if vr is not None else ''

        if edge:
            lines.append(f'world = {solver}.World(Real3({edge[0]}, {edge[1]}, {edge[2]}){vr_str})')
        else:
            side = round(math.pow(sim.get("volume", 1.0), 1.0/3.0), 6)
            lines.append(f'world = {solver}.World(Real3({side}, {side}, {side}){vr_str})')
        
        lines.append("world.bind_to(model)")
        if solver == "spatiocyte" and sim["surfaceCaptureDistance"] is not None:
            lines.append(f'world.set_surface_capture_distance({sim["surfaceCaptureDistance"]!r})')
        if sim.get("randomSeed") is not None and solver != "ode":
            lines.append(f'world.rng().seed({sim["randomSeed"]})')
        lines.append("")
        return "\n".join(lines)

    def _genStructures(self):
        if self.simulation["solver"] in ("ode", "gillespie") or len(self.structures) == 0:
            return ""
        lines = ["\n# --- Structures ---"]
        edge = self.simulation.get("edgeLengths") or [self.simulation["volume"] ** (1 / 3)] * 3
        centered = self.raw.get("simulation", {}).get("center_on_lattice", False)
        lines += [f"structure_shift = [(float(world.edge_lengths()[k]) - {edge!r}[k]) / 2 for k in range(3)]" if centered else "structure_shift = [0, 0, 0]",
                  "def world_point(point): return Real3(*[point[k] + structure_shift[k] for k in range(3)])"]
        r = self._getVoxelRadius() if self.simulation["solver"] == "spatiocyte" else self._smallestRadius()
        surface_structures = self._getSurfaceStructures()

        shapes = {}
        region_shapes = {}
        children = {s["parentName"] for s in self.structures if s["parentName"] and not s["separate"]}
        for s in self.structures:
            if s["name"] in children or s["type"] in SURFACE_TYPES:
                continue
            v = f'struct_{re.sub(r"[^a-zA-Z0-9]", "_", s["name"])}'
            c = s["center"]

            if s["type"] == "Sphere":
                lines.append(f'{v} = Sphere(world_point({c!r}), {s["radius"]})')
            elif s["type"] == "FilamentPath":
                lines.append(f'{v} = FilamentPathGeometry(world_point({c!r}), {s["thickness"]}, {s["segments"]!r}, {s["rotation"]!r})')
            elif s["type"] in FILAMENT_TYPES:
                lines.append(f'{v} = CurvedFilamentGeometry(world_point({c!r}), {s["length"]}, {s["thickness"]}, {s["curvature"]}, {s["rotation"]!r})')
            elif s["type"] == "Rod":
                center = f'world_point({c!r})'
                if "rotation" in s:
                    rows = ", ".join(f"Real3({x}, {y}, {z})" for x, y, z in s["rotation"])
                    lines.append(f'{v} = AffineTransformation(Rod({s["length"]}, {s["radius"]}), {rows}, {center})')
                else:
                    lines.append(f'{v} = Rod({s["length"]}, {s["radius"]}, {center})')
            elif s["type"] == "Box":
                half = [value / 2 for value in s["size"]]
                box = f"AABB(Real3({-half[0]}, {-half[1]}, {-half[2]}), Real3({half[0]}, {half[1]}, {half[2]}))"
                matrix = s.get("rotation", [[1,0,0],[0,1,0],[0,0,1]])
                rows = ", ".join(f"Real3({x}, {y}, {z})" for x, y, z in matrix)
                lines.append(f'{v} = AffineTransformation({box}, {rows}, world_point({c!r}))')
            elif s["type"] == "SphericalSurface":
                lines.append(f'{v} = SphericalSurface(world_point({c!r}), {s["radius"]})')
            elif s["type"] in ("Cylinder", "CylindricalSurface"):
                ax = s.get("axis", [0, 0, 1])
                lines.append(f'{v} = {s["type"]}(world_point({c!r}), {s["radius"]}, Real3({ax[0]}, {ax[1]}, {ax[2]}), {s["halfHeight"]})')
            
            shapes[s["name"]] = v

        # Build subgroup unions bottom-up, excluding independent descendants.
        for s in reversed(self.structures):
            name = s["name"]
            members = [shapes[child["name"]] for child in self.structures
                       if child["parentName"] == name and not child["separate"]]
            if members:
                current = members[0]
                for i, member in enumerate(members[1:], 1):
                    combined = f"combined_{name}_{i}"
                    lines.append(f"{combined} = Union({current}, {member})")
                    current = combined
                shapes[name] = current
            if name in shapes:
                region_shapes[name] = shapes[name]

        # A child volume replaces sites of its physical parent. Place parents first.
        for s in self.structures:
            name = s["name"]
            if s["parentName"] and not s["separate"]:
                continue
            parent = self._getEffectiveLocation(s["parentName"]) or ""
            if s["type"] in SURFACE_TYPES:
                lines.append(f"add_triangle_surface(world, {name!r}, {parent!r}, [[list(world_point(p)) for p in face] for face in {s['triangles']!r}], {r})")
                continue
            current = shapes[name]
            if s["type"] in FILAMENT_TYPES:
                lines.append(f'{current}.add_to_world(world, {name!r}, {parent!r}, {r})')
                continue
            lines.append(f'world.add_structure(Species("{name}", {r}, {r}, "{parent}", 3), {current})')
            if name in surface_structures:
                lines.append(f'world.add_structure(Species("{name}_surface", {r}, {r}, "{name}", 2), {current}.surface())')
        if any(ic.get("location") != self._getEffectiveLocation(ic.get("location")) for ic in self.initialConditions):
            lines.append("initial_shapes = {" + ", ".join(f"{n!r}: {v}" for n, v in region_shapes.items()) + "}")
        return "\n".join(lines)

    def _genInitialConditions(self):
        lines = ["\n# --- Initial conditions ---"]
        surface_structures = self._getSurfaceStructures()
        frame = self.raw.get("initial_state")
        if frame:
            if self.simulation["solver"] == "spatiocyte":
                lines.append(f"initial_positions = {frame['positions']!r}")
                for sp in self.species:
                    lines.append(f"for point in initial_positions[{sp['id']!r}]:")
                    lines.append(f"    if world.new_particle(Species({sp['name']!r}), Real3(*point)) is None:")
                    lines.append("        raise ValueError('Cannot place frame particle: occupied voxel or incompatible location')")
            else:
                for sp in self.species:
                    value = frame['counts'][sp['id']]
                    method = 'set_value' if self.simulation['solver'] == 'ode' else 'add_molecules'
                    value = float(value) if method == 'set_value' else int(value)
                    lines.append(f"world.{method}(Species({sp['name']!r}), {value!r})")
            return "\n".join(lines)
        if self.simulation["solver"] == "ode":
            for ic in self.initialConditions:
                name = self._speciesName(ic['speciesId'])
                lines.append(f"world.set_value(Species({name!r}), world.get_value(Species({name!r})) + {ic['amount']})")
            return "\n".join(lines)

        for ic in self.initialConditions:
            name = self._speciesName(ic["speciesId"])
            loc = self._safeName(ic.get("location"))
            if not loc:
                for sp in self.species:
                    if sp["id"] == ic["speciesId"]:
                        loc = sp.get("location")
                        break
            effective_loc = self._getEffectiveLocation(loc)
            spDim = self._getSpeciesDimension(ic["speciesId"])
            
            if effective_loc and self.simulation["solver"] == "spatiocyte":
                spR = self._getSpeciesRadius(ic["speciesId"])
                spD = self._getSpeciesD(ic["speciesId"])
                actual_loc = self._poolLocation(effective_loc, spDim)
                if loc and loc != effective_loc:
                    lines.append(f'place_in_shape(world, Species({name!r}), {actual_loc!r}, initial_shapes[{loc!r}], {int(ic["amount"])}, {spDim == 2})')
                else:
                    lines.append(f'if not world.add_molecules(Species("{name}", {spR}, {spD}, "{actual_loc}", {spDim}), {int(ic["amount"])}):')
                    lines.append(f'    raise ValueError("Insufficient available sites for {name} in {actual_loc}")')
            else:
                lines.append(f'world.add_molecules(Species("{name}"), {int(ic["amount"])})')

        lines.append("")
        return "\n".join(lines)

    def _genSimulator(self, *, variable_origin=False):
        solver = self.simulation["solver"]
        lines = ["\n# --- Simulator ---"]
        # Resident clocks and event counters start locally at zero. Only
        # observations and progress carry the absolute source frame time.
        origin = 0.0 if self.resident else self.simulation["startTime"]
        lines.append("world.set_t(origin)" if variable_origin else f"world.set_t({origin!r})")
        lines.append(f'sim = {solver}.Simulator(world, model)')
        lines.append("sim.initialize()\n")
        return "\n".join(lines)

    def _genObservers(self):
        lines = ["\n# --- Observers ---", "observers = []"]
        for i, obs in enumerate(self.observers):
            if obs["type"] == "FixedIntervalNumberObserver":
                targets = [sp["id"] for sp in self.species]
                names = ", ".join([f'"{self._speciesName(t)}"' for t in targets])
                lines.append(f'obs_{i} = FixedIntervalNumberObserver({obs["interval"]}, [{names}])')
                lines.append(f'observers.append(obs_{i})')
            elif obs["type"] == "FixedIntervalTrajectoryObserver":
                lines.append(f'obs_{i} = FixedIntervalTrajectoryObserver({obs["interval"]})')
                lines.append(f'observers.append(obs_{i})')
            elif obs["type"] == "FixedIntervalHDF5Observer":
                pat = obs.get("filenamePattern") or "snapshot%02d.h5"
                lines.append(f'obs_{i} = FixedIntervalHDF5Observer({obs["interval"]}, {pat!r})')
                lines.append(f'observers.append(obs_{i})')
        lines.append("")
        return "\n".join(lines)

    def _genRun(self):
        if self.simulation["checkpointsEnabled"]:
            return self._genCheckpointRun()
        cfg = self.simulation
        spatial = cfg["solver"] == "spatiocyte"
        save_rng = cfg["saveRandomState"]
        frame = self.raw.get("initial_state") or {}
        restore_rng = frame.get("random_state") if frame.get("restore_random_state", True) else None
        repeats = cfg["repeatCount"]
        schedule_cfg = self.raw.get("simulation") or self.raw.get("config") or {}
        _, snapshot_stride, steps = snapshot_schedule(schedule_cfg)
        # Each repeat restores the same state and absolute frame time before scheduling events.
        auto_frame = bool(self.resident and frame and self.executor == "auto")
        setup = "\n".join([self._genWorld(), self._genStructures(), self._genInitialConditions(),
                            self._genSimulator(variable_origin=auto_frame), self._genObservers()])
        if cfg.get("randomSeed") is not None:
            setup = setup.replace(f".seed({cfg['randomSeed']})", f".seed(({cfg['randomSeed']} + run_i) % (2**31))")
        lines = ["\n# --- Independent runs and real progress ---", "import json, os, time", sampling_source(), f"sampling_config = {schedule_cfg!r}"]
        if save_rng or restore_rng:
            lines += [rng_script_source(), f"rng_store = RandomStateStore(directory={getattr(self, 'rng_directory', None)!r})"]
        if self.resident:
            root = Path(__file__).resolve().parents[1] / "engine/backends"
            folders = ([sys._MEIPASS] if hasattr(sys, "_MEIPASS") else
                       [str(root / name) for name in ("resident", "cuda/resident")])
            lines += ["import sys", f"sys.path[:0] = {folders!r}", "from resident_web import select_execution",
                      "execution_runs = []"]
        lines += ["def initialize_run(run_i, origin=0.0):" if auto_frame else "def initialize_run(run_i):"]
        lines += ["    " + line for line in setup.splitlines()]
        if restore_rng:
            lines += [f"    rng_store.restore(world.rng(), {restore_rng!r})"]
        number_index = next(i for i, o in enumerate(self.observers) if o['type'] == 'FixedIntervalNumberObserver')
        lines += [f"    return world, sim, observers, obs_{number_index}",
                  f"progress_file = {getattr(self, 'progress_file', None)!r}",
                  "def report_progress(run_i, simulated_time, stage):",
                  "    if progress_file is None: return",
                  f"    fraction = (run_i + simulated_time / {cfg['duration']}) / {repeats}",
                  f"    data = dict(fraction=min(1.0, fraction), run=run_i + 1, repeat_count={repeats}, simulated_time=simulated_time, duration={cfg['duration']}, stage=stage)",
                  f"    data.update(start_time={cfg['startTime']!r}, end_time={cfg['startTime'] + cfg['duration']!r}, current_time={cfg['startTime']!r} + simulated_time)",
                  "    with open(progress_file + '.tmp', 'w', encoding='utf-8') as output:",
                  "        json.dump(data, output, allow_nan=False)",
                  "    try: os.replace(progress_file + '.tmp', progress_file)",
                  "    except PermissionError: pass  # A Windows reader may briefly hold the file.",
                  "all_results = []", "positions_history = []", "history_times = []", "rng_frames = []",
                  f"for run_i in range({repeats}):",
                  "    report_progress(run_i, 0.0, 'initializing')",
                  "    world, sim, observers, number_observer = initialize_run(run_i)",
                  "    report_progress(run_i, 0.0, 'simulating')"]
        if self.resident:
            names = [sp["name"] for sp in self.species]
            interval = self.observers[number_index]["interval"]
            frame_time = cfg["startTime"] if frame else None
            previous = frame.get("source_executor") if auto_frame else None
            lines += [f"    world, sim, number_observer, info = select_execution({self.executor!r}, ({cfg['randomSeed']} + run_i) % (2**31), model, world, sim, number_observer, {names!r}, {interval!r}, frame_time={frame_time!r}, source_executor={previous!r})",
                      "    execution_runs.append(info)"]
            if auto_frame:
                # If preparation rejected the resident model, create the
                # native event queue at the frame's absolute time before any
                # sample is taken. Never advance it through the old segment.
                lines += ["    if info['actual'] == 'native':",
                          f"        world, sim, observers, number_observer = initialize_run(run_i, {frame_time!r})"]
        if save_rng:
            names = ", ".join(repr(sp["name"]) for sp in self.species)
            lines += ["    def capture_rng_frame():",
                      f"        return dict(time=float(sim.t()), counts=[world.num_molecules(Species(name)) for name in [{names}]], state=rng_store.capture(world.rng()))",
                      "    if run_i == 0:" if spatial else "    if True:",
                      "        rng_frames.append([capture_rng_frame()])"]
        if spatial:
            lines += ["    def capture_snapshot():"]
            if self.resident:
                lines += ["        if info['actual'] != 'native': return sim.snapshot_positions()"]
            lines += ["        return {"]
            for sp in self.species:
                lines.append(f"            {sp['name']!r}: [list(p[1].position()) for p in world.list_particles(Species({sp['name']!r}))],")
            lines += ["        }", "    if run_i == 0:", "        positions_history.append(capture_snapshot())", "        history_times.append(float(sim.t()))"]
        if self.live_file:
            lines.append("    live_view.publish(run_i, sim.t(), world, positions_history, history_times)")
        origin = 0.0 if self.resident else cfg["startTime"]
        lines += [f"    for step_i in range({steps}):",
                  f"        target = sampling_time(sampling_config, step_i + 1, {origin!r})"]
        if self.resident:
            lines += ["        if info['actual'] != 'native':",
                      f"            if (step_i + 1) % {snapshot_stride}: continue",
                      "            sim.advance_to(target)",
                      f"        else: sim.run(max(0.0, target + {cfg['startTime']!r} - sim.t()), observers)"]
        else:
            lines += ["        sim.run(max(0.0, target - sim.t()), observers)"]
        if spatial:
            lines += [f"        if run_i == 0 and (step_i + 1) % {snapshot_stride} == 0:", "            positions_history.append(capture_snapshot())", "            history_times.append(float(sim.t()))"]
        if save_rng:
            condition = f"run_i == 0 and (step_i + 1) % {snapshot_stride} == 0" if spatial else "True"
            lines += [f"        if {condition}:", "            rng_frames[-1].append(capture_rng_frame())"]
        if self.live_file:
            lines.append("        live_view.publish(run_i, sim.t(), world, positions_history, history_times)")
        lines += [f"        report_progress(run_i, max(0.0, float(sim.t()) - {cfg['startTime']!r}), 'simulating')",
                  "    all_results.append(np.array(number_observer.data()))"]
        if self.resident:
            lines += ["    if info['actual'] != 'native': sim.finish()"]
        lines += [f"report_progress({repeats - 1}, {cfg['duration']}, 'finalizing')", ""]
        if save_rng or restore_rng:
            lines += ["rng_store.close()"]
        return "\n".join(lines)

    def _genCheckpointRun(self):
        stochastic = self.simulation["solver"] != "ode" and not self.resident
        lines = ["\n# --- Durable recovery checkpoints ---"]
        if stochastic:
            lines += [rng_script_source(), f"rng_store = RandomStateStore(directory={self.rng_directory!r})"]
        else:
            lines += ["rng_store = None"]
        lines += [checkpoint_script_source()]
        if self.resident:
            root = Path(__file__).resolve().parents[1] / "engine/backends"
            folders = ([sys._MEIPASS] if hasattr(sys, "_MEIPASS") else
                       [str(root / name) for name in ("resident", "cuda/resident")])
            lines += ["import sys", f"sys.path[:0] = {folders!r}", "from resident_web import select_execution",
                      "execution_runs = []"]

        def initialize_function(parser, name):
            setup = "\n".join([parser._genWorld(), parser._genStructures(), parser._genInitialConditions(),
                               parser._genSimulator(), parser._genObservers()])
            seed = parser.simulation.get("randomSeed")
            if seed is not None:
                setup = setup.replace(f".seed({seed})", f".seed(({seed} + run_i) % (2**31))")
            result = [f"def {name}(run_i):", *["    " + line for line in setup.splitlines()]]
            frame = parser.raw.get("initial_state") or {}
            if frame.get("random_state") and frame.get("restore_random_state", True):
                result.append(f"    rng_store.restore(world.rng(), {frame['random_state']!r})")
            index = next(i for i, o in enumerate(parser.observers) if o["type"] == "FixedIntervalNumberObserver")
            if self.resident:
                names = [s["name"] for s in parser.species]
                interval = parser.observers[index]["interval"]
                origin = parser.simulation["startTime"] if frame else None
                result += [f"    run, _, _, _ = select_execution('cuda', ({seed} + run_i) % (2**31), model, world, sim, obs_{index}, {names!r}, {interval!r}, frame_time={origin!r})",
                           "    return run, run, [], run"]
            else:
                result.append(f"    return world, sim, observers, obs_{index}")
            return result

        lines += initialize_function(self, "initialize_run")
        if self.resume_checkpoint and not self.resident:
            config = copy.deepcopy(self.raw)
            config["initial_state"] = self.resume_checkpoint["frame"]
            lines += initialize_function(ECell4Parser(config), "restore_run")
        else:
            lines += ["restore_run = None"]
        request = copy.deepcopy(self.raw)
        request.setdefault("simulation", copy.deepcopy(request.get("config", {})))
        request["simulation"].setdefault("duration", self.simulation["duration"])
        request["simulation"].setdefault("solver", self.simulation["solver"])
        request["simulation"].setdefault("checkpoint_interval", 60)
        request["simulation"].setdefault("checkpoint_clock", "wall")
        if not self.resident and request["simulation"].get("spatiocyte_executor") == "cuda":
            # Standalone Python exports run through the native API.
            request["simulation"]["spatiocyte_executor"] = "native"
        lines += [f"checkpoint_request = {request!r}"]
        if self.resident and self.resume_checkpoint:
            # Read the locked, validated generation as JSON. Embedding a long
            # spatial history in Python source builds a huge syntax tree.
            number = self.resume_checkpoint["sequence"]
            path = Path(self.checkpoint_directory) / f"checkpoint-{number:012d}.json"
            lines += [f"document = read_checkpoint_file(Path({str(path)!r}))",
                      "checkpoint_resume = document['payload']",
                      "cuda_history = document.get('cuda_history')",
                      f"if checkpoint_resume['sequence'] != {number!r}: raise ValueError('Checkpoint generation changed')"]
            if self.checkpoint_digest:
                lines += [f"if document['sha256'] != {self.checkpoint_digest!r}: raise ValueError('Checkpoint changed during recovery')"]
            lines += ["del document"]
        else:
            lines += [f"checkpoint_resume = {self.resume_checkpoint!r}"]
        extra = ", cuda_runs=execution_runs" if self.resident else ""
        if self.resident and self.resume_checkpoint:
            extra += ", cuda_history=cuda_history"
        lines += [
                  "world, sim, all_results, positions_history, history_times, rng_frames, checkpoint_status = run_checkpointed(",
                  "    checkpoint_request, initialize_run, restore_run, rng_store,",
                  f"    {self.checkpoint_directory!r}, checkpoint_resume, {self.progress_file!r}{', live_view' if self.live_file else ''}{extra})"]
        if stochastic:
            lines += ["rng_store.close()"]
        return "\n".join(lines)

    def _genPlot(self):
        numObsIdx = -1
        for i, o in enumerate(self.observers):
            if o["type"] == "FixedIntervalNumberObserver":
                numObsIdx = i
                break
        
        if numObsIdx == -1:
            return '\nprint("No NumberObserver, skipping plot")\n'

        names = [sp["name"] for sp in self.species]
        repeat = self.simulation.get("repeatCount", 1)
        isSpatial = self.simulation["solver"] in ("spatiocyte", "meso", "bd", "egfrd")
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

        lines = ["\n# --- Plots ---"]
        lines.append(f'colors = {json.dumps(colors)}')
        names_str = ", ".join([f'"{n}"' for n in names])
        lines.append(f'species_names = [{names_str}]\n')

        lines.append("# --- 1. Time series ---")
        if repeat > 1:
            lines.append("mean_data = np.mean(all_results, axis=0)")
            lines.append("fig, ax = plt.subplots(figsize=(10, 5))")
            for i, name in enumerate(names):
                lines.append(f'ax.plot(mean_data[:, 0], mean_data[:, {i + 1}], label="{name}", color=colors[{i}], linewidth=2)')
            lines.append(f'ax.set_title("Time series — mean of {repeat} runs")')
        else:
            lines.append('data = all_results[0]')
            lines.append("fig, ax = plt.subplots(figsize=(10, 5))")
            for i, name in enumerate(names):
                lines.append(f'ax.plot(data[:, 0], data[:, {i + 1}], label="{name}", color=colors[{i}], linewidth=2)')
            lines.append('ax.set_title("Time series")')
        
        lines.append('ax.set_xlabel("Time")')
        lines.append('ax.set_ylabel("Molecules")')
        lines.append("ax.legend()")
        lines.append("ax.grid(True, alpha=0.3)")
        lines.append("plt.tight_layout()")
        lines.append("plt.show()\n")

        if repeat > 1:
            lines.append("# --- 2. All runs overlay ---")
            lines.append("fig, ax = plt.subplots(figsize=(10, 5))")
            lines.append("for i, run_data in enumerate(all_results):")
            for i, name in enumerate(names):
                label_str = f', label="{name}"' if i == 0 else ""
                lines.append(f'    ax.plot(run_data[:, 0], run_data[:, {i + 1}], color=colors[{i}], alpha=0.3, linewidth=1{label_str})')
            lines.append("# Add mean as thick line")
            for i, name in enumerate(names):
                lines.append(f'ax.plot(mean_data[:, 0], mean_data[:, {i + 1}], color=colors[{i}], linewidth=3, linestyle="--", label="{name} (mean)")')
            lines.append(f'ax.set_title("All {repeat} runs + mean")')
            lines.append('ax.set_xlabel("Time")')
            lines.append('ax.set_ylabel("Molecules")')
            lines.append("ax.legend()")
            lines.append("ax.grid(True, alpha=0.3)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

            lines.append("# --- 3. Histogram of final values ---")
            lines.append(f'fig, axes = plt.subplots(1, {len(names)}, figsize=({len(names) * 4}, 4))')
            if len(names) == 1:
                lines.append("axes = [axes]")
            for i, name in enumerate(names):
                lines.append(f'finals_{i} = [r[-1, {i + 1}] for r in all_results]')
                lines.append(f'axes[{i}].hist(finals_{i}, bins=15, color=colors[{i}], alpha=0.7, edgecolor="black")')
                lines.append(f'axes[{i}].set_title("Final {name}")')
                lines.append(f'axes[{i}].set_xlabel("Molecules")')
                lines.append(f'axes[{i}].axvline(np.mean(finals_{i}), color="red", linestyle="--", label=f"mean={{np.mean(finals_{i}):.1f}}")')
                lines.append(f'axes[{i}].legend(fontsize=8)')
            lines.append('plt.suptitle("Distribution of final molecule counts")')
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

        if isSpatial:
            lines.append("initial_positions = positions_history[0]")
            lines.append("final_positions = positions_history[-1]")
            lines.append("# --- 4. 3D positions: initial ---")
            lines.append("fig = plt.figure(figsize=(14, 6))")
            lines.append("ax1 = fig.add_subplot(121, projection='3d')")
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    pts = initial_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, zs = zip(*pts)")
            lines.append("        ax1.scatter(xs, ys, zs, c=colors[i], s=5, alpha=0.5, label=f'{sp_name} ({len(pts)})')")
            lines.append('ax1.set_title("Initial positions (3D)")')
            lines.append('ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")')
            lines.append("ax1.legend(fontsize=8)\n")

            lines.append("ax2 = fig.add_subplot(122, projection='3d')")
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    pts = final_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, zs = zip(*pts)")
            lines.append("        ax2.scatter(xs, ys, zs, c=colors[i], s=5, alpha=0.5, label=f'{sp_name} ({len(pts)})')")
            lines.append('ax2.set_title("Final positions (3D)")')
            lines.append('ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")')
            lines.append("ax2.legend(fontsize=8)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

            lines.append("# --- 5. 2D projections: initial ---")
            lines.append("fig, (ax_xy, ax_xz, ax_yz) = plt.subplots(1, 3, figsize=(15, 5))")
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    pts = initial_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, zs = zip(*pts)")
            lines.append("        ax_xy.scatter(xs, ys, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append("        ax_xz.scatter(xs, zs, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append("        ax_yz.scatter(ys, zs, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append('ax_xy.set_title("X-Y (initial)"); ax_xy.set_xlabel("X"); ax_xy.set_ylabel("Y"); ax_xy.set_aspect("equal"); ax_xy.legend(fontsize=8)')
            lines.append('ax_xz.set_title("X-Z (initial)"); ax_xz.set_xlabel("X"); ax_xz.set_ylabel("Z"); ax_xz.set_aspect("equal"); ax_xz.legend(fontsize=8)')
            lines.append('ax_yz.set_title("Y-Z (initial)"); ax_yz.set_xlabel("Y"); ax_yz.set_ylabel("Z"); ax_yz.set_aspect("equal"); ax_yz.legend(fontsize=8)')
            lines.append('plt.suptitle("2D projections — initial")')
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

            lines.append("# --- 6. 2D projections: final ---")
            lines.append("fig, (ax_xy, ax_xz, ax_yz) = plt.subplots(1, 3, figsize=(15, 5))")
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    pts = final_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, zs = zip(*pts)")
            lines.append("        ax_xy.scatter(xs, ys, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append("        ax_xz.scatter(xs, zs, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append("        ax_yz.scatter(ys, zs, c=colors[i], s=3, alpha=0.4, label=sp_name)")
            lines.append('ax_xy.set_title("X-Y (final)"); ax_xy.set_xlabel("X"); ax_xy.set_ylabel("Y"); ax_xy.set_aspect("equal"); ax_xy.legend(fontsize=8)')
            lines.append('ax_xz.set_title("X-Z (final)"); ax_xz.set_xlabel("X"); ax_xz.set_ylabel("Z"); ax_xz.set_aspect("equal"); ax_xz.legend(fontsize=8)')
            lines.append('ax_yz.set_title("Y-Z (final)"); ax_yz.set_xlabel("Y"); ax_yz.set_ylabel("Z"); ax_yz.set_aspect("equal"); ax_yz.legend(fontsize=8)')
            lines.append('plt.suptitle("2D projections — final")')
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

            lines.append("# --- 7. Initial vs Final comparison (X-Y) ---")
            lines.append("fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))")
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    pts = initial_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, _ = zip(*pts)")
            lines.append("        ax1.scatter(xs, ys, c=colors[i], s=5, alpha=0.4, label=f'{sp_name} ({len(pts)})')")
            lines.append("    pts = final_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, _ = zip(*pts)")
            lines.append("        ax2.scatter(xs, ys, c=colors[i], s=5, alpha=0.4, label=f'{sp_name} ({len(pts)})')")
            lines.append('ax1.set_title("Initial (X-Y)"); ax1.set_aspect("equal"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.2)')
            lines.append('ax2.set_title("Final (X-Y)"); ax2.set_aspect("equal"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.2)')
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

            lines.append("# --- 8. Per-species: time series + final 3D ---")
            lines.append(f'fig = plt.figure(figsize=({len(names) * 5}, 8))')
            lines.append(f'n_sp = len(species_names)')
            lines.append("for i, sp_name in enumerate(species_names):")
            lines.append("    # Top: time series for this species")
            lines.append("    ax_t = fig.add_subplot(2, n_sp, i + 1)")
            if repeat > 1:
                lines.append("    ax_t.plot(mean_data[:, 0], mean_data[:, i + 1], color=colors[i], linewidth=2)")
            else:
                lines.append("    ax_t.plot(data[:, 0], data[:, i + 1], color=colors[i], linewidth=2)")
            lines.append("    ax_t.set_title(f'{sp_name} over time')")
            lines.append("    ax_t.set_xlabel('Time'); ax_t.set_ylabel('Molecules'); ax_t.grid(True, alpha=0.3)")
            lines.append("    # Bottom: final 3D position")
            lines.append("    ax_3d = fig.add_subplot(2, n_sp, n_sp + i + 1, projection='3d')")
            lines.append("    pts = final_positions.get(sp_name, [])")
            lines.append("    if pts:")
            lines.append("        xs, ys, zs = zip(*pts)")
            lines.append("        ax_3d.scatter(xs, ys, zs, c=colors[i], s=8, alpha=0.5)")
            lines.append("    ax_3d.set_title(f'{sp_name} final ({len(pts)})')")
            lines.append("    ax_3d.set_xlabel('X'); ax_3d.set_ylabel('Y'); ax_3d.set_zlabel('Z')")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

        if len(names) >= 2 and repeat <= 1:
            lines.append("# --- 9. Phase portrait ---")
            n = len(names)
            pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    if len(pairs) < 6:
                        pairs.append((i, j))
            
            cols = min(len(pairs), 3)
            rows = math.ceil(len(pairs) / cols)
            lines.append(f'fig, axes = plt.subplots({rows}, {cols}, figsize=({cols * 5}, {rows * 4}))')
            if len(pairs) == 1:
                lines.append("axes = np.array([axes])")
            lines.append("axes = np.atleast_2d(axes)")
            
            for idx, (i, j) in enumerate(pairs):
                r = idx // cols
                c = idx % cols
                lines.append(f'axes[{r}, {c}].plot(data[:, {i + 1}], data[:, {j + 1}], color="gray", alpha=0.5, linewidth=0.5)')
                lines.append(f'axes[{r}, {c}].scatter(data[0, {i + 1}], data[0, {j + 1}], color="green", s=60, zorder=5, label="Start")')
                lines.append(f'axes[{r}, {c}].scatter(data[-1, {i + 1}], data[-1, {j + 1}], color="red", s=60, zorder=5, label="End")')
                lines.append(f'axes[{r}, {c}].set_xlabel("{names[i]}"); axes[{r}, {c}].set_ylabel("{names[j]}")')
                lines.append(f'axes[{r}, {c}].set_title("{names[i]} vs {names[j]}"); axes[{r}, {c}].legend(fontsize=8)')
            
            if len(pairs) < rows * cols:
                for idx in range(len(pairs), rows * cols):
                    r = idx // cols
                    c = idx % cols
                    lines.append(f'axes[{r}, {c}].set_visible(False)')
            
            lines.append('plt.suptitle("Phase portraits")')
            lines.append("plt.tight_layout()")
            lines.append("plt.show()\n")

        lines.append('print("All plots generated.")')
        return "\n".join(lines)

    def _genJsonOutput(self, json_file):
        lines = ["\n# --- JSON Output ---", "import json", "out_dict = {}"]
        
        sim = self.simulation
        isSpatial = sim["solver"] in ("spatiocyte", "meso", "bd", "egfrd")
        
        source_ic = (self.raw.get("initial_state") or {}).get("initial_conditions", self.raw.get("initial_conditions", []))
        metadata = {"species": self.raw.get("species", []), "structure_sites": self.structureSites, "structures": self.raw.get("structures", []), "initial_conditions": source_ic,
                    "simulation": self.raw.get("simulation", {}), "units": UNITS}
        lines.append(f"out_dict['model'] = {metadata!r}")
        lines.append(f"out_dict['units'] = {UNITS!r}")
        lines.append(f"out_dict['voxel_radius'] = {self._getVoxelRadius()!r}")
        lines.append("out_dict['positions_run'] = 1")
        names_str = ", ".join([f'"{sp["name"]}"' for sp in self.species])
        lines.append(f'out_dict["species_names"] = [{names_str}]')
        if sim["solver"] == "spatiocyte":
            runs = "execution_runs" if self.resident else repr([dict(actual="native", reason=self.native_reason)])
            lines.append(f"out_dict['execution'] = dict(requested={self.executor!r}, runs={runs})")
        lines.append('out_dict["timeseries"] = [res.tolist() for res in all_results]')
        
        lines.append(f'out_dict["solver"] = "{sim["solver"]}"')
        lines.append(f'out_dict["duration"] = {sim["duration"]}')
        lines.append(f'out_dict["start_time"] = {sim["startTime"]!r}')
        lines.append(f'out_dict["end_time"] = {sim["startTime"] + sim["duration"]!r}')
        lines.append(f'out_dict["repeat_count"] = {sim.get("repeatCount", 1)}')
        lines.append('out_dict["rng_frames"] = rng_frames' if sim["saveRandomState"] else 'out_dict["rng_frames"] = None')
        restored = (bool((self.raw.get("initial_state") or {}).get("random_state")) and (self.raw.get("initial_state") or {}).get("restore_random_state", True)) or (bool(self.resume_checkpoint) and sim["solver"] != "ode")
        lines.append(f'out_dict["rng_state_restored"] = {restored!r}')
        lines.append('out_dict["rng_capture_seconds"] = round(rng_store.capture_seconds, 6)' if sim["saveRandomState"] else 'out_dict["rng_capture_seconds"] = 0.0')
        lines.append('out_dict["checkpoint"] = checkpoint_status' if sim["checkpointsEnabled"] else 'out_dict["checkpoint"] = None')
        lines.append(f'out_dict["resumed_from_checkpoint"] = {(self.resume_checkpoint or {}).get("job_id")!r}')
        
        if isSpatial:
            lines.append('out_dict["positions_history"] = positions_history')
            lines.append('out_dict["history_times"] = history_times')
        else:
            lines.append('out_dict["positions_history"] = None')
            lines.append('out_dict["history_times"] = None')
        
        edge = sim.get("edgeLengths")
        edge = edge or [sim.get("volume", 1.0) ** (1 / 3)] * 3
        centered = self.raw.get("simulation", {}).get("center_on_lattice", False)
        lines.append(f"out_dict['edge_lengths'] = list(world.edge_lengths()) if {isSpatial!r} and 'world' in globals() else {edge!r}")
        lines.append(f"out_dict['geometry_center'] = [v / 2 for v in out_dict['edge_lengths']]" if centered else f"out_dict['geometry_center'] = {[v / 2 for v in edge]!r}")
        lines.append("out_dict['world_size'] = max(out_dict['edge_lengths'])")
        lines.append("out_dict['site_occupancy'] = []")
        for site in self.structureSites:
            occupants = [sp['name'] for sp in self.species if sp['dimension'] == 2 and
                         self._poolLocation(self._getEffectiveLocation(sp.get('location')), 2) == site['name']]
            lines += [f"free_sites = int(world.num_molecules(Species({site['name']!r})))",
                      f"occupied_sites = sum(int(world.num_molecules(Species(name))) for name in {occupants!r})",
                      f"out_dict['site_occupancy'].append(dict(name={site['name']!r}, free=free_sites, occupied=occupied_sites, total=free_sites+occupied_sites))"]
        
        # Embed Python literals here; JSON null/true/false are not Python names.
        lines.append(f'out_dict["structures"] = {self.structures!r}')
        
        escaped_path = json_file.replace('\\', '/')
        lines.append(f'with open("{escaped_path}", "w", encoding="utf-8") as f:')
        lines.append('    json.dump(out_dict, f)')
        
        return "\n".join(lines)

    def _speciesName(self, id):
        for sp in self.species + self.structureSites:
            if sp["id"] == id:
                return sp["name"]
        return id

    def _getSpeciesRadius(self, id):
        for sp in self.species:
            if sp["id"] == id:
                return sp["radius"] if sp["radius"] is not None else 0.005
        return 0.005

    def _getSpeciesD(self, id):
        for sp in self.species:
            if sp["id"] == id:
                return sp["D"] if sp["D"] is not None else 1.0
        return 1.0

    def _getSpeciesDimension(self, id):
        for sp in self.species + self.structureSites:
            if sp["id"] == id:
                return sp.get("dimension", 3)
        return 3

    def _getSpeciesLocation(self, id):
        for sp in self.species + self.structureSites:
            if sp["id"] == id:
                return sp.get("location")
        return None

    def _getSurfaceStructures(self):
        surfaces = {s["name"] for s in self.structures if s["type"] in FILAMENT_TYPES}
        for sp in self.species + self.structureSites:
            if sp.get("dimension") == 2 and sp.get("location"):
                eff = self._getEffectiveLocation(sp["location"])
                if eff:
                    surfaces.add(eff)
        for ic in self.initialConditions:
            sp_dim = self._getSpeciesDimension(ic["speciesId"])
            if sp_dim == 2 and ic.get("location"):
                eff = self._getEffectiveLocation(ic["location"])
                if eff:
                    surfaces.add(eff)
        return surfaces

    def _getVoxelRadius(self):
        vr = self.simulation.get("voxelRadius") or self.simulation.get("voxel_radius")
        if vr is not None:
            return float(vr)
        return voxel_radius(self.raw)

    def _smallestRadius(self):
        return min((sp["radius"] for sp in self.species if sp["radius"]), default=0.005)

    def _poolLocation(self, location, dimension):
        surface = any(s["name"] == location and s["type"] in SURFACE_TYPES for s in self.structures)
        return f"{location}_surface" if dimension == 2 and not surface else location

    def _safeName(self, name):
        if not name:
            return None
        import re
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)

    def _getEffectiveLocation(self, loc):
        if not loc:
            return None
        for s in self.structures:
            if s["name"] == loc:
                if s.get("parentName") and not s["separate"]:
                    return self._getEffectiveLocation(s["parentName"])
                return loc
        return loc

    def _num(self, val):
        if val is None or val == "":
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    def _int(self, val):
        n = self._num(val)
        return int(round(n)) if n is not None else None
