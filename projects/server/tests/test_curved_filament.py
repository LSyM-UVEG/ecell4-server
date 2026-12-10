"""Continuous geometry, lattice membership and membrane connectivity."""
import sys
from pathlib import Path
import unittest
import numpy as np
from ecell4_base import core, spatiocyte

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_geometry import CURVED_SOURCE

NS = {"np": np, **{n: getattr(core, n) for n in ("Real3", "Sphere", "Species")}}
exec(CURVED_SOURCE, NS)
Geometry = NS["CurvedFilamentGeometry"]


def make_world():
    model = core.NetworkModel()
    for name in ("Cell", "Other", "Outside"):
        model.add_species_attribute(core.Species(name, .04,.04,"",3))
        model.add_species_attribute(core.Species(name+"_surface", .04,.04,name,2))
    world = spatiocyte.World(core.Real3(3,3,3), .04)
    world.bind_to(model)
    return world, model


def build(curvature=1.2, rotation=None):
    rotation = rotation or [[1,0,0],[0,1,0],[0,0,1]]
    world, model = make_world()
    shape = Geometry([1.5,1.3,1.5], 2.2, .5, curvature, rotation)
    shape.add_to_world(world, "Cell", "", .04)
    return world, shape, model


class CurvedFilamentTests(unittest.TestCase):
    def test_straight_matches_native_rod_sites_and_membrane_exactly(self):
        world, _, model = build(0)
        reference, reference_model = make_world()
        rod = core.Rod(1.7, .25, core.Real3(1.5,1.3,1.5))
        reference.add_structure(core.Species("Cell", .04,.04,"",3), rod)
        reference.add_structure(core.Species("Cell_surface", .04,.04,"Cell",2), rod.surface())
        for name in ("Cell", "Cell_surface"):
            sites = lambda w: {tuple(p.position()) for _,p in w.list_particles(core.Species(name))}
            self.assertEqual(sites(world), sites(reference), name)

    def test_rotated_and_signed_curves_are_continuous_without_internal_membranes(self):
        for curvature, rotation in [(1.2,None),(-1.2,None),(1.2,[[0,0,1],[1,0,0],[0,1,0]])]:
            with self.subTest(curvature=curvature, rotation=rotation):
                world, shape, model = build(curvature, rotation)
                for name in ("Cell", "Cell_surface"):
                    sites = {tuple(p.position()) for _,p in world.list_particles(core.Species(name))}
                    self.assertGreater(len(sites), 50)
                    for point in sites:
                        self.assertLessEqual(shape.is_inside(point), 1e-12)
                        neighbors = world.list_neighbors(world.get_voxel_nearby(core.Real3(*point)))
                        boundary = any(shape.is_inside(n.position()) > 0 for n in neighbors)
                        self.assertEqual(boundary, name.endswith("surface"))
                    pending = [next(iter(sites))]
                    visited = set(pending)
                    while pending:
                        point = pending.pop()
                        neighbors = world.list_neighbors(world.get_voxel_nearby(core.Real3(*point)))
                        for n in neighbors:
                            key = tuple(n.position())
                            if key in sites and key not in visited:
                                pending.append(key); visited.add(key)
                    self.assertEqual(len(visited), len(sites), name)

    def test_clipping_and_overlap_are_rejected(self):
        world, shape, model = build()
        with self.assertRaisesRegex(ValueError, "overlaps"):
            shape.add_to_world(world, "Other", "", .04)
        with self.assertRaisesRegex(ValueError, "enlarge WORLD"):
            Geometry([0,0,0],2.2,.5,1.2,np.eye(3)).add_to_world(world,"Outside","",.04)


if __name__ == '__main__':
    unittest.main()
