"""Joined analytic segments share one continuous volume and exterior membrane."""
import math
import unittest
import numpy as np
from test_curved_filament import NS, make_world
from spatial_geometry import PATH_SOURCE, validate_geometry
from ecell4_base import core

exec(PATH_SOURCE, NS)
Geometry = NS['FilamentPathGeometry']
frame = NS['filament_path_frame']

SEGMENTS = [dict(length=.35,curvature=0),dict(length=.6,curvature=2.5),
            dict(length=.6,curvature=-2.5),dict(length=.35,curvature=0)]


class FilamentPathTests(unittest.TestCase):
    def test_collinear_segments_match_native_rod_exactly(self):
        world, model = make_world()
        reference, ref_model = make_world()
        shape = Geometry([1.5,1.5,1.5],.5,[dict(length=.6,curvature=0),dict(length=1.1,curvature=0)],np.eye(3))
        shape.add_to_world(world,'Cell','',.04)
        rod = core.Rod(1.7,.25,core.Real3(1.5,1.5,1.5))
        reference.add_structure(core.Species('Cell',.04,.04,'',3),rod)
        reference.add_structure(core.Species('Cell_surface',.04,.04,'Cell',2),rod.surface())
        for name in ('Cell','Cell_surface'):
            sites = lambda w: {tuple(p.position()) for _,p in w.list_particles(core.Species(name))}
            self.assertEqual(sites(world),sites(reference))

    def test_s_volume_and_membrane_are_connected_without_internal_caps(self):
        for rotation in (np.eye(3), np.array([[0,0,1],[1,0,0],[0,1,0]])):
            world, model = make_world()
            shape = Geometry([1.5]*3,.5,SEGMENTS,rotation)
            shape.add_to_world(world,'Cell','',.04)
            offset,_ = frame(SEGMENTS,shape.span/2)
            for s in np.linspace(0,shape.span,80):
                point,_ = frame(SEGMENTS,s)
                self.assertAlmostEqual(shape.is_inside(rotation@(point-offset)+shape.center),-.25)
            for name in ('Cell','Cell_surface'):
                sites = {tuple(p.position()) for _,p in world.list_particles(core.Species(name))}
                self.assertGreater(len(sites),50)
                visited=set(); pending=[next(iter(sites))]
                while pending:
                    point=pending.pop()
                    if point in visited: continue
                    visited.add(point)
                    neighbors=world.list_neighbors(world.get_voxel_nearby(core.Real3(*point)))
                    outside=any(shape.is_inside(n.position())>0 for n in neighbors)
                    self.assertEqual(outside,name.endswith('surface'))
                    pending.extend(tuple(n.position()) for n in neighbors if tuple(n.position()) in sites and tuple(n.position()) not in visited)
                self.assertEqual(visited,sites)

    def test_validation(self):
        def validate(segments):
            validate_geometry({'shape':{'type':'FilamentPath','params':{'thickness':.5,'segments':segments}}})
        validate(SEGMENTS)
        for bad in ([],[dict(length=0,curvature=0)],[dict(length=1,curvature=4)],
                    [dict(length=2,curvature=2)],[dict(length=math.inf,curvature=0)]):
            with self.assertRaises(ValueError):validate(bad)


if __name__ == '__main__':unittest.main()
