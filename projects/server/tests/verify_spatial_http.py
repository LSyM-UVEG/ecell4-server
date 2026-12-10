"""Verify physical domains, finite surfaces and lattice resolution on a packaged engine."""
from pathlib import Path
import math
import sys
import tempfile

from smoke_engine import running_engine, request


def simulate(url, structures, species, initial, **settings):
    config = dict(solver="spatiocyte", duration=.1, num_snapshots=5, random_seed=42, edge_lengths=[1, 1, 1])
    return request(url, "/simulate", dict(structures=structures, species=species, initial_conditions=initial,
                   reactions=[], simulation={**config, **settings}))


def shape(name, kind, **params):
    return dict(id=name, name=name, shape=dict(type=kind, params=params))


def population(name, location, dimension=3, radius=.025):
    return dict(id=name, name=name, location=location, dimension=dimension, radius=radius, D=.1)


def initial(name, location, amount):
    return dict(species_id=name, location=location, amount=amount)


def verify(url):
    assert "spatial-regions-v1" in request(url, "/version")["capabilities"]
    center = [.5, .5, .5]
    cell = shape("Cell", "Sphere", center=center, radius=.42)
    nucleus = dict(shape("Nucleus", "Sphere", center=center, radius=.18), parent_name="Cell", region_mode="independent")
    result = simulate(url, [nucleus, cell], [population("A_cyt", "Cell"), population("A_nuc", "Nucleus")],
                      [initial("A_cyt", "Cell", 40), initial("A_nuc", "Nucleus", 10)])
    for frame in result["positions_history"]:
        assert len(frame["A_cyt"]) == 40 and len(frame["A_nuc"]) == 10
        assert all(.18 < math.dist(p, center) <= .42 for p in frame["A_cyt"])
        assert all(math.dist(p, center) <= .18 for p in frame["A_nuc"])
    # Seed only the horizontal subshape of a union, then observe entry into the vertical arm.
    horizontal = dict(shape("Horizontal", "Rod", origin=center, length=.52, radius=.10), parent_name="Cross")
    vertical = dict(shape("Vertical", "Rod", origin=center, length=.52, radius=.10,
                          rotation=[[0,-1,0],[1,0,0],[0,0,1]]), parent_name="Cross")
    cross = shape("Cross", "Sphere", center=center, radius=.40)
    frames = simulate(url, [cross, horizontal, vertical], [population("Tracer", "Cross")],
                      [initial("Tracer", "Horizontal", 50)], duration=1)["positions_history"]
    assert all(abs(y-.5)<=.10 for _,y,_ in frames[0]["Tracer"])
    assert all(len(frame["Tracer"]) == 50 for frame in frames)
    assert any(abs(y-.5)>.15 for frame in frames[1:] for _,y,_ in frame["Tracer"])
    box = shape("Box", "Box", center=center, size=[.3, .7, .4])
    cyl = shape("Cyl", "Cylinder", center=center, radius=.2, axis=[1, 0, 0], half_height=.3)
    for region, check in [(box, lambda x,y,z: abs(x)<=.15 and abs(y)<=.35 and abs(z)<=.2),
                          (cyl, lambda x,y,z: abs(x)<=.3 and math.hypot(y,z)<=.2)]:
        name = region["name"]
        r = simulate(url, [region], [population("A",name)], [initial("A",name,12)])
        assert all(check(*(v-.5 for v in p)) for f in r["positions_history"] for p in f["A"])
    triangles = [[[.25,.25,.5],[.75,.25,.5],[.25,.75,.5]]]
    for kind in ("PlanarSurface", "TriangleMesh"):
        r = simulate(url,[shape("Sheet",kind,triangles=triangles)],[population("M","Sheet",2)],[initial("M","Sheet",10)])
        for frame in r["positions_history"]:
            assert len(frame["M"]) == 10
            assert all(abs(z-.5)<.05 and x>=.2 and y>=.2 and x+y<1.08 for x,y,z in frame["M"])
    for radius, manual in [(.02,None),(.03,None),(.04,None),(.04,.035)]:
        result = simulate(url, [], [population("A","",radius=radius)], [initial("A","",1)],
                          **({"voxel_radius":manual} if manual else {}))
        assert result["voxel_radius"] == (manual or radius)
    print("SPATIAL DOMAINS, FOUR GEOMETRIES AND VOXEL RADII VERIFIED", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        with running_engine(Path(sys.argv[1]).resolve(), ["--port","0"], Path(work), "spatial") as engine:
            verify(engine)
