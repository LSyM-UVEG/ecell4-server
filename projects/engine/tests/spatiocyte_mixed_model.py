"""Small native integration fixture; units: micrometres, seconds, molecules.

No editor/server imports and no biological fit: this stresses the stochastic
engine. Volume V and its curved membrane M share two conserved moieties, A/B.
F is an immobile membrane obstacle. Equal diffusion constants exercise ties.
"""
from ecell4_base import spatiocyte
from ecell4_base.core import (
    GSLRandomNumberGenerator, NetworkModel, ReactionRule, Real3, Species, Sphere,
)

RADIUS = .04
NAMES = ('Av', 'Bv', 'Cv', 'Dv', 'As', 'Bs', 'Cs', 'Ds', 'F')
INITIAL = dict(Av=200, Bv=200, Cv=20, Dv=20,
               As=700, Bs=200, Cs=20, Ds=20, F=250)
# A+B can bind through either of two equally probable channels, in 3D and 2D.
# Each complex contains one A and one B; neither reaction creates mass.
RULES = (
    (('Av', 'Bv'), ('Cv',), .03),
    (('Av', 'Bv'), ('Dv',), .03),
    (('Cv',), ('Av', 'Bv'), 1.5),
    (('Dv',), ('Av', 'Bv'), 1.5),
    (('As', 'Bs'), ('Cs',), .02),
    (('As', 'Bs'), ('Ds',), .02),
    (('Cs',), ('As', 'Bs'), 1.5),
    (('Ds',), ('As', 'Bs'), 1.5),
    (('M', 'Av'), ('As',), .1),
    (('M', 'Bv'), ('Bs',), .1),
    (('As',), ('Av',), .8),
    (('Bs',), ('Bv',), .8),
)


def conserved(counts):
    complexes = sum(counts[n] for n in ('Cv', 'Dv', 'Cs', 'Ds'))
    return [counts['Av'] + counts['As'] + complexes,
            counts['Bv'] + counts['Bs'] + complexes, counts['F']]


def build(seed=1000, threads=1):
    model = NetworkModel()
    model.add_species_attribute(Species('V', RADIUS, 0., '', 3))
    model.add_species_attribute(Species('M', RADIUS, 0., 'V', 2))
    for name in NAMES:
        surface = name.endswith('s') or name == 'F'
        model.add_species_attribute(Species(name, RADIUS, 0. if name == 'F' else .1,
                                            'M' if surface else 'V', 2 if surface else 3))
    for reactants, products, rate in RULES:
        model.add_reaction_rule(ReactionRule([Species(n) for n in reactants],
                                             [Species(n) for n in products], rate))
    world = spatiocyte.World(Real3(3., 3., 3.), RADIUS, GSLRandomNumberGenerator(seed))
    if hasattr(world, 'set_num_threads'):
        world.set_num_threads(threads)
    elif threads != 1:
        raise ValueError('This native build has no thread configuration')
    world.bind_to(model)
    cell = Sphere(Real3(1.5, 1.5, 1.5), 1.1)
    world.add_structure(Species('V'), cell)
    world.add_structure(Species('M'), cell.surface())
    supports = {n: {tuple(p.position()) for _, p in world.list_particles(Species(n))}
                for n in ('V', 'M')}
    for name, count in INITIAL.items():
        if not world.add_molecules(Species(name), count):
            raise RuntimeError(f'Cannot place {count} {name} particles')
    return model, world, spatiocyte.Simulator(world, model), supports
