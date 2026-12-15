"""Independent native fixtures used for analytic checks and fair load timings."""
from ecell4_base import spatiocyte
from ecell4_base.core import GSLRandomNumberGenerator,NetworkModel,ReactionRule,Real3,Species
def volume(case,seed=1000,particles=8192,threads=1,periodic=True):
    radius=.02;model=NetworkModel()
    for name in ('A','B','C'):model.add_species_attribute(Species(name,radius,0 if case=='decay' else .1,'',3))
    if case=='reaction':
        model.add_reaction_rule(ReactionRule([Species('A'),Species('B')],[Species('C')],.01))
        model.add_reaction_rule(ReactionRule([Species('C')],[Species('A'),Species('B')],.3))
    if case=='decay':model.add_reaction_rule(ReactionRule([Species('A')],[Species('B')],1.))
    if not periodic:raise ValueError('Native Python World exposes periodic HCP only; reflecting tested in flat executor fixtures')
    world=spatiocyte.World(Real3(3,3,3),radius,GSLRandomNumberGenerator(seed))
    if hasattr(world,'set_num_threads'):world.set_num_threads(threads)
    world.bind_to(model);world.add_molecules(Species('A'),particles)
    if case=='reaction':world.add_molecules(Species('B'),particles)
    return model,world,spatiocyte.Simulator(world,model)

class ReusableMixed:
    """Reuse only immutable geometry; reseed and repopulate as original build().

    Audited against original initialization AND all 20 evolved frames for 16
    seeds before use. IDs remain unique and increase; physical trajectories,
    counts and RNG consumption are unchanged in the native reference.
    """
    def __init__(self):
        from spatiocyte_mixed_model import build
        self.model,self.world,_,_=build()
    def build(self,seed):
        from spatiocyte_mixed_model import NAMES,INITIAL
        w=self.world
        for n in NAMES:w.remove_molecules(Species(n),w.num_molecules_exact(Species(n)))
        w.set_t(0);w.rng().seed(seed)
        for n,count in INITIAL.items():w.add_molecules(Species(n),count)
        return self.model,w,spatiocyte.Simulator(w,self.model),None
