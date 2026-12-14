#include "SpatiocyteReactions.hpp"
#include "SpatiocyteWorld.hpp"

namespace ecell4
{

namespace spatiocyte
{

// Utilities

static bool same_site(const Voxel& a, const Voxel& b)
{
    return a.coordinate == b.coordinate && !a.space.owner_before(b.space) &&
           !b.space.owner_before(a.space);
}

// Read-only validation of post-removal locations before consuming reactants.
// Rejected placement must not even register empty product pools. An absent
// product pool can be created on the already-existing, validated location.
static bool product_fits(std::shared_ptr<SpatiocyteWorld> world,
                         const Species& species, const Voxel& site, bool clear)
{
    const auto space = site.space.lock();
    const auto occupied = site.get_voxel_pool();
    const auto available = clear ? occupied->location() : occupied;
    if (!available) return false;
    const auto info = world->get_molecule_info(species);
    if (available->species().serial() != info.loc) return false;
    return !space->has_species(species) ||
           space->find_voxel_pool(species)->location() == available;
}

inline const std::string get_serial(std::shared_ptr<SpatiocyteWorld> world,
                                    const Voxel &voxel)
{
    return voxel.get_voxel_pool()->species().serial();
}

inline const std::string get_location(std::shared_ptr<SpatiocyteWorld> world,
                                      const Voxel &voxel)
{
    std::shared_ptr<const VoxelPool> mtype(voxel.get_voxel_pool());
    if (mtype->is_vacant())
        return "";
    return mtype->location()->species().serial();
}

static inline void make_product(std::shared_ptr<SpatiocyteWorld> world,
                                ReactionInfo &rinfo, const Species &species,
                                const Voxel voxel)
{
    const auto before = rinfo.products().size();
    if (world->has_species(species) &&
        world->find_voxel_pool(species)->is_structure())
    {
        if (boost::optional<ParticleID> new_pid =
                world->new_voxel_structure(species, voxel))
        {
            rinfo.add_product(ReactionInfo::Item(*new_pid, species, voxel));
        }
    }
    else
    {
        if (boost::optional<ParticleID> new_pid =
                world->new_particle(species, voxel))
        {
            rinfo.add_product(ReactionInfo::Item(*new_pid, species, voxel));
        }
    }
    if (rinfo.products().size() != before + 1)
        throw IllegalState("Product insertion failed after reaction placement validation");
}

// Application of reactions

ReactionInfo apply_a2b(std::shared_ptr<SpatiocyteWorld> world,
                       const ReactionInfo::Item &reactant_item,
                       const Species &product_species)
{
    const Voxel voxel(reactant_item.voxel);
    const std::string bloc(world->get_molecule_info(product_species).loc);
    const std::string aserial(get_serial(world, voxel));
    const std::string aloc(get_location(world, voxel));
    const std::string bserial(product_species.serial());

    ReactionInfo rinfo(world->t());

    if (aserial == bloc || aloc == bloc || aloc == bserial)
    {
        if (aloc != bserial && !product_fits(world, product_species, voxel, aserial != bloc))
            return rinfo;
        // A is the location of B (B can be placed on A),
        // or A is on the location of B,
        // or A is on B.
        rinfo.add_reactant(reactant_item);

        if (aserial != bloc)
        {
            // Remove A once if A is not the location of B
            voxel.clear();
        }

        if (aloc != bserial)
        {
            // Place a new B-molecule at the position of A
            make_product(world, rinfo, product_species, voxel);
        }
        else
        {
            // When B is the location of A, it's enough to remove A
            std::pair<ParticleID, Species> id_species_pair(
                world->get_voxel_at(voxel));
            rinfo.add_product(ReactionInfo::Item(
                id_species_pair.first, id_species_pair.second, voxel));
        }
    }
    else
    {
        // A is NOT on the location of B.
        // B must be released into a neighbor, which is the location of B
        if (boost::optional<Voxel> neighbor =
                world->check_neighbor(voxel, bloc))
        {
            if (same_site(voxel, *neighbor) || !product_fits(world, product_species, *neighbor, false))
                return rinfo;
            // The neighbor is the location of B.
            // Place B at the neighbor, and remove A.
            rinfo.add_reactant(reactant_item);

            voxel.clear();

            make_product(world, rinfo, product_species, *neighbor);
        }
    }
    return rinfo;
}

ReactionInfo apply_a2bc(std::shared_ptr<SpatiocyteWorld> world,
                        const ReactionInfo::Item &reactant_item,
                        const Species &product_species0,
                        const Species &product_species1)
{
    // A (pinfo) becomes B and C (product_species0 and product_species1)
    // At least, one of A and B must be placed at the neighbor.
    const Voxel voxel(reactant_item.voxel);
    const std::string bserial(product_species0.serial()),
        cserial(product_species1.serial()),
        bloc(world->get_molecule_info(product_species0).loc),
        cloc(world->get_molecule_info(product_species1).loc);
    const std::string aserial(get_serial(world, voxel));
    const std::string aloc(get_location(world, voxel));

    ReactionInfo rinfo(world->t());

    if (aserial == bloc || aloc == bloc || aloc == bserial)
    {
        // A is the locaiton of B,
        // or A is on the location of B,
        // or B is the location of A
        // C must be placed at the neighbor

        boost::optional<Voxel> neighbor(world->check_neighbor(voxel, cloc));

        if (neighbor && !same_site(voxel, *neighbor) &&
            (aloc == bserial || product_fits(world, product_species0, voxel, aserial != bloc)) &&
            product_fits(world, product_species1, *neighbor, false))
        {
            rinfo.add_reactant(reactant_item);

            if (aserial != bloc)
            {
                // Remove A once if A is not the location of a new B-molecule
                voxel.clear();
            }

            // No need to remove the neighbor because it's the location of C
            // neighbor.first.clear();

            if (aloc != bserial)
            {
                // Place a new B-molecule at the position of A
                make_product(world, rinfo, product_species0, voxel);
            }
            else
            {
                // When B is the location of A, it's enough to remove A
                std::pair<ParticleID, Species> id_species_pair(
                    world->get_voxel_at(voxel));
                rinfo.add_product(ReactionInfo::Item(
                    id_species_pair.first, id_species_pair.second, voxel));
            }

            // Place a new C-molecule at the neighbor
            make_product(world, rinfo, product_species1, *neighbor);

            return rinfo;
        }
    }
    // A failed first assignment has not changed the world. Try the other
    // product on the original site before rejecting the reaction.
    if (aserial == cloc || aloc == cloc || aloc == cserial)
    {
        // A is the locaiton of C,
        // or A is on the location of C,
        // or C is the location of A
        // B must be placed at the neighbor
        boost::optional<Voxel> neighbor(world->check_neighbor(voxel, bloc));

        if (!neighbor || same_site(voxel, *neighbor))
        {
            // TODO: B cannot be on the neighbor.
            return rinfo;
        }

        const std::string nserial(get_serial(world, *neighbor));
        const std::string nloc(get_location(world, *neighbor));

        if (!product_fits(world, product_species0, *neighbor, false) ||
            (aloc != cserial && !product_fits(world, product_species1, voxel, aserial != cloc))) return rinfo;

        rinfo.add_reactant(reactant_item);

        if (aserial != cloc)
        {
            // Remove A once if A is not the location of a new C-molecule
            voxel.clear();
        }

        // No need to remove the neighbor because it's the location of B
        // neighbor.first.clear();

        // Place a new B-molecule at the neighbor
        make_product(world, rinfo, product_species0, *neighbor);

        if (aloc != cserial)
        {
            // Place a new C-molecule at the position of A
            make_product(world, rinfo, product_species1, voxel);
        }
        else
        {
            // When C is the location of A, it's enough to remove A
            std::pair<ParticleID, Species> id_species_pair(
                world->get_voxel_at(voxel));
            rinfo.add_product(ReactionInfo::Item(
                id_species_pair.first, id_species_pair.second, voxel));
        }
        return rinfo;
    }
    return rinfo;
}

ReactionInfo apply_vanishment(std::shared_ptr<SpatiocyteWorld> world,
                              const ReactionInfo::Item &reactant_item0,
                              const ReactionInfo::Item &reactant_item1)
{
    ReactionInfo rinfo(world->t());
    rinfo.add_reactant(reactant_item0);
    rinfo.add_reactant(reactant_item1);

    reactant_item0.voxel.clear();
    reactant_item1.voxel.clear();

    return rinfo;
}

ReactionInfo apply_ab2c(std::shared_ptr<SpatiocyteWorld> world,
                        const ReactionInfo::Item &reactant_item0,
                        const ReactionInfo::Item &reactant_item1,
                        const Species &product_species)
{
    const Voxel voxel0(reactant_item0.voxel);
    const Voxel voxel1(reactant_item1.voxel);

    // A and B (from_info and to_info) become C (product_species)
    const std::string location(world->get_molecule_info(product_species).loc);
    const std::string fserial(get_serial(world, voxel0));
    const std::string floc(get_location(world, voxel0));
    const std::string tserial(get_serial(world, voxel1));
    const std::string tloc(get_location(world, voxel1));

    ReactionInfo rinfo(world->t());

    if (tserial == location || tloc == location)
    {
        if (!product_fits(world, product_species, voxel1, tserial != location)) return rinfo;
        // B is on the location of C, or the location itself.
        // Place C at the coordinate of B, and remove A.
        rinfo.add_reactant(reactant_item0);
        rinfo.add_reactant(reactant_item1);

        if (tserial != location)
        {
            voxel1.clear();
        }

        voxel0.clear();

        make_product(world, rinfo, product_species, voxel1);
    }
    else if (fserial == location || floc == location)
    {
        if (!product_fits(world, product_species, voxel0, fserial != location)) return rinfo;
        // A is on the location of C, or the location itself.
        // Place C at the coordinate of A, and remove B.
        rinfo.add_reactant(reactant_item0);
        rinfo.add_reactant(reactant_item1);

        if (fserial != location)
        {
            voxel0.clear();
        }

        voxel1.clear();

        make_product(world, rinfo, product_species, voxel0);
    }
    return rinfo;
}

// For apply_ab2cd
ReactionInfo apply_ab2cd_in_order(std::shared_ptr<SpatiocyteWorld> world,
                                  const ReactionInfo::Item &reactant_item0,
                                  const ReactionInfo::Item &reactant_item1,
                                  const Species &product_species0,
                                  const Species &product_species1,
                                  const Voxel &voxel0, const Voxel &voxel1)
{
    ReactionInfo rinfo(world->t());
    rinfo.add_reactant(reactant_item0);
    rinfo.add_reactant(reactant_item1);

    make_product(world, rinfo, product_species0, voxel0);
    make_product(world, rinfo, product_species1, voxel1);

    return rinfo;
}

ReactionInfo apply_ab2cd(std::shared_ptr<SpatiocyteWorld> world,
                         const ReactionInfo::Item &reactant_item0,
                         const ReactionInfo::Item &reactant_item1,
                         const Species &product_species0,
                         const Species &product_species1)
{
    const Voxel &src(reactant_item0.voxel);
    const Voxel &dst(reactant_item1.voxel);

    const std::string aserial(get_serial(world, src));
    const std::string aloc(get_location(world, src));
    const std::string bserial(get_serial(world, dst));
    const std::string bloc(get_location(world, dst));
    const std::string cloc(world->get_molecule_info(product_species0).loc);
    const std::string dloc(world->get_molecule_info(product_species1).loc);

    // Prefer a complete assignment to the two reactant sites before trying
    // neighbors. A product compatible with both sites must not steal the
    // only site available to the other product (C+D versus D+C).
    const bool reverse_fits = (aserial == dloc || aloc == dloc) &&
                              (bserial == cloc || bloc == cloc);
    if ((aserial == cloc || aloc == cloc) &&
        ((bserial == dloc || bloc == dloc) || !reverse_fits))
    {
        if (bserial == dloc || bloc == dloc)
        {
            if (!product_fits(world, product_species0, src, aserial != cloc) ||
                !product_fits(world, product_species1, dst, bserial != dloc)) return ReactionInfo(world->t());
            if (aserial != cloc)
            {
                // Remove A once if A is not the location of C
                src.clear();
            }
            if (bserial != dloc)
            {
                // Remove B once if B is not the location of D
                dst.clear();
            }
            return apply_ab2cd_in_order(world, reactant_item0, reactant_item1,
                                        product_species0, product_species1, src,
                                        dst);
        }
        else
        {
            boost::optional<Voxel> neighbor(world->check_neighbor(dst, dloc));

            if (neighbor && !same_site(src, *neighbor))
            {
                if (!product_fits(world, product_species0, src, aserial != cloc) ||
                    !product_fits(world, product_species1, *neighbor, false)) return ReactionInfo(world->t());
                dst.clear();
                if (aserial != cloc)
                {
                    // Remove A once if A is not the location of C
                    src.clear();
                }
                return apply_ab2cd_in_order(world, reactant_item0,
                                            reactant_item1, product_species0,
                                            product_species1, src, *neighbor);
            }
        }
    }
    else if (aserial == dloc || aloc == dloc)
    {
        if (bserial == cloc || bloc == cloc)
        {
            if (!product_fits(world, product_species0, dst, bserial != cloc) ||
                !product_fits(world, product_species1, src, aserial != dloc)) return ReactionInfo(world->t());
            if (aserial != dloc)
            {
                // Remove A once if A is not the location of D
                src.clear();
            }
            if (bserial != cloc)
            {
                // Remove B once if B is not the location of C
                dst.clear();
            }
            return apply_ab2cd_in_order(world, reactant_item0, reactant_item1,
                                        product_species0, product_species1, dst,
                                        src);
        }
        else
        {
            boost::optional<Voxel> neighbor(world->check_neighbor(dst, cloc));

            if (neighbor && !same_site(src, *neighbor))
            {
                if (!product_fits(world, product_species0, *neighbor, false) ||
                    !product_fits(world, product_species1, src, aserial != dloc)) return ReactionInfo(world->t());
                dst.clear();
                if (aserial != dloc)
                {
                    // Remove A once if A is not the location of D
                    src.clear();
                }
                return apply_ab2cd_in_order(world, reactant_item0,
                                            reactant_item1, product_species0,
                                            product_species1, *neighbor, src);
            }
        }
    }
    else if (bserial == cloc || bloc == cloc)
    {
        if (boost::optional<Voxel> neighbor =
                (world->check_neighbor(dst, dloc)))
        {
            if (same_site(dst, *neighbor) ||
                !product_fits(world, product_species0, dst, bserial != cloc) ||
                !product_fits(world, product_species1, *neighbor, false)) return ReactionInfo(world->t());
            src.clear();
            if (bserial != cloc)
            {
                // Remove B once if B is not the location of C
                dst.clear();
            }
            return apply_ab2cd_in_order(world, reactant_item0, reactant_item1,
                                        product_species0, product_species1, dst,
                                        *neighbor);
        }
    }
    else if (bserial == dloc || bloc == dloc)
    {
        if (boost::optional<Voxel> neighbor = world->check_neighbor(dst, cloc))
        {
            if (same_site(dst, *neighbor) ||
                !product_fits(world, product_species0, *neighbor, false) ||
                !product_fits(world, product_species1, dst, bserial != dloc)) return ReactionInfo(world->t());
            src.clear();
            if (bserial != dloc)
            {
                // remove b once if b is not the location of d
                dst.clear();
            }
            return apply_ab2cd_in_order(world, reactant_item0, reactant_item1,
                                        product_species0, product_species1,
                                        *neighbor, dst);
        }
    }
    return ReactionInfo(world->t());
}

ReactionInfo
apply_second_order_reaction(std::shared_ptr<SpatiocyteWorld> world,
                            const ReactionRule &reaction_rule,
                            const ReactionInfo::Item &reactant_item0,
                            const ReactionInfo::Item &reactant_item1)
{
    if (same_site(reactant_item0.voxel, reactant_item1.voxel)) return ReactionInfo(world->t());
    const ReactionRule::product_container_type &products(
        reaction_rule.products());

    switch (products.size())
    {
    case 0:
        return apply_vanishment(world, reactant_item0, reactant_item1);
    case 1:
        return apply_ab2c(world, reactant_item0, reactant_item1,
                          products.at(0));
    case 2:
        return apply_ab2cd(world, reactant_item0, reactant_item1,
                           products.at(0), products.at(1));
    default:
        throw NotSupported("Spatiocyte second-order reactions support at most two products");
    }
}

} // namespace spatiocyte

} // namespace ecell4
