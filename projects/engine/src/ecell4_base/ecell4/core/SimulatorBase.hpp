#ifndef ECELL4_SIMULATOR_BASE_HPP
#define ECELL4_SIMULATOR_BASE_HPP

#include <time.h>
#include <cmath>
#include <stdexcept>

#include "Model.hpp"
#include "Simulator.hpp"
#include "EventScheduler.hpp"
#include "observers.hpp"


namespace ecell4
{
struct ExactCheckpointAccess;

template <typename Tworld_, typename Tmodel_ = Model>
class SimulatorBase
    : public Simulator
{
public:

    typedef Tmodel_ model_type;
    typedef Tworld_ world_type;
    typedef SimulatorBase<world_type, model_type> this_type;

protected:
    friend struct ::ecell4::ExactCheckpointAccess;

    struct ObserverEvent: Event
    {
        ObserverEvent(
            this_type* sim, Observer* obs, const Real& t)
            : Event(t), sim_(sim), obs_(obs), running_(true)
        {
            time_ = obs_->next_time();
        }

        virtual ~ObserverEvent()
        {
            ;
        }

        virtual void fire()
        {
            const std::shared_ptr<WorldInterface> world = sim_->world();
            running_ = obs_->fire(sim_, world);
            // running_ = obs_->fire(sim_, sim_->world());
            // running_ = obs_->fire(sim_, static_cast<const WorldInterface*>(sim_->world().get()));
            time_ = obs_->next_time();
        }

        bool running() const
        {
            return running_;
        }

    protected:
    friend struct ::ecell4::ExactCheckpointAccess;

        this_type* sim_;
        Observer* obs_;
        bool running_;
    };

    struct observer_every
    {
        bool operator()(std::shared_ptr<Observer> const& val) const
        {
            return val->every();
        }
    };

public:

    SimulatorBase(
        const std::shared_ptr<world_type>& world,
        const std::shared_ptr<model_type>& model)
        : world_(world), model_(model), num_steps_(0)
    {
        world_->bind_to(model_);
    }

    SimulatorBase(const std::shared_ptr<world_type>& world)
        : world_(world), num_steps_(0)
    {
        std::cerr << "WARNING: Using constructor is deprecated and will be removed."
            " Give both World and Model." << std::endl;
        if (std::shared_ptr<model_type> bound_model = world_->lock_model())
        {
            model_ = bound_model;
        }
        else
        {
            throw std::invalid_argument("A world must be bound to a model.");
        }
    }

    virtual ~SimulatorBase()
    {
        ; // do nothing
    }

    const std::shared_ptr<model_type>& model() const
    {
        return model_;
    }

    const std::shared_ptr<world_type>& world() const
    {
        return world_;
    }

    /**
     * get the number of steps.
     * @return the number of steps Integer
     */
    Integer num_steps() const
    {
        return num_steps_;
    }

    virtual Real t() const
    {
        return (*world_).t();
    }

    virtual void set_t(const Real& t)
    {
        (*world_).set_t(t);
    }

    /**
     * set step interval.
     */
    virtual void set_dt(const Real& dt)
    {
        std::cerr << "WARN: set_dt(const Real&) was just ignored." << std::endl;
    }

    void run(const Real& duration, const bool is_dirty=true)
    {
        if (!(duration >= 0) || !std::isfinite(duration))
            throw std::invalid_argument("Simulation duration must be finite and nonnegative");
        if (is_dirty && duration > 0)
        {
            initialize();
        }

        const Real upto(t() + duration);
        while (next_time() <= upto || t() < upto)
        {
            if (next_time() <= upto)
                step();
            else
                step(upto);
        }
    }

    void run(const Real& duration, const std::shared_ptr<Observer>& observer, const bool is_dirty=true)
    {
        std::vector<std::shared_ptr<Observer> > observers;
        observers.push_back(observer);
        run(duration, observers, is_dirty);
    }

    bool fire_observers(
        const std::vector<std::shared_ptr<Observer> >::iterator begin,
        const std::vector<std::shared_ptr<Observer> >::iterator end)
    {
        bool retval = true;
        for (std::vector<std::shared_ptr<Observer> >::iterator
            i(begin); i != end; ++i)
        {
            // if (!(*i)->fire(this, static_cast<const WorldInterface*>(world_.get())))
            if (!(*i)->fire(this, world_))
            {
                retval = false;
            }
        }
        return retval;
    }

    void run(const Real& duration, std::vector<std::shared_ptr<Observer> > observers, const bool is_dirty=true)
    {
        if (!(duration >= 0) || !std::isfinite(duration))
            throw std::invalid_argument("Simulation duration must be finite and nonnegative");
        if (is_dirty && duration > 0)
        {
            initialize();
        }

        const Real upto(t() + duration);

        std::vector<std::shared_ptr<Observer> >::iterator
            offset(std::partition(
                observers.begin(), observers.end(), observer_every()));

        for (std::vector<std::shared_ptr<Observer> >::iterator i(observers.begin());
            i != observers.end(); ++i)
        {
            // (*i)->initialize(world_.get());
            (*i)->initialize(world_, model_);
        }

        EventScheduler scheduler;
        // for (std::vector<std::shared_ptr<Observer> >::const_iterator
        //     i(offset); i != observers.end(); ++i)
        for (std::vector<std::shared_ptr<Observer> >::const_iterator
            i(observers.begin()); i != observers.end(); ++i)
        {
            scheduler.add(std::shared_ptr<Event>(
                new ObserverEvent(this, (*i).get(), t())));
        }

        while (true)
        {
            bool running = true;
            const Real boundary(std::min(scheduler.next_time(), upto));
            // An observation is a completed time boundary: dispatch every
            // event tied at that time, in the scheduler's deterministic order.
            // A partial step can create a zero-delay event at the boundary;
            // drain that event too before publishing the observation.
            while (next_time() <= boundary || t() < boundary)
            {
                if (next_time() <= boundary)
                    step();
                else
                    step(boundary);

                if (!fire_observers(observers.begin(), offset))
                {
                    running = false;
                    break;
                }
            }

            if (!running)
            {
                break;
            }
            else if (upto >= scheduler.next_time())
            {
                EventScheduler::value_type top(scheduler.pop());
                top.second->fire();
                running = (
                    running && static_cast<ObserverEvent*>(top.second.get())->running());
                scheduler.add(top.second);
                if (!running)
                {
                    break;
                }
            }
            else
            {
                break;
            }
        }

        for (std::vector<std::shared_ptr<Observer> >::iterator i(observers.begin());
            i != observers.end(); ++i)
        {
            // (*i)->finalize(world_.get());
            (*i)->finalize(world_);
        }
    }

protected:
    friend struct ::ecell4::ExactCheckpointAccess;

    std::shared_ptr<world_type> world_;
    std::shared_ptr<model_type> model_;
    Integer num_steps_;
};

}

#endif /* ECELL4_SIMULATOR_BASE_HPP */
