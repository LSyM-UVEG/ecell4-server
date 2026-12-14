#ifndef LSYM_RUNTIME_PROFILE_HPP
#define LSYM_RUNTIME_PROFILE_HPP
#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <string>
namespace lsym {
// Per-world opt-in wall-clock instrumentation. Only the simulation owner
// updates counters; worker tasks must never mutate them.
class RuntimeProfile {
public:
    enum Phase { Step, Walk, Copy, Neighbor, Move, Reaction, Geometry, Prepare,
                 VolumePrepare, ReactionPrepare, Walk2, Walk3, Count };
    using Clock = std::chrono::steady_clock;
    bool enabled = false;
    struct Counter { std::uint64_t calls = 0, ns = 0; };
    std::array<Counter, Count> counters{};
    class Scope {
    public:
        Scope(RuntimeProfile& profile, Phase phase)
            : counter_(profile.enabled ? &profile.counters[phase] : nullptr) {
            if (counter_) start_ = Clock::now();
        }
        ~Scope() {
            if (counter_) {
                counter_->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start_).count();
                ++counter_->calls;
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        Counter* counter_;
        Clock::time_point start_;
    };
    void reset() { counters = {}; }
    std::map<std::string, double> report() const {
        static const char* names[] = {"step", "walk", "copy", "neighbor",
                                     "move", "reaction", "geometry", "prepare",
                                     "volume_prepare", "reaction_prepare", "walk2", "walk3"};
        std::map<std::string, double> result;
        for (unsigned i = 0; i < Count; ++i) {
            result[std::string(names[i]) + "_seconds"] = counters[i].ns * 1e-9;
            result[std::string(names[i]) + "_calls"] = double(counters[i].calls);
        }
        return result;
    }
};
}
#endif
