#include "../ThreadPool.hpp"
#include <iostream>
#include <set>
#include <cassert>

int main() {
    for (unsigned count : {1u, 2u, 4u, 8u}) {
        lsym::ThreadPool pool(count);
        std::mutex gate;
        std::condition_variable arrived;
        unsigned arrivals = 0;
        std::set<std::thread::id> identities;
        pool.parallel_for(count, 1, [&](std::size_t, std::size_t) {
            std::unique_lock<std::mutex> lock(gate);
            identities.insert(std::this_thread::get_id());
            ++arrivals;
            arrived.notify_all();
            arrived.wait(lock, [&] { return arrivals == count; });
        });
        if (identities.size() != count) return 5;
        for (int repeat = 0; repeat < 20; ++repeat) {
            std::vector<unsigned> seen(10003, 0);
            pool.parallel_for(seen.size(), 97, [&](std::size_t begin, std::size_t end) {
                for (auto i = begin; i < end; ++i) ++seen[i];
            });
            for (auto n : seen) if (n != 1) return 1;
        }
        bool caught = false;
        try {
            pool.parallel_for(1000, 20, [](std::size_t begin, std::size_t) {
                if (begin == 40) throw std::runtime_error("intentional task failure");
            });
        } catch (const std::runtime_error&) { caught = true; }
        // The sequential shortcut invokes one full range.
        if (count > 1 && !caught) return 2;
        std::atomic<unsigned> sum{0};
        pool.parallel_for(1000, 20, [&](std::size_t begin, std::size_t end) { sum += unsigned(end-begin); });
        if (sum != 1000) return 3;
        pool.parallel_for(0, 20, [](std::size_t, std::size_t) { throw std::runtime_error("empty range"); });
    }
    for (unsigned count : {0u, 257u}) {
        try { lsym::ThreadPool invalid(count); return 4; }
        catch (const std::invalid_argument&) {}
    }
    std::cout << "Thread pool coverage, barriers, exception recovery and shutdown passed\n";
}
