// omp_utils.hpp — timing, schedules and thread counts shared by main and experiments
#pragma once
#include <omp.h>

#include <algorithm>
#include <string>
#include <vector>

// Runs f several times and returns the fastest time in seconds.
template <class F>
double time_best(int reps, F&& f) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const double t0 = omp_get_wtime();
        f();
        best = std::min(best, omp_get_wtime() - t0);
    }
    return best;
}

// Sets the schedule used by "schedule(runtime)" loops: "static", "dynamic,16", "guided" ...
// Returns false for an unknown name.
inline bool set_schedule(const std::string& s) {
    const auto comma = s.find(',');
    const std::string kind = s.substr(0, comma);
    const int chunk = comma == std::string::npos ? 0 : std::stoi(s.substr(comma + 1));
    omp_sched_t k;
    if (kind == "static") k = omp_sched_static;
    else if (kind == "dynamic") k = omp_sched_dynamic;
    else if (kind == "guided") k = omp_sched_guided;
    else if (kind == "auto") k = omp_sched_auto;
    else return false;
    omp_set_schedule(k, chunk);
    return true;
}

// 1, 2, 4, 8, ... up to max_threads (max_threads itself always included).
inline std::vector<int> thread_counts(int max_threads) {
    std::vector<int> c;
    for (int t = 1; t < max_threads; t *= 2) c.push_back(t);
    c.push_back(max_threads);
    return c;
}

// Number of tasks to aim for in the merge sort: ~4 per thread.
inline int sort_depth_for(int threads) {
    int d = 2;
    while ((1 << (d - 2)) < threads) ++d;
    return d;
}
