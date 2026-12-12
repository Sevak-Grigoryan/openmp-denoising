// experiments.cpp — five experiments, one parallel programming concept each
//
//   race           data race, and four ways to fix it (critical, atomic, private copies)
//   false-sharing  threads writing to the same cache line slow each other down
//   schedule       load imbalance: static vs dynamic vs guided scheduling
//   tasks          task granularity: too few tasks vs too many tiny tasks
//   weak           weak scaling: more threads AND a bigger image
#include "experiments.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <vector>

#include "filters.hpp"
#include "image.hpp"
#include "noise.hpp"
#include "omp_utils.hpp"
#include "sorting.hpp"

namespace {

void title(const char* t) {
    std::printf("\n==============================================================================\n");
    std::printf("%s\n", t);
    std::printf("==============================================================================\n");
}

// 8-bit copy of a noisy test image: the input of the race and false-sharing experiments.
std::vector<unsigned char> test_bytes(int size, unsigned long long seed) {
    const Image img = add_gaussian_noise(make_test_image(size), 0.1f, seed);
    std::vector<unsigned char> v(img.px.size());
    const long long n = (long long)v.size();
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) v[i] = static_cast<unsigned char>(std::lround(img.px[i] * 255.0f));
    return v;
}

// ---------------------------------------------------------------------------
// 1. DATA RACE — histogram of pixel values (used e.g. for histogram equalization)
// ---------------------------------------------------------------------------
void exp_race(unsigned long long seed, int reps, const std::string& out_dir) {
    title("1. DATA RACE: histogram of a 2048x2048 image (4.2M pixels, 256 bins)");
    const auto v = test_bytes(2048, seed);
    const long long n = (long long)v.size();
    using Hist = std::array<long long, 256>;

    Hist ref{};
    const double t_serial = time_best(reps, [&] {
        ref.fill(0);
        for (long long i = 0; i < n; ++i) ref[v[i]]++;
    });

    struct Row { const char* name; double sec; Hist h; };
    std::vector<Row> rows;
    rows.push_back({"serial (1 thread)", t_serial, ref});

    Hist h{};
    // WRONG ON PURPOSE: many threads do h[b]++ (read, add, write) on the same bins,
    // so updates get lost. (Formally undefined behaviour in C++ — this is the bug to show.)
    double t = time_best(reps, [&] {
        h.fill(0);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) h[v[i]]++;
    });
    rows.push_back({"parallel, NO protection", t, h});

    // critical: only one thread at a time may run the update — correct but serialised.
    t = time_best(1, [&] {
        h.fill(0);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) {
            #pragma omp critical
            h[v[i]]++;
        }
    });
    rows.push_back({"critical", t, h});

    // atomic: a hardware atomic add — cheaper than critical, still contended.
    t = time_best(reps, [&] {
        h.fill(0);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) {
            #pragma omp atomic
            h[v[i]]++;
        }
    });
    rows.push_back({"atomic", t, h});

    // Privatization: each thread fills its own histogram, then they are added once.
    // Only 256 synchronised additions per thread instead of 4.2 million.
    t = time_best(reps, [&] {
        h.fill(0);
        #pragma omp parallel
        {
            Hist local{};
            #pragma omp for schedule(static) nowait
            for (long long i = 0; i < n; ++i) local[v[i]]++;
            #pragma omp critical
            for (int b = 0; b < 256; ++b) h[b] += local[b];
        }
    });
    rows.push_back({"private copies + merge", t, h});

    std::printf("threads: %d\n\n", omp_get_max_threads());
    std::printf("%-26s %10s %9s %12s %12s  %s\n", "version", "time (ms)", "speedup", "counted", "lost", "result");
    std::ofstream csv(out_dir + "/race.csv");
    csv << "version,time_ms,speedup,counted,lost,correct\n";
    for (const auto& r : rows) {
        const long long total = std::accumulate(r.h.begin(), r.h.end(), 0LL);
        csv << '"' << r.name << '"' << "," << r.sec * 1e3 << "," << t_serial / r.sec << "," << total << "," << n - total << ","
            << (r.h == ref ? 1 : 0) << "\n";
        std::printf("%-26s %10.1f %9.2f %12lld %12lld  %s\n", r.name, r.sec * 1e3, t_serial / r.sec, total,
                    n - total, r.h == ref ? "correct" : "WRONG");
    }
    std::printf("\n-> Without protection the result is wrong. critical and atomic are correct but\n"
                "   slower than serial. Private copies are correct AND fast.\n");
}

// ---------------------------------------------------------------------------
// 2. FALSE SHARING — sum of all pixels, each thread keeps its own counter
// ---------------------------------------------------------------------------
void exp_false_sharing(unsigned long long seed, int reps, const std::string& out_dir) {
    title("2. FALSE SHARING: sum of pixel values, 20 passes over 4.2M pixels");
    const auto v = test_bytes(2048, seed);
    const long long n = (long long)v.size();
    const int passes = 20;
    const int T = omp_get_max_threads();
    const long long expected = std::accumulate(v.begin(), v.end(), 0LL) * passes;

    // a) counters next to each other: 8 counters share one 64-byte cache line, so every
    //    write by one thread invalidates the line in the caches of the other threads.
    //    (volatile makes each += a real memory write, as in code that updates shared state.)
    std::vector<long long> adjacent(size_t(T), 0);
    long long res_a = 0;
    const double t_a = time_best(reps, [&] {
        std::fill(adjacent.begin(), adjacent.end(), 0);
        #pragma omp parallel
        {
            volatile long long* mine = &adjacent[size_t(omp_get_thread_num())];
            for (int p = 0; p < passes; ++p) {
                #pragma omp for schedule(static)
                for (long long i = 0; i < n; ++i) *mine += v[i];
            }
        }
        res_a = std::accumulate(adjacent.begin(), adjacent.end(), 0LL);
    });

    // b) same code, but each counter padded to its own 64-byte cache line.
    struct alignas(64) Slot { long long value = 0; };
    std::vector<Slot> padded(static_cast<size_t>(T));
    long long res_b = 0;
    const double t_b = time_best(reps, [&] {
        for (auto& s : padded) s.value = 0;
        #pragma omp parallel
        {
            volatile long long* mine = &padded[size_t(omp_get_thread_num())].value;
            for (int p = 0; p < passes; ++p) {
                #pragma omp for schedule(static)
                for (long long i = 0; i < n; ++i) *mine += v[i];
            }
        }
        res_b = 0;
        for (auto& s : padded) res_b += s.value;
    });

    // c) the idiomatic way: reduction — each thread sums in a private variable (a register).
    long long res_c = 0;
    const double t_c = time_best(reps, [&] {
        long long total = 0;
        #pragma omp parallel
        for (int p = 0; p < passes; ++p) {
            #pragma omp for schedule(static) reduction(+ : total)
            for (long long i = 0; i < n; ++i) total += v[i];
        }
        res_c = total;
    });

    std::printf("threads: %d\n\n", T);
    std::printf("%-36s %10s %12s  %s\n", "version", "time (ms)", "vs padded", "result");
    std::printf("%-36s %10.1f %11.2fx  %s\n", "a) counters side by side", t_a * 1e3, t_a / t_b, res_a == expected ? "correct" : "WRONG");
    std::printf("%-36s %10.1f %11.2fx  %s\n", "b) each counter on own cache line", t_b * 1e3, 1.0, res_b == expected ? "correct" : "WRONG");
    std::printf("%-36s %10.1f %11.2fx  %s\n", "c) reduction (private variable)", t_c * 1e3, t_c / t_b, res_c == expected ? "correct" : "WRONG");
    std::ofstream csv(out_dir + "/false_sharing.csv");
    csv << "version,time_ms,correct\n"
        << "counters side by side," << t_a * 1e3 << "," << (res_a == expected) << "\n"
        << "own cache line each," << t_b * 1e3 << "," << (res_b == expected) << "\n"
        << "reduction," << t_c * 1e3 << "," << (res_c == expected) << "\n";
    std::printf("\n-> a) and b) run identical code; only the memory layout differs.\n"
                "   All three are correct: false sharing costs speed, not correctness.\n");
}

// ---------------------------------------------------------------------------
// 3. LOAD IMBALANCE & SCHEDULING — adaptive median filter
// ---------------------------------------------------------------------------
void exp_schedule(unsigned long long seed, int reps, const std::string& out_dir) {
    title("3. LOAD IMBALANCE: adaptive median filter, noise 0% (top) to 70% (bottom)");
    const Image clean = make_test_image(1024);
    const Image noisy = add_salt_pepper_varying(clean, 0.0f, 0.7f, seed);
    const int T = omp_get_max_threads();

    // Serial baseline
    omp_set_num_threads(1);
    set_schedule("static");
    Image out;
    const double t1 = time_best(reps, [&] { out = adaptive_median_filter(noisy, 3); });
    omp_set_num_threads(T);
    save_bmp(out_dir + "/schedule_noisy.bmp", noisy);
    save_bmp(out_dir + "/schedule_denoised.bmp", out);
    const Image ref = out;
    {
        std::ofstream q(out_dir + "/schedule_quality.csv");
        q << "serial_ms,psnr_noisy,psnr_denoised\n" << t1 * 1e3 << "," << psnr(clean, noisy) << "," << psnr(clean, ref) << "\n";
    }

    std::printf("threads: %d   1-thread time: %.1f ms   PSNR noisy %.2f dB -> denoised %.2f dB\n\n",
                T, t1 * 1e3, psnr(clean, noisy), psnr(clean, ref));
    std::printf("%-12s %10s %9s %13s %13s %11s  %s\n", "schedule", "time (ms)", "speedup", "busiest (ms)",
                "idlest (ms)", "max / avg", "same output");
    std::ofstream csv(out_dir + "/schedule.csv");
    csv << "schedule,time_ms,speedup,busiest_ms,idlest_ms,max_over_avg,same_output\n";
    std::ofstream csv_threads(out_dir + "/schedule_threads.csv");  // busy time of every thread
    csv_threads << "schedule,thread,busy_ms\n";
    for (const char* s : {"static", "static,1", "dynamic,1", "dynamic,16", "guided"}) {
        set_schedule(s);
        std::vector<double> best_times;
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            std::vector<double> times;
            const double t0 = omp_get_wtime();
            out = adaptive_median_filter(noisy, 3, &times);
            const double sec = omp_get_wtime() - t0;
            if (sec < best) { best = sec; best_times = times; }
        }
        const double mx = *std::max_element(best_times.begin(), best_times.end());
        const double mn = *std::min_element(best_times.begin(), best_times.end());
        const double avg = std::accumulate(best_times.begin(), best_times.end(), 0.0) / best_times.size();
        std::printf("%-12s %10.1f %9.2f %13.1f %13.1f %11.2f  %s\n", s, best * 1e3, t1 / best, mx * 1e3, mn * 1e3,
                    mx / avg, max_abs_diff(ref, out) == 0.0f ? "yes" : "NO");
        csv << '"' << s << '"' << "," << best * 1e3 << "," << t1 / best << "," << mx * 1e3 << "," << mn * 1e3 << "," << mx / avg
            << "," << (max_abs_diff(ref, out) == 0.0f) << "\n";
        for (size_t i = 0; i < best_times.size(); ++i) csv_threads << '"' << s << '"' << "," << i << "," << best_times[i] * 1e3 << "\n";
    }
    set_schedule("static");
    std::printf("\n-> static gives each thread one block of rows; the threads that get the noisy\n"
                "   bottom rows work much longer while the others wait (max/avg >> 1).\n"
                "   dynamic / guided hand out rows on demand and balance the work.\n");
}

// ---------------------------------------------------------------------------
// 4. TASK GRANULARITY — parallel merge sort with OpenMP tasks
// ---------------------------------------------------------------------------
void exp_tasks(unsigned long long seed, int reps, const std::string& out_dir) {
    title("4. TASK GRANULARITY: parallel merge sort of 4M values");
    const size_t N = size_t(1) << 22;
    std::vector<float> data(N);
    for (size_t i = 0; i < N; ++i) data[i] = hash_uniform(seed, i, 3);

    std::vector<float> work;
    const double t_std = time_best(reps, [&] { work = data; std::sort(work.begin(), work.end()); });
    std::printf("threads: %d   std::sort (1 thread): %.1f ms\n\n", omp_get_max_threads(), t_std * 1e3);
    std::printf("%-16s %12s %10s %9s  %s\n", "min task size", "tasks", "time (ms)", "speedup", "sorted");

    std::ofstream csv(out_dir + "/tasks.csv");
    csv << "min_task_size,tasks,time_ms,speedup,sorted\n";
    double t_serial = 0.0;
    for (size_t min_size : {N + 1, N / 2, size_t(1) << 20, size_t(1) << 18, size_t(1) << 16, size_t(1) << 14,
                            size_t(1) << 12, size_t(1) << 10, size_t(1) << 8, size_t(64)}) {
        size_t tasks = 0;
        const double t = time_best(reps, [&] {
            work = data;
            parallel_merge_sort(work, 64, min_size);
            tasks = last_task_count();
        });
        if (min_size == N + 1) t_serial = t;
        char label[32];
        if (min_size > N) std::snprintf(label, sizeof label, "no tasks");
        else std::snprintf(label, sizeof label, "%zu", min_size);
        std::printf("%-16s %12zu %10.1f %9.2f  %s\n", label, tasks, t * 1e3, t_serial / t,
                    std::is_sorted(work.begin(), work.end()) ? "yes" : "NO");
        csv << (min_size > N ? 0 : min_size) << "," << tasks << "," << t * 1e3 << "," << t_serial / t << ","
            << std::is_sorted(work.begin(), work.end()) << "\n";
    }
    std::printf("\n-> Few big tasks: not enough work for all threads. Very many tiny tasks:\n"
                "   creating and scheduling them costs more than the sorting they do.\n"
                "   The final merge of the whole array is always serial (Amdahl's law).\n");
}

// ---------------------------------------------------------------------------
// 5. WEAK SCALING — image grows with the number of threads
// ---------------------------------------------------------------------------
void exp_weak(unsigned long long seed, int reps, const std::string& out_dir) {
    title("5. WEAK SCALING: Non-Local Means, 65 536 pixels per thread");
    const int max_t = omp_get_max_threads();
    std::printf("%-8s %12s %14s %10s %16s\n", "threads", "image", "pixels/thread", "time (ms)", "weak efficiency");
    std::ofstream csv(out_dir + "/weak.csv");
    csv << "threads,image_side,time_ms,efficiency\n";
    double t1 = 0.0;
    for (int t : thread_counts(max_t)) {
        const int side = int(std::lround(256.0 * std::sqrt(double(t))));
        const Image noisy = add_gaussian_noise(make_test_image(side), 0.1f, seed);
        omp_set_num_threads(t);
        const double sec = time_best(reps, [&] { nlm_filter(noisy, 2, 7, 0.08f, 0.1f); });
        if (t == 1) t1 = sec;
        std::printf("%-8d %7dx%-4d %14lld %10.1f %15.0f%%\n", t, side, side,
                    (long long)side * side / t, sec * 1e3, 100.0 * t1 / sec);
        csv << t << "," << side << "," << sec * 1e3 << "," << t1 / sec << "\n";
    }
    omp_set_num_threads(max_t);
    std::printf("\n-> Ideal weak scaling keeps the time constant (100%%). Strong scaling\n"
                "   (same image, more threads) is measured with --bench.\n");
}

}  // namespace

int run_experiment(const std::string& name, unsigned long long seed, int reps, const std::string& out_dir) {
    const bool all = name == "all";
    bool known = all;
    std::filesystem::create_directories(out_dir);
    if (all || name == "race") { exp_race(seed, reps, out_dir); known = true; }
    if (all || name == "false-sharing") { exp_false_sharing(seed, reps, out_dir); known = true; }
    if (all || name == "schedule") { exp_schedule(seed, reps, out_dir); known = true; }
    if (all || name == "tasks") { exp_tasks(seed, reps, out_dir); known = true; }
    if (all || name == "weak") { exp_weak(seed, reps, out_dir); known = true; }
    if (!known) {
        std::fprintf(stderr, "unknown experiment '%s' (race | false-sharing | schedule | tasks | weak | all)\n",
                     name.c_str());
        return 2;
    }
    return 0;
}
