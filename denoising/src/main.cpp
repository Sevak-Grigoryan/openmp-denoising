// main.cpp — parallel image denoising with OpenMP
//
//   denoise                         synthetic image, Gaussian noise, all filters
//   denoise --input photo.bmp       your own image (BMP or PGM)
//   denoise --noise sp --level 0.1  salt-and-pepper noise instead
//   denoise --bench                 strong scaling for 1, 2, 4, ... threads -> results/speedup.csv
//   denoise --experiment all        the parallel programming experiments (race, false sharing, ...)
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "experiments.hpp"
#include "filters.hpp"
#include "image.hpp"
#include "noise.hpp"
#include "omp_utils.hpp"
#include "sorting.hpp"

namespace fs = std::filesystem;

struct Options {
    std::string input;           // empty = synthetic image
    bool noisy_input = false;    // the input already has real noise: add none
    std::string reference;       // clean image of the same scene, for PSNR/SSIM (optional)
    float sigma = -1.0f;         // noise sigma for bilateral/NLM; -1 = estimate it from the image
    int size = 512;              // synthetic image size
    std::string noise = "gaussian";
    float level = -1.0f;         // sigma (gaussian) or fraction (sp); -1 = default
    int threads = 0;             // 0 = OpenMP default (all cores)
    std::string schedule;        // for schedule(runtime) loops
    bool bench = false;
    std::string experiment;      // empty = none
    int reps = 3;
    std::string out = "results";
    unsigned long long seed = 42;
};

static void usage() {
    std::puts(
        "usage: denoise [options]\n"
        "  --input FILE        image to denoise (.bmp or .pgm); default: synthetic test image\n"
        "  --noisy-input       the input already has real noise (e.g. a high-ISO photo): add none\n"
        "  --reference FILE    clean image of the same scene, used for PSNR/SSIM with --noisy-input\n"
        "  --sigma X           noise level for bilateral/NLM instead of the automatic estimate\n"
        "                      (real camera noise is correlated, so the estimate is often too low)\n"
        "  --size N            size of the synthetic image (default 512)\n"
        "  --noise KIND        gaussian | sp   (salt-and-pepper)  (default gaussian)\n"
        "  --level X           noise sigma (gaussian, default 0.1) or fraction (sp, default 0.1)\n"
        "  --threads N         number of OpenMP threads (default: all cores)\n"
        "  --schedule S        schedule for NLM / adaptive median: static | dynamic,16 | guided ...\n"
        "  --bench             strong scaling: 1,2,4,... threads, writes speedup.csv\n"
        "  --experiment NAME   race | false-sharing | schedule | tasks | weak | all\n"
        "  --reps N            repetitions per timing, best one is kept (default 3)\n"
        "  --out DIR           output folder (default results)\n"
        "  --seed N            random seed for the noise (default 42)");
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value after %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--input") o.input = next();
        else if (a == "--noisy-input") o.noisy_input = true;
        else if (a == "--reference") o.reference = next();
        else if (a == "--sigma") o.sigma = std::stof(next());
        else if (a == "--size") o.size = std::stoi(next());
        else if (a == "--noise") o.noise = next();
        else if (a == "--level") o.level = std::stof(next());
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--schedule") o.schedule = next();
        else if (a == "--bench") o.bench = true;
        else if (a == "--experiment") o.experiment = next();
        else if (a == "--reps") o.reps = std::max(1, std::stoi(next()));
        else if (a == "--out") o.out = next();
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n\n", a.c_str()); usage(); std::exit(2); }
    }
    if (o.noise != "gaussian" && o.noise != "sp") { std::fprintf(stderr, "--noise must be gaussian or sp\n"); std::exit(2); }
    if (o.level < 0.0f) o.level = 0.1f;
    if (o.noisy_input && o.input.empty()) { std::fprintf(stderr, "--noisy-input needs --input\n"); std::exit(2); }
    return o;
}

struct Method {
    std::string name;
    std::function<Image(const Image&)> run;
};

static std::vector<Method> make_methods(float sigma_est, const Options& o) {
    const float s = std::max(sigma_est, 0.02f);
    const int median_r = (o.noise == "sp" && o.level > 0.25f) ? 2 : 1;
    return {
        {"gaussian", [](const Image& im) { return gaussian_filter(im, 1.0f); }},
        {"median", [=](const Image& im) { return median_filter(im, median_r, SortKind::Insertion); }},
        {"adapt_median", [](const Image& im) { return adaptive_median_filter(im, 3); }},
        {"bilateral", [=](const Image& im) { return bilateral_filter(im, 3, 2.0f, 2.0f * s); }},
        {"nlm", [=](const Image& im) { return nlm_filter(im, 2, 7, 0.8f * s, s); }},
    };
}

// ---------------------------------------------------------------------------
static int run_denoise(const Options& o, const Image& clean, const Image& noisy) {
    const int threads = omp_get_max_threads();
    std::printf("Threads: %d\n\n", threads);

    // 1. Estimate the noise level from the noisy image only (uses the parallel merge sort).
    float sigma_est = 0.0f;
    const double t_est = time_best(1, [&] { sigma_est = estimate_noise_sigma(noisy, sort_depth_for(threads)); });
    std::printf("Estimated noise sigma: %.4f", sigma_est);
    if (o.noise == "gaussian" && !o.noisy_input) std::printf("   (true: %.4f)", o.level);
    std::printf("   [%.1f ms]\n", t_est * 1e3);
    if (o.sigma > 0.0f) {
        sigma_est = o.sigma;
        std::printf("Using --sigma %.4f instead\n", sigma_est);
    }
    std::printf("\n");

    // 2. Run every filter, measure time and quality.
    std::printf("%-13s %10s %10s %8s\n", "method", "time (ms)", "PSNR (dB)", "SSIM");
    // Without a clean image (real noisy photo, no reference) quality cannot be measured.
    const bool has_ref = clean.w > 0;
    auto quality = [&](const Image& im, double& p, double& q) {
        p = has_ref ? psnr(clean, im) : NAN;
        q = has_ref ? ssim(clean, im) : NAN;
    };
    auto num = [](double v) { return std::isnan(v) ? std::string() : std::to_string(v); };
    double p0, q0;
    quality(noisy, p0, q0);
    std::printf("%-13s %10s %10.2f %8.4f\n", "noisy", "-", p0, q0);
    std::ofstream csv(o.out + "/metrics.csv");  // used by make_figures.py
    csv << "method,time_ms,psnr_db,ssim\nnoisy,," << num(p0) << "," << num(q0) << "\n";
    std::vector<Image> results;
    for (const auto& m : make_methods(sigma_est, o)) {
        Image out;
        const double t = time_best(1, [&] { out = m.run(noisy); });
        double p, q;
        quality(out, p, q);
        std::printf("%-13s %10.1f %10.2f %8.4f\n", m.name.c_str(), t * 1e3, p, q);
        csv << m.name << "," << t * 1e3 << "," << num(p) << "," << num(q) << "\n";
        save_bmp(o.out + "/" + m.name + ".bmp", out);
        results.push_back(std::move(out));
    }

    // 3. Before/after picture: clean | noisy | each method
    std::vector<const Image*> strip{&noisy};
    if (has_ref) strip.insert(strip.begin(), &clean);
    for (const auto& r : results) strip.push_back(&r);
    save_bmp(o.out + "/comparison.bmp", side_by_side(strip));

    // 4. Which sort is best inside the median filter?
    std::printf("\nMedian filter: sorting each window (ms)\n");
    std::printf("%-8s %8s %10s %10s %12s\n", "window", "values", "insertion", "merge", "nth_element");
    for (int r : {1, 2, 3, 5}) {
        const int side = 2 * r + 1;
        const double ti = time_best(1, [&] { median_filter(noisy, r, SortKind::Insertion); });
        const double tm = time_best(1, [&] { median_filter(noisy, r, SortKind::Merge); });
        const double tn = time_best(1, [&] { median_filter(noisy, r, SortKind::NthElement); });
        std::printf("%2dx%-5d %8d %10.1f %10.1f %12.1f\n", side, side, side * side, ti * 1e3, tm * 1e3, tn * 1e3);
    }

    std::printf("\nImages saved in %s/ (open comparison.bmp)\n", o.out.c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// Strong scaling: same work, 1, 2, 4, ... threads.
// For each run it also checks that the output is identical to the 1-thread output,
// and computes the Karp–Flatt metric: the serial fraction e implied by the speedup S
// on p threads, e = (1/S - 1/p) / (1 - 1/p). If e grows with p, the cause is overhead
// (synchronisation, memory bandwidth), not just a fixed serial part.
// ---------------------------------------------------------------------------
static int run_bench(const Options& o, const Image& noisy) {
    const int max_t = omp_get_max_threads();
    const auto counts = thread_counts(max_t);
    const float sigma_est = o.sigma > 0.0f ? o.sigma : estimate_noise_sigma(noisy, sort_depth_for(max_t));
    const auto methods = make_methods(sigma_est, o);

    std::vector<float> data(size_t(1) << 22);  // 4M values for the sorting benchmark
    for (size_t i = 0; i < data.size(); ++i) data[i] = hash_uniform(o.seed, i, 3);

    std::ofstream csv(o.out + "/speedup.csv");
    csv << "method,threads,seconds,speedup,efficiency,karp_flatt,identical\n";
    std::printf("Image %dx%d, best of %d runs, up to %d threads\n\n", noisy.w, noisy.h, o.reps, max_t);
    std::printf("%-13s %7s %11s %8s %10s %12s %10s\n", "method", "threads", "time (ms)", "speedup", "efficiency",
                "serial frac.", "identical");

    bool all_ok = true;
    auto bench_one = [&](const std::string& name, const std::function<Image()>& f) {
        double t1 = 0.0;
        Image ref;
        for (int t : counts) {
            omp_set_num_threads(t);
            Image last;
            const double sec = time_best(o.reps, [&] { last = f(); });
            if (t == 1) { t1 = sec; ref = last; }
            const double sp = t1 / sec;
            const bool same = max_abs_diff(ref, last) == 0.0f;
            all_ok = all_ok && same;
            char kf[16] = "-";
            if (t > 1) std::snprintf(kf, sizeof kf, "%.3f", (1.0 / sp - 1.0 / t) / (1.0 - 1.0 / t));
            std::printf("%-13s %7d %11.1f %8.2f %9.0f%% %12s %10s\n", name.c_str(), t, sec * 1e3, sp, 100.0 * sp / t,
                        kf, same ? "yes" : "NO");
            csv << name << "," << t << "," << sec << "," << sp << "," << sp / t << "," << (t > 1 ? kf : "") << ","
                << (same ? 1 : 0) << "\n";
        }
        std::printf("\n");
        return ref;
    };

    for (const auto& m : methods) bench_one(m.name, [&] { return m.run(noisy); });

    const Image sorted = bench_one("merge_sort", [&] {
        Image r(int(data.size()), 1);
        r.px = data;
        parallel_merge_sort(r.px, sort_depth_for(omp_get_max_threads()));
        return r;
    });
    const bool sorted_ok = std::is_sorted(sorted.px.begin(), sorted.px.end());

    omp_set_num_threads(max_t);
    std::printf("Merge sort result sorted: %s.  Parallel output identical to 1 thread everywhere: %s.\n",
                sorted_ok ? "yes" : "NO", all_ok ? "yes" : "NO");
    std::printf("Wrote %s/speedup.csv  (plot it with: python plot_speedup.py %s/speedup.csv)\n",
                o.out.c_str(), o.out.c_str());
    return (sorted_ok && all_ok) ? 0 : 1;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    const Options o = parse(argc, argv);
    try {
        if (o.threads > 0) omp_set_num_threads(o.threads);
        if (!o.schedule.empty() && !set_schedule(o.schedule)) {
            std::fprintf(stderr, "unknown schedule %s\n", o.schedule.c_str());
            return 2;
        }
        fs::create_directories(o.out);

        std::printf("CPU threads available: %d, OpenMP threads used: %d\n", omp_get_num_procs(), omp_get_max_threads());
        if (!o.experiment.empty()) return run_experiment(o.experiment, o.seed, o.reps, o.out + "/experiments");

        Image clean, noisy;
        if (o.noisy_input) {  // real noise: the input is used as it is
            noisy = load_image(o.input);
            if (!o.reference.empty()) {
                clean = load_image(o.reference);
                if (clean.w != noisy.w || clean.h != noisy.h)
                    throw std::runtime_error("--reference must have the same size as --input");
            }
            std::printf("Image: %s (%dx%d), real noise (none added)%s\n", o.input.c_str(), noisy.w, noisy.h,
                        (clean.w ? ", reference: " + o.reference
                                 : std::string(", no reference: PSNR/SSIM not available")).c_str());
        } else {
            clean = o.input.empty() ? make_test_image(o.size) : load_image(o.input);
            noisy = o.noise == "gaussian" ? add_gaussian_noise(clean, o.level, o.seed)
                                          : add_salt_pepper(clean, o.level, o.seed);
            std::printf("Image: %s (%dx%d), noise: %s %.3f\n", o.input.empty() ? "synthetic" : o.input.c_str(),
                        clean.w, clean.h, o.noise.c_str(), o.level);
        }
        std::error_code ec;
        fs::remove(o.out + "/clean.bmp", ec);  // no stale reference from an earlier run
        if (clean.w) save_bmp(o.out + "/clean.bmp", clean);
        save_bmp(o.out + "/noisy.bmp", noisy);

        return o.bench ? run_bench(o, noisy) : run_denoise(o, clean, noisy);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
