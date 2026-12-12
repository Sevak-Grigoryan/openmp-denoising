// noise.hpp — adding noise in parallel, reproducibly
//
// A shared random generator (rand()) would be a data race between threads.
// One generator per thread works, but then the result depends on the thread count.
// Here every pixel gets its own random number from a hash of (seed, pixel index):
// the noise is identical for 1 thread or 16 threads, so results are comparable.
#pragma once
#include <cmath>
#include <cstdint>
#include "image.hpp"

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform number in [0, 1) for pixel i, sub-stream k.
inline float hash_uniform(uint64_t seed, uint64_t i, uint64_t k) {
    const uint64_t r = splitmix64(seed ^ splitmix64(i * 4 + k));
    return float(r >> 40) * (1.0f / 16777216.0f);  // top 24 bits
}

// Additive white Gaussian noise with standard deviation sigma (Box–Muller).
inline Image add_gaussian_noise(const Image& in, float sigma, uint64_t seed) {
    Image out(in.w, in.h);
    const long long n = (long long)in.px.size();
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        const float u1 = 1.0f - hash_uniform(seed, i, 0);  // (0, 1]
        const float u2 = hash_uniform(seed, i, 1);
        const float g = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
        out.px[i] = std::clamp(in.px[i] + sigma * g, 0.0f, 1.0f);
    }
    return out;
}

// Salt-and-pepper noise whose density changes from p_top (first row) to p_bottom
// (last row), like a sensor that is worse on one side.
inline Image add_salt_pepper_varying(const Image& in, float p_top, float p_bottom, uint64_t seed) {
    Image out(in.w, in.h);
    const int W = in.w, H = in.h;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float p = p_top + (p_bottom - p_top) * float(y) / float(std::max(1, H - 1));
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            const float u = hash_uniform(seed, i, 2);
            out.px[i] = u < p * 0.5f ? 0.0f : (u < p ? 1.0f : in.px[i]);
        }
    }
    return out;
}

// Salt-and-pepper noise: a fraction p of pixels becomes black or white.
inline Image add_salt_pepper(const Image& in, float p, uint64_t seed) {
    return add_salt_pepper_varying(in, p, p, seed);
}
