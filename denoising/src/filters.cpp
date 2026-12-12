// filters.cpp — the parallel denoisers
#include "filters.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "sorting.hpp"

namespace {

// Image with an r-pixel border copied from the edge. Filters read neighbours from it
// directly, without the bounds checks of Image::get() in their innermost loops.
struct Padded {
    int r = 0, pw = 0;
    std::vector<float> d;
    float operator()(int x, int y) const { return d[size_t(y + r) * pw + (x + r)]; }
    const float* ptr(int x, int y) const { return &d[size_t(y + r) * pw + (x + r)]; }
};

Padded pad_image(const Image& in, int r) {
    Padded p;
    p.r = r;
    p.pw = in.w + 2 * r;
    const int ph = in.h + 2 * r;
    p.d.resize(size_t(p.pw) * ph);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < p.pw; ++x)
            p.d[size_t(y) * p.pw + x] = in.get(x - r, y - r);
    return p;
}

}  // namespace

// ---------------------------------------------------------------------------
// Gaussian filter: separable, so one horizontal pass and one vertical pass.
// Both passes are in ONE parallel region; the implicit barrier at the end of the
// first "omp for" makes sure the horizontal pass is finished before the vertical starts.
// ---------------------------------------------------------------------------
Image gaussian_filter(const Image& in, float sigma) {
    const int r = std::max(1, int(std::ceil(3.0f * sigma)));
    std::vector<float> k(2 * r + 1);
    float ksum = 0.0f;
    for (int i = -r; i <= r; ++i) ksum += k[i + r] = std::exp(-0.5f * i * i / (sigma * sigma));
    for (auto& v : k) v /= ksum;

    const Padded p = pad_image(in, r);
    std::vector<float> tmp(p.d.size(), 0.0f);  // horizontal result, same padded layout
    Image out(in.w, in.h);
    const int ph = in.h + 2 * r;

    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int y = 0; y < ph; ++y) {
            const float* row = &p.d[size_t(y) * p.pw];
            for (int x = r; x < in.w + r; ++x) {
                float s = 0.0f;
                #pragma omp simd reduction(+ : s)
                for (int j = -r; j <= r; ++j) s += k[j + r] * row[x + j];
                tmp[size_t(y) * p.pw + x] = s;
            }
        }
        // implicit barrier here

        #pragma omp for schedule(static)
        for (int y = 0; y < in.h; ++y) {
            for (int x = 0; x < in.w; ++x) {
                float s = 0.0f;
                for (int j = -r; j <= r; ++j) s += k[j + r] * tmp[size_t(y + r + j) * p.pw + (x + r)];
                out.at(x, y) = s;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Median filter: sort each (2r+1)^2 window and take the middle value.
// Parallel over pixels; each thread owns its window buffers, so there is no
// allocation inside the loop and no sharing between threads.
// ---------------------------------------------------------------------------
Image median_filter(const Image& in, int radius, SortKind kind) {
    const int side = 2 * radius + 1;
    const size_t n = size_t(side) * side;
    const Padded p = pad_image(in, radius);
    Image out(in.w, in.h);

    #pragma omp parallel
    {
        std::vector<float> win(n), tmp(n);  // private to each thread

        #pragma omp for schedule(static)
        for (int y = 0; y < in.h; ++y) {
            for (int x = 0; x < in.w; ++x) {
                size_t c = 0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const float* row = p.ptr(x - radius, y + dy);
                    for (int dx = 0; dx < side; ++dx) win[c++] = row[dx];
                }
                switch (kind) {
                    case SortKind::Insertion: insertion_sort(win.data(), n); break;
                    case SortKind::Merge: merge_sort_serial(win.data(), tmp.data(), n); break;
                    case SortKind::NthElement:  // partial sort: only finds the middle element
                        std::nth_element(win.begin(), win.begin() + n / 2, win.end());
                        break;
                }
                out.at(x, y) = win[n / 2];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Adaptive median filter (for salt-and-pepper noise): the window grows from 3x3
// up to (2*max_radius+1)^2 until its median is not itself a noise value.
// Clean pixels finish at 3x3; pixels in heavily corrupted areas need bigger
// windows. So the WORK PER ROW DEPENDS ON THE NOISE — a natural case of load
// imbalance, used by the scheduling experiment.
// schedule(runtime): try static / dynamic / guided without recompiling.
// If thread_times is given, each thread's busy time is stored in it.
// ---------------------------------------------------------------------------
Image adaptive_median_filter(const Image& in, int max_radius, std::vector<double>* thread_times) {
    const Padded p = pad_image(in, max_radius);
    Image out(in.w, in.h);
    const int W = in.w, H = in.h;
    const int max_side = 2 * max_radius + 1;
    if (thread_times) thread_times->assign(size_t(omp_get_max_threads()), 0.0);

    #pragma omp parallel
    {
        const double t0 = omp_get_wtime();
        std::vector<float> win(size_t(max_side) * max_side);

        #pragma omp for schedule(runtime) nowait  // nowait: measure each thread's own work
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float z = p(x, y);
                float result = z;
                for (int r = 1; r <= max_radius; ++r) {
                    size_t c = 0;
                    for (int dy = -r; dy <= r; ++dy) {
                        const float* row = p.ptr(x - r, y + dy);
                        for (int dx = 0; dx <= 2 * r; ++dx) win[c++] = row[dx];
                    }
                    insertion_sort(win.data(), c);
                    const float zmin = win[0], zmed = win[c / 2], zmax = win[c - 1];
                    result = zmed;
                    if (zmin == zmax) break;                       // flat window
                    if (zmin < zmed && zmed < zmax) {              // median is not an impulse
                        result = (zmin < z && z < zmax) ? z : zmed;  // keep z unless it is an impulse
                        break;
                    }
                }
                out.at(x, y) = result;
            }
        }
        if (thread_times) (*thread_times)[size_t(omp_get_thread_num())] = omp_get_wtime() - t0;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Bilateral filter: weighted average where the weight drops with distance (space)
// AND with difference in brightness (range), so edges are kept sharp.
// ---------------------------------------------------------------------------
Image bilateral_filter(const Image& in, int radius, float sigma_space, float sigma_range) {
    const int side = 2 * radius + 1;
    std::vector<float> wspace(size_t(side) * side);
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx)
            wspace[size_t(dy + radius) * side + (dx + radius)] =
                std::exp(-0.5f * (dx * dx + dy * dy) / (sigma_space * sigma_space));
    const float inv_2r2 = 0.5f / (sigma_range * sigma_range);

    const Padded p = pad_image(in, radius);
    Image out(in.w, in.h);

    const int W = in.w, H = in.h;  // collapse() needs plain loop bounds
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float c = p(x, y);
            float sum = 0.0f, wsum = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                const float* row = p.ptr(x - radius, y + dy);
                const float* ws = &wspace[size_t(dy + radius) * side];
                #pragma omp simd reduction(+ : sum, wsum)
                for (int dx = 0; dx < side; ++dx) {
                    const float d = row[dx] - c;
                    const float w = ws[dx] * std::exp(-d * d * inv_2r2);
                    sum += w * row[dx];
                    wsum += w;
                }
            }
            out.at(x, y) = sum / wsum;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Non-Local Means: a pixel is averaged with pixels whose NEIGHBOURHOOD (patch)
// looks similar, wherever they are in the search window. Best quality here, and
// by far the most work: pixels x search window x patch.
// schedule(runtime) lets you try static / dynamic / guided with OMP_SCHEDULE
// or --schedule without recompiling.
// ---------------------------------------------------------------------------
Image nlm_filter(const Image& in, int patch_radius, int search_radius, float h, float noise_sigma) {
    const int P = patch_radius, S = search_radius;
    const int pside = 2 * P + 1;
    const float inv_npatch = 1.0f / float(pside * pside);
    const float inv_h2 = 1.0f / (h * h);
    const float two_sigma2 = 2.0f * noise_sigma * noise_sigma;  // expected distance of two noisy copies

    const Padded p = pad_image(in, P + S);
    Image out(in.w, in.h);

    const int W = in.w, H = in.h;  // collapse() needs plain loop bounds
    #pragma omp parallel for collapse(2) schedule(runtime)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float sum = 0.0f, wsum = 0.0f, wmax = 0.0f;
            for (int dy = -S; dy <= S; ++dy) {
                for (int dx = -S; dx <= S; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    float d2 = 0.0f;  // mean squared difference of the two patches
                    for (int py = -P; py <= P; ++py) {
                        const float* a = p.ptr(x - P, y + py);
                        const float* b = p.ptr(x + dx - P, y + dy + py);
                        #pragma omp simd reduction(+ : d2)
                        for (int px = 0; px < pside; ++px) {
                            const float t = a[px] - b[px];
                            d2 += t * t;
                        }
                    }
                    d2 *= inv_npatch;
                    const float w = std::exp(-std::max(d2 - two_sigma2, 0.0f) * inv_h2);
                    wmax = std::max(wmax, w);
                    sum += w * p(x + dx, y + dy);
                    wsum += w;
                }
            }
            // The pixel compared with itself would always get weight 1;
            // the usual trick is to give it the largest weight of the others instead.
            sum += wmax * p(x, y);
            wsum += wmax;
            out.at(x, y) = wsum > 0.0f ? sum / wsum : p(x, y);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
float estimate_noise_sigma(const Image& in, int sort_depth) {
    const int hw = in.w / 2, hh = in.h / 2;
    std::vector<float> coeffs(size_t(hw) * hh);

    // Diagonal (HH) Haar wavelet coefficients: mostly noise, little image content.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            const float a = in.at(2 * x, 2 * y), b = in.at(2 * x + 1, 2 * y);
            const float c = in.at(2 * x, 2 * y + 1), d = in.at(2 * x + 1, 2 * y + 1);
            coeffs[size_t(y) * hw + x] = std::fabs(a - b - c + d) * 0.5f;
        }
    }

    parallel_merge_sort(coeffs, sort_depth);
    return coeffs[coeffs.size() / 2] / 0.6745f;
}

// ---------------------------------------------------------------------------
double psnr(const Image& ref, const Image& test) {
    double mse = 0.0;
    const long long n = (long long)ref.px.size();
    #pragma omp parallel for reduction(+ : mse) schedule(static)
    for (long long i = 0; i < n; ++i) {
        const double d = double(ref.px[i]) - double(test.px[i]);
        mse += d * d;
    }
    mse /= double(n);
    return mse > 0.0 ? 10.0 * std::log10(1.0 / mse) : 99.0;
}

double ssim(const Image& ref, const Image& test) {
    const int r = 3;  // 7x7 window
    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    const int w = ref.w - 2 * r, h = ref.h - 2 * r;
    const double inv_n = 1.0 / double((2 * r + 1) * (2 * r + 1));
    double total = 0.0;

    const int xend = ref.w - r, yend = ref.h - r;  // collapse() needs plain loop bounds
    #pragma omp parallel for collapse(2) reduction(+ : total) schedule(static)
    for (int y = r; y < yend; ++y) {
        for (int x = r; x < xend; ++x) {
            double ma = 0, mb = 0, saa = 0, sbb = 0, sab = 0;
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    const double a = ref.at(x + dx, y + dy), b = test.at(x + dx, y + dy);
                    ma += a; mb += b; saa += a * a; sbb += b * b; sab += a * b;
                }
            }
            ma *= inv_n; mb *= inv_n;
            const double va = saa * inv_n - ma * ma, vb = sbb * inv_n - mb * mb;
            const double cov = sab * inv_n - ma * mb;
            total += ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
        }
    }
    return total / (double(w) * double(h));
}
