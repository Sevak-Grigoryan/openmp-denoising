// sorting.cpp — insertion sort, serial merge sort, parallel merge sort with tasks
#include "sorting.hpp"

#include <algorithm>
#include <atomic>

void insertion_sort(float* a, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        const float v = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > v) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = v;
    }
}

// Bottom-up merge sort: merge runs of width 1, 2, 4, ... without recursion.
void merge_sort_serial(float* a, float* tmp, size_t n) {
    float* src = a;
    float* dst = tmp;
    for (size_t width = 1; width < n; width *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * width) {
            const size_t mid = std::min(lo + width, n);
            const size_t hi = std::min(lo + 2 * width, n);
            std::merge(src + lo, src + mid, src + mid, src + hi, dst + lo);
        }
        std::swap(src, dst);
    }
    if (src != a) std::copy(src, src + n, a);
}

namespace {

constexpr size_t kInsertionCutoff = 32;
std::atomic<size_t> g_tasks{0};

void merge_sort_rec(float* a, float* tmp, size_t lo, size_t hi, int depth, size_t min_task) {
    const size_t n = hi - lo;
    if (n <= kInsertionCutoff) {
        insertion_sort(a + lo, n);
        return;
    }
    const size_t mid = lo + n / 2;

    if (depth > 0 && n >= min_task) {
        // The two halves are independent, so two threads can sort them at the same time.
        g_tasks.fetch_add(2, std::memory_order_relaxed);
        #pragma omp task
        merge_sort_rec(a, tmp, lo, mid, depth - 1, min_task);
        #pragma omp task
        merge_sort_rec(a, tmp, mid, hi, depth - 1, min_task);
        #pragma omp taskwait  // both halves must be done before merging
    } else {
        merge_sort_rec(a, tmp, lo, mid, 0, min_task);
        merge_sort_rec(a, tmp, mid, hi, 0, min_task);
    }

    // The merge itself is serial. The final merge of the whole array runs on one
    // thread, which limits the speedup (Amdahl's law) — worth discussing in the report.
    std::merge(a + lo, a + mid, a + mid, a + hi, tmp + lo);
    std::copy(tmp + lo, tmp + hi, a + lo);
}

}  // namespace

void parallel_merge_sort(std::vector<float>& v, int depth, size_t min_task_size) {
    g_tasks = 0;
    if (v.size() < 2) return;
    std::vector<float> tmp(v.size());
    #pragma omp parallel
    #pragma omp single  // one thread starts the recursion, the whole team runs the tasks
    merge_sort_rec(v.data(), tmp.data(), 0, v.size(), depth, std::max<size_t>(min_task_size, 2));
}

size_t last_task_count() { return g_tasks.load(); }
