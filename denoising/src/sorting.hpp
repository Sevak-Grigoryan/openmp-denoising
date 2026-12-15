// sorting.hpp — sorting used by the denoisers
#pragma once
#include <cstddef>
#include <vector>

// The project uses ONE sorting algorithm: merge sort.
// Serial version, for one median-filter window (9 to 49 values) and for the
// small pieces at the bottom of the parallel recursion. Bottom-up, needs tmp of size n.
void merge_sort_serial(float* a, float* tmp, size_t n);

// Parallel merge sort with OpenMP tasks.
// depth = how many recursion levels create tasks (2^depth leaf pieces).
// Pieces smaller than min_task_size are sorted serially, without new tasks.
// Both limits control TASK GRANULARITY: too few tasks = idle threads,
// too many tiny tasks = overhead of creating and scheduling them.
constexpr size_t kDefaultMinTaskSize = 1 << 14;
void parallel_merge_sort(std::vector<float>& v, int depth, size_t min_task_size = kDefaultMinTaskSize);

// Counts the tasks the last parallel_merge_sort call created (for the experiments).
size_t last_task_count();
