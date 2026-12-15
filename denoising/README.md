# Parallel Image Denoising with OpenMP

A C++17 / OpenMP project that uses image denoising as a realistic workload to study the core
problems of shared-memory parallel programming: data races, false sharing, load imbalance,
task granularity, and strong and weak scaling.

Five denoising algorithms are implemented and parallelized from scratch, together with a
task-based parallel merge sort. Each parallel programming concept is isolated in its own
experiment, measured, and explained. Every parallel result is checked to be bit-for-bit
identical to the single-thread result.

| Noisy input (impulse noise) | Denoised: parallel median filter, 12 threads |
|---|---|
| ![Noisy input](images/lena_noisy.png) | ![Denoised with the median filter](images/lena_denoised_median.png) |

---

## Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Building](#building)
4. [Running](#running)
5. [How it works](#how-it-works)
6. [Experiments](#experiments)
7. [Results](#results)
8. [OpenMP features used](#openmp-features-used)
9. [Project structure](#project-structure)
10. [Output files](#output-files)
11. [Possible extensions](#possible-extensions)

---

## Overview

Image denoising is a good target for parallelization: every output pixel depends only on a small
neighbourhood of input pixels, so pixels can be processed independently. At the same time the
algorithms differ a lot in cost per pixel, which makes it possible to show where parallelization
pays off and where it does not.

The project answers three questions:

| Question | How it is answered |
|---|---|
| How much faster does each algorithm run on N threads? | Strong-scaling benchmark (`--bench`), speedup, efficiency, Karp-Flatt metric |
| What goes wrong in parallel code, and how is it fixed? | Five targeted experiments (`--experiment ...`) |
| Is the parallel code correct? | Every parallel output is compared to the 1-thread output (`identical` column) |

The default input is a 512x512 grayscale image corrupted with random-valued impulse noise
(`lena_impulse_noise.png`): about 15-20% of the pixels are replaced by random dark or bright values.

---

## Requirements

| Component | Version | Purpose |
|---|---|---|
| C++ compiler with OpenMP | Visual Studio 2022 or newer ("Desktop development with C++" workload), or GCC 9+ / Clang 10+ | Builds `denoise.exe` |
| Python | 3.8 or newer | Figure generation |
| Python packages | `matplotlib`, `pillow` | Charts and image conversion |

Install the Python packages with:

```powershell
pip install matplotlib pillow
```

Note for MSVC: the plain `/openmp` switch supports only OpenMP 2.0 (no tasks, no `collapse`).
This project is built with `/openmp:llvm`, which uses the LLVM OpenMP runtime, and
`/openmp:experimental`, which enables `omp simd`.

---

## Building

### Windows, Visual Studio (recommended)

From the `denoising` folder:

```powershell
.\build.bat
```

The script locates Visual Studio automatically through `vcvars64.bat` and produces
`build\denoise.exe`. The compile command it runs is:

```
cl /O2 /EHsc /std:c++17 /openmp:llvm /openmp:experimental /W3 /wd4849
   src\main.cpp src\filters.cpp src\sorting.cpp src\experiments.cpp /Fe:build\denoise.exe
```

A message such as `info C5002: Omp simd loop not vectorized due to reason '1102'` is
informational only: MSVC decided not to vectorize one loop. It is not an error.

### CMake (Windows, Linux, macOS)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### GCC or Clang directly

```bash
g++ -O3 -march=native -std=c++17 -fopenmp src/*.cpp -o build/denoise
```

---

## Running

All commands are run from the `denoising` folder.

### Everything at once (recommended)

```powershell
python make_figures.py --input lena_impulse_noise.png --noisy-input --show median --title "impulse noise (Lena)"
```

This single command:

1. converts the input image to an 8-bit grayscale BMP (the C++ program reads BMP and PGM);
2. runs every denoising method and records time and quality (`results/metrics.csv`);
3. runs the strong-scaling benchmark on the same image (`results/speedup.csv`);
4. runs the five parallel programming experiments (`results/experiments/*.csv`);
5. draws all charts and image comparisons into `results/figures/`.

It takes about one to two minutes on a laptop CPU.

### `make_figures.py` options

| Option | Meaning |
|---|---|
| `--input FILE` | Input image in any common format (JPG, PNG, BMP, ...). Without it, a synthetic test image is used. |
| `--noisy-input` | The input is already noisy; no noise is added. |
| `--reference FILE` | Clean image of the same scene. Enables PSNR and SSIM for a noisy input. |
| `--noise gaussian\|sp` | Kind of noise to add to a clean input (Gaussian or salt-and-pepper). Default `gaussian`. |
| `--level X` | Noise strength: sigma for Gaussian, fraction of pixels for salt-and-pepper. Default `0.1`. |
| `--sigma X` | Noise level passed to the bilateral and NLM filters instead of the automatic estimate. |
| `--show METHOD` | Method shown in the before/after figure: `gaussian`, `median`, `adapt_median`, `bilateral`, `nlm`. |
| `--title TEXT` | Text describing the noise, used in figure titles. |
| `--zoom X,Y` | Centre of the zoomed detail, as fractions of width and height. Default `0.5,0.5`. |
| `--max-size N` | Longest image side after resizing. Default `1280`. |
| `--reps N` | Repetitions per timing; the fastest is kept. Default `2`. |
| `--skip-experiments` | Do not rerun the five experiments (reuse the existing CSV files). |
| `--no-run` | Only redraw the figures from the existing CSV files. |

Examples:

```powershell
# A clean photo: the program adds Gaussian noise itself and reports PSNR/SSIM
python make_figures.py --input photo.jpg

# A clean photo with 20% salt-and-pepper noise
python make_figures.py --input photo.jpg --noise sp --level 0.2 --show median

# A real noisy photo with a clean reference of the same scene
python make_figures.py --input noisy.jpg --noisy-input --reference clean.jpg --sigma 0.12
```

### The C++ program directly

```powershell
.\build\denoise.exe --help
```

| Command | What it does |
|---|---|
| `.\build\denoise.exe` | Synthetic 512x512 image, Gaussian noise, all filters, quality table |
| `.\build\denoise.exe --input image.bmp` | Same, on your own image (BMP or PGM) |
| `.\build\denoise.exe --input image.bmp --noisy-input` | Denoise an already noisy image |
| `.\build\denoise.exe --bench` | Strong scaling on 1, 2, 4, 8, ... threads |
| `.\build\denoise.exe --experiment all` | All five experiments |
| `.\build\denoise.exe --experiment race` | One experiment: `race`, `false-sharing`, `schedule`, `tasks`, `weak` |
| `.\build\denoise.exe --threads 4` | Limit the number of OpenMP threads |
| `.\build\denoise.exe --schedule guided` | Schedule for the `schedule(runtime)` loops (NLM, adaptive median) |

Further options: `--noise`, `--level`, `--sigma`, `--reference`, `--size N` (synthetic image size),
`--reps N`, `--out DIR`, `--seed N`.

---

## How it works

### Program flow

```
input image
    |
    v
[noise]            add Gaussian or salt-and-pepper noise (skipped with --noisy-input)
    |
    v
[noise estimate]   Haar wavelet coefficients -> parallel merge sort -> median -> sigma
    |
    v
[5 filters]        Gaussian | Median | Adaptive median | Bilateral | Non-Local Means
    |
    v
[quality]          PSNR and SSIM against the clean image (when one exists)
    |
    v
results/*.bmp, results/metrics.csv
```

With `--bench` the same filters run again on 1, 2, 4, 8, ... threads, and each output is
compared with the 1-thread output.

### Denoising algorithms

All filters work on single-channel `float` images with values in `[0, 1]`. Before filtering,
the image is copied into a padded buffer with a border replicated from the edge, so the inner
loops read neighbours without bounds checks.

| Method | Idea | Cost per pixel | Parallelization |
|---|---|---|---|
| **Gaussian** | Weighted average of the neighbourhood, weights fall off with distance. Separable: one horizontal and one vertical 1D pass. | 2 x (2r+1) | Both passes inside one `parallel` region, two `omp for` loops separated by the implicit barrier; `simd` reduction in the kernel |
| **Median** | Sort the 3x3 window with merge sort, take the middle value. Removes impulse noise and keeps edges. | merge sort of 9 values | `parallel` + `omp for`; each thread owns its window buffer, so there is no allocation in the loop and no sharing |
| **Adaptive median** | Window grows from 3x3 up to 7x7 (each window sorted with merge sort) until its median is not an impulse; non-impulse pixels are kept unchanged. | varies with local noise | `schedule(runtime)` + `nowait`, per-thread timing; used for the scheduling experiment |
| **Bilateral** | Weighted average where weights fall off with distance **and** with brightness difference, so edges stay sharp. | 7x7 = 49 exponentials | `parallel for collapse(2)`, `simd` reduction over each window row |
| **Non-Local Means** | Average with pixels whose surrounding 5x5 patch looks similar, anywhere in a 15x15 search window. | 225 x 25 = 5,625 operations | `parallel for collapse(2) schedule(runtime)`, `simd` reduction for the patch distance |

The bilateral and NLM filters need the noise level sigma. It is estimated automatically
(see below) or set with `--sigma`. The range parameter is 2 sigma for the bilateral filter, and the
filtering parameter h is 0.8 sigma for NLM.

### Noise level estimation and the parallel merge sort

The noise sigma is estimated with the median absolute deviation (MAD) of the diagonal Haar
wavelet coefficients, which contain mostly noise and little image content:

```
sigma = median(|HH|) / 0.6745
```

Finding the median requires sorting about 65,000 values (for a 512x512 image). This is done by a
recursive **parallel merge sort** built on OpenMP tasks:

```cpp
#pragma omp parallel
#pragma omp single                 // one thread starts the recursion
merge_sort_rec(a, tmp, 0, n, depth, min_task);

void merge_sort_rec(...) {
    if (n <= 32) { merge_sort_serial(...); return; }   // small piece: no new tasks
    if (depth > 0 && n >= min_task) {
        #pragma omp task           // the two halves are independent
        merge_sort_rec(left half);
        #pragma omp task
        merge_sort_rec(right half);
        #pragma omp taskwait       // both halves must finish before merging
    } else { /* sort both halves serially */ }
    merge(left, right);            // the merge itself is serial
}
```

The recursion depth limit gives 64 pieces on 12 threads (about five per thread). Small subarrays
(32 values or fewer) are finished with the serial, bottom-up merge sort, without creating new
tasks. The final merge of the whole array always runs on one thread, which bounds the achievable
speedup (Amdahl's law). The task granularity experiment varies the minimum task size to show this
trade-off.

**One sorting algorithm.** The whole project uses only merge sort: the serial bottom-up version
sorts each median and adaptive-median window (9 to 49 values), and the parallel task-based version
sorts the large arrays (noise estimation, the sorting benchmark). Note that the median filter is
**not** parallelized through the sort: a 9-value sort is far too small to split into tasks. It is
parallelized over the image rows, and each thread sorts its own windows serially.

### Reproducible noise

A shared random generator such as `rand()` would be a data race between threads, and one generator
per thread would make the result depend on the number of threads. Instead, every pixel gets its own
random number from a hash of `(seed, pixel index)` (SplitMix64). The added noise is therefore
identical for 1 or 12 threads, which is what makes the bit-for-bit correctness check possible.

### Quality metrics

| Metric | Definition | Parallelization |
|---|---|---|
| PSNR | 10 log10(1 / MSE), in dB; higher is better | `parallel for reduction(+:mse)` |
| SSIM | Structural similarity over 7x7 windows, from 0 to 1; higher is better | `parallel for collapse(2) reduction(+:total)` |

Both need a clean reference image. For a noisy input without a reference, only timings are
reported and the result is judged visually.

### Timing and scaling metrics

- Every timing uses `omp_get_wtime()` and keeps the fastest of `--reps` runs.
- **Speedup** S(p) = T(1) / T(p).
- **Efficiency** E(p) = S(p) / p.
- **Karp-Flatt metric** e = (1/S - 1/p) / (1 - 1/p): the experimentally determined serial fraction.
  If e stays constant as p grows, the limit is a fixed serial part of the program (Amdahl's law).
  If e grows with p, the limit is parallel overhead: synchronization, scheduling, or memory bandwidth.

---

## Experiments

Each experiment isolates one concept. Run all of them with `--experiment all`, or one at a time by name.

### 1. Data race (`--experiment race`)

**Task:** a histogram of 4.2 million pixel values (256 bins), as used for histogram equalization.

Five versions are compared:

| Version | Code | Expected behaviour |
|---|---|---|
| Serial | plain loop | reference result |
| Parallel, no protection | `parallel for` with `h[v]++` | **wrong result**: lost updates |
| `critical` | `#pragma omp critical` around `h[v]++` | correct, but threads are serialized |
| `atomic` | `#pragma omp atomic` on `h[v]++` | correct, hardware atomic per update |
| Private copies | each thread fills its own histogram, then merges once | correct and fast |

`h[v]++` is three operations (load, add, store). When two threads do it on the same bin at the
same time, one increment is lost. The experiment counts exactly how many.

### 2. False sharing (`--experiment false-sharing`)

**Task:** sum all pixel values 20 times; each thread accumulates into its own counter.

| Version | Memory layout |
|---|---|
| a) Counters side by side | one `long long` per thread in a plain array: 8 counters fit in one 64-byte cache line |
| b) Padded counters | each counter is aligned to its own 64-byte cache line |
| c) `reduction` | private variable in a register, combined at the end |

Versions a) and b) run identical code; only the memory layout differs. In a) every write
invalidates the cache line in the other cores, which then have to fetch it again.

### 3. Load imbalance and scheduling (`--experiment schedule`)

**Task:** the adaptive median filter on a 1024x1024 image whose salt-and-pepper noise density
increases from 0% in the top row to 70% in the bottom row. Clean rows finish with a 3x3 window,
noisy rows need windows up to 7x7, so the work per row is very uneven.

The same loop is run with `static`, `static,1`, `dynamic,1`, `dynamic,16` and `guided`
(set at run time with `omp_set_schedule`). Each thread measures its own busy time (the loop uses
`nowait`, so no thread waits at the barrier inside the measurement). The **max/avg** ratio of busy
times shows the imbalance: 1.0 is perfect balance.

### 4. Task granularity (`--experiment tasks`)

**Task:** sort 4 million floats with the parallel merge sort, varying the minimum subarray size
for which a new task is created, from "no tasks" down to 64 elements (262,142 tasks).
An atomic counter records how many tasks were actually created.

### 5. Weak scaling (`--experiment weak`)

**Task:** NLM with a fixed amount of work per thread: 65,536 pixels per thread. The image grows
with the number of threads (256x256 for 1 thread, 887x887 for 12 threads). With ideal weak scaling
the time stays constant; weak efficiency is T(1) / T(p).

---

## Results

Measured on an Intel Core i5-1335U laptop (Windows 11, MSVC, 12 OpenMP threads).

> **Hardware note.** The i5-1335U is a hybrid processor: 2 performance cores with hyper-threading
> (4 hardware threads) and 8 efficiency cores. The 12 hardware threads are not equal, so an ideal
> 12x speedup is not possible. This explains many of the numbers below.

Timings vary by a few percent between runs, depending on the CPU temperature, power mode, and
background load.

### Denoising quality

| Method | Impulse noise (Lena, 512x512) | Time, 12 threads |
|---|---|---|
| Gaussian | noise is blurred but not removed | 3 ms |
| **Median** | **noise removed, edges kept** | **18 ms** |
| Adaptive median | partly removed: it detects only extreme (black or white) impulses, while this image has random-valued impulses | 11 ms |
| Bilateral | noise mostly kept: impulses are treated as edges | 16 ms |
| Non-Local Means | noise mostly kept: impulses are treated as image detail | 403 ms |

**Conclusion:** the right algorithm depends on the kind of noise. For impulse noise the median
filter wins; for Gaussian noise (synthetic image, sigma = 0.1) NLM is clearly the best
(PSNR 20.4 dB to 32.5 dB, SSIM 0.30 to 0.93).

### Strong scaling

| Method | 1 thread | 12 threads | Speedup | Efficiency | Karp-Flatt e | Identical to 1 thread |
|---|---|---|---|---|---|---|
| Gaussian | 5.1 ms | 3.2 ms | 1.61x | 13% | 0.59 | yes |
| Median | 62.9 ms | 17.9 ms | 3.52x | 29% | 0.22 | yes |
| Adaptive median | 61.7 ms | 10.7 ms | 5.79x | 48% | 0.10 | yes |
| Bilateral | 89.1 ms | 15.8 ms | 5.63x | 47% | 0.10 | yes |
| Non-Local Means | 2380 ms | 403 ms | **5.90x** | 49% | **0.09** | yes |
| Merge sort (4M values) | 690 ms | 182 ms | 3.80x | 32% | 0.20 | yes |

Observations:

- **More work per pixel scales better.** NLM does about 5,600 operations per pixel; the cost of
  starting threads and the barrier is negligible next to that.
- **Too little work does not scale.** The Gaussian filter takes 5 ms in total. On 4 to 8 threads
  it is barely faster than on one, because the fork/join overhead and memory bandwidth dominate.
  Not every loop is worth parallelizing.
- **The serial merge limits merge sort.** Its Karp-Flatt value (0.20) is one of the largest
  because the final merge of the whole array runs on one thread. The median filter (0.22) is
  limited by memory traffic: each thread copies and sorts many tiny windows.
- **All parallel outputs are bit-for-bit identical** to the 1-thread outputs.

### Parallel programming experiments

#### 1. Data race

| Version | Time | Counted | Lost updates | Result |
|---|---|---|---|---|
| Serial | 2.9 ms | 4,194,304 | 0 | correct |
| Parallel, no protection | 38.3 ms | 3,289,322 | **904,982 (22%)** | **wrong** |
| `critical` | 2,213 ms | 4,194,304 | 0 | correct, 752x slower than serial |
| `atomic` | 58.9 ms | 4,194,304 | 0 | correct, 20x slower than serial |
| **Private copies + merge** | **0.52 ms** | 4,194,304 | 0 | **correct, 5.6x faster than serial** |

The unprotected version is both wrong and slower than the serial one, because all threads fight
over the same 256 counters. `critical` and `atomic` fix correctness but serialize the threads.
**Privatization** removes the shared state from the hot loop and is the only version that is both
correct and fast.

#### 2. False sharing

| Version | Time | Relative to padded |
|---|---|---|
| a) Counters side by side | 42.6 ms | **3.6x slower** |
| b) Each counter on its own cache line | 11.9 ms | 1.0x |
| c) `reduction` | 10.0 ms | 0.8x |

The code of a) and b) is identical; the only difference is 56 bytes of padding per counter.
All three versions give the correct sum: false sharing costs performance, not correctness.

#### 3. Load imbalance and scheduling

| Schedule | Time | Speedup | Busiest thread | Idlest thread | max/avg |
|---|---|---|---|---|---|
| `static` | 86.4 ms | 5.18x | 82.3 ms | **36.9 ms** | **1.30** |
| `static,1` | 78.7 ms | 5.68x | 74.5 ms | 54.4 ms | 1.13 |
| `dynamic,1` | 72.9 ms | 6.13x | 69.2 ms | 67.6 ms | **1.00** |
| `dynamic,16` | **71.4 ms** | **6.27x** | 67.4 ms | 54.1 ms | 1.09 |
| `guided` | 72.3 ms | 6.18x | 67.5 ms | 66.4 ms | 1.01 |

With `static`, each thread gets one contiguous block of rows. The thread with the top (clean)
rows finishes after 36.9 ms and then sits idle, while the thread with the bottom (noisy) rows works
for 82.3 ms. `dynamic` and `guided` hand out rows on demand and balance the load almost perfectly
(max/avg close to 1.0), which gives a 1.2x faster run with the same code. All schedules produce the
same output image.

`dynamic,1`, `dynamic,16` and `guided` are within 2% of each other; which one is fastest varies
between runs. `dynamic,1` has the most scheduling overhead per row, `guided` the least.

#### 4. Task granularity

| Minimum task size | Tasks created | Time | Speedup |
|---|---|---|---|
| no tasks (serial) | 0 | 676 ms | 1.00x |
| 2,097,152 | 6 | 278 ms | 2.43x |
| 1,048,576 | 14 | 187 ms | 3.61x |
| 65,536 | 254 | **155 ms** | **4.35x** |
| 256 | 65,534 | 169 ms | 3.99x |
| 64 | 262,142 | 183 ms | 3.70x |

- **Too few tasks:** 6 tasks cannot keep 12 threads busy.
- **Too many tasks:** with 262,142 tiny tasks, creating and scheduling them costs more than the
  sorting they do, and the speedup drops again.
- **The ceiling:** around 4x, because the last merge steps (the full array, then its two halves)
  run on one or two threads no matter how the work is split.

#### 5. Weak scaling

| Threads | Image | Pixels per thread | Time | Weak efficiency |
|---|---|---|---|---|
| 1 | 256x256 | 65,536 | 585 ms | 100% |
| 2 | 362x362 | 65,522 | 638 ms | 92% |
| 4 | 512x512 | 65,536 | 886 ms | 66% |
| 8 | 724x724 | 65,522 | 1,044 ms | 56% |
| 12 | 887x887 | 65,564 | 1,203 ms | 49% |

Ideally the time would stay constant. It grows because beyond 2 threads the threads either share
a physical performance core (hyper-threading) or run on the slower efficiency cores. A thread is
not the same as a core.

---

## OpenMP features used

| Feature | Where |
|---|---|
| `parallel`, `parallel for` | all filters, noise generation, padding |
| `collapse(2)` | bilateral, NLM, SSIM, noise estimation |
| `schedule(static)`, `schedule(static,1)`, `schedule(dynamic,n)`, `schedule(guided)` | scheduling experiment |
| `schedule(runtime)` with `omp_set_schedule` | NLM, adaptive median (`--schedule`) |
| `reduction(+:...)` | PSNR, SSIM, false sharing experiment |
| `simd` with `reduction` | Gaussian, bilateral and NLM inner loops |
| `critical`, `atomic` | data race experiment |
| `nowait`, implicit barrier | Gaussian (two passes in one region), adaptive median (per-thread timing) |
| `single`, `task`, `taskwait` | parallel merge sort, task granularity experiment |
| `omp_get_wtime`, `omp_get_thread_num`, `omp_get_max_threads`, `omp_set_num_threads` | timing and scaling |

---

## Project structure

```
denoising/
|-- src/
|   |-- main.cpp           command line, denoising run, strong-scaling benchmark
|   |-- filters.cpp/.hpp   the five denoisers, noise estimation, PSNR, SSIM
|   |-- sorting.cpp/.hpp   merge sort: serial (bottom-up) and parallel (tasks)
|   |-- experiments.cpp/.hpp  the five parallel programming experiments
|   |-- omp_utils.hpp      timing (best of N), schedule parsing, thread counts
|   |-- noise.hpp          reproducible Gaussian and salt-and-pepper noise (hash-based)
|   `-- image.hpp          image type, BMP/PGM input and output, synthetic test image
|-- images/               noisy input and denoised result shown in this README
|-- lena_impulse_noise.png noisy input image (used by the commands above)
|-- build.bat              Windows build script (MSVC)
|-- CMakeLists.txt         cross-platform build
|-- make_figures.py        runs everything and draws all figures
`-- plot_speedup.py        draws only the speedup chart from speedup.csv
```

---

## Output files

`results/figures/` (generated locally by `make_figures.py`, not committed):

| File | Content |
|---|---|
| `01_denoising_subplots.png` | All methods side by side, with timings (and PSNR/SSIM when a reference exists) |
| `02_denoising_zoom.png` | Zoomed detail of all methods |
| `03_strong_scaling.png` | Speedup, efficiency and Karp-Flatt metric versus threads |
| `04_exp1_data_race.png` | Data race experiment |
| `05_exp2_false_sharing.png` | False sharing experiment |
| `06_exp3_scheduling.png` | Scheduling experiment, per-thread busy time |
| `07_exp4_task_granularity.png` | Task granularity experiment |
| `08_exp5_weak_scaling.png` | Weak scaling experiment |
| `09_all_experiments.png` | All five experiments in one figure |
| `10_before_after.png` | Noisy input versus the selected method, full image and zoomed detail |
| `images/*.png` | Each denoised image at full resolution |

`results/` (generated locally, not committed): the denoised images as BMP, `metrics.csv`,
`speedup.csv`, and `experiments/*.csv` with the raw data of every experiment.

---

## Possible extensions

- **GPU offloading:** run NLM with `#pragma omp target teams distribute parallel for` and compare
  CPU and GPU.
- **Task pipeline:** process a sequence of images or video frames with `task depend`
  (read, denoise, write overlapping in time).
- **Parallel merge:** split the final merge with a binary search to remove the serial bottleneck
  of the merge sort.
- **Distributed memory:** split a large image across several machines with MPI, exchanging border
  rows between neighbours.

---

## Test image

`lena_impulse_noise.png` is the standard "Lena" test image with impulse noise, taken from a figure
in a published image-processing paper. It is included only for educational, non-commercial use in
this course project.
