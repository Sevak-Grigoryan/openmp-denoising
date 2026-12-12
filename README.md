# OpenMP project ideas

> **Finished project:** [denoising/](denoising/README.md), parallel image denoising.

The newest OpenMP standard is **6.0 (November 2024)**. A good project does more than put
`#pragma omp parallel for` on a loop. It uses **modern** features and **measures the speedup** (1, 2, 4, 8… threads).

---

## Modern OpenMP features worth showing

| Feature | Version | What it does |
|---|---|---|
| `task` + `depend(in/out/inout)` | 4.0+ | Builds a task graph that runs according to data dependencies |
| `taskloop`, `task_reduction`, `in_reduction` | 4.5 / 5.0 | Loops and reductions built from tasks |
| `taskgraph` | **6.0** | Records a task graph once and replays it cheaply |
| `simd`, `declare simd` | 4.0 | Vectorizes loops (AVX and similar) |
| `target`, `teams`, `distribute`, `map` | 4.0–5.x | Runs code on the **GPU** |
| `loop` construct | 5.0 | Lets the compiler choose how to parallelize a loop |
| `scan` (`inclusive`/`exclusive`) | 5.0 | Parallel prefix sum |
| `detach` | 5.0 | Tasks that complete on an asynchronous event |
| `metadirective`, `declare variant` | 5.0 | Picks different code for CPU or GPU at compile time |
| `masked`, `error`, `assume`, `interop` | 5.1 | New helper constructs |
| `tile`, `unroll` | 5.1 | Loop transformations |
| `reverse`, `interchange` and other new transformations | **6.0** | More loop transformations |
| `induction` clause, free-agent threads | **6.0** | New task and loop features |

> Compilers support 6.0 only partly. **GCC 14/15**, **Clang/LLVM 18+** and **Intel icx** cover most of 5.x.
> Check your compiler's OpenMP support page before relying on a 6.0 feature.

---

## Suggested projects (most interesting first)

### 1. Parallel ray tracer (best for a demo)
Renders a 3D scene (spheres, shadows, reflections).
- `parallel for schedule(dynamic)`: compare with `static`, because some pixels are more "expensive".
- `simd` for the vector math.
- **Extra:** `target teams distribute` on the GPU, then compare CPU and GPU.
- **Result:** nice images and a speedup chart.

### 2. N-body gravity simulation (planets or galaxies)
- O(N²) force computation with `parallel for` + `simd`.
- Compare the CPU version with the `target` (GPU) version.
- **Extra:** a Barnes–Hut tree built recursively with **tasks**.

### 3. Game of Life / heat diffusion (stencil)
- 2D grid update with `collapse(2)`, `tile` and `simd`.
- Measure the cache effect with different tile sizes.
- Easy to show as an animation.

### 4. Library of task-based parallel algorithms
- Parallel **merge sort** and **quicksort** with `task` and a depth cutoff.
- Parallel **prefix sum** with `scan`.
- Parallel **BFS** on a graph.
- Compare with `std::sort`.

### 5. Blocked Cholesky / LU factorization with task dependencies (shows modern features)
- Each matrix block becomes a task with `depend(in:…) depend(out:…)`.
- Shows how dependency-graph (DAG) scheduling works, the same model used by libraries such as PLASMA.
- **Extra:** use `taskgraph` (6.0) to replay the graph, and compare.

### 6. Mandelbrot / Julia fractals
- Simple, but shows **load imbalance** very well: compare `static`, `dynamic` and `guided`.
- A good starter project.

### 7. Image processing pipeline
- Blur, edge detection (Sobel), histogram equalization.
- `reduction` for the histogram, `simd` for the filters, tasks for a pipeline over several images.

### 8. Monte Carlo simulation (π, option pricing, particle transport)
- Thread-safe random numbers (one generator per thread).
- `reduction`, weak and strong scaling.

---

## Machine learning (ML) projects with OpenMP

Most ML computation is matrix multiplication and the same operation repeated over lots of data, so it parallelizes very well.

### ML-1. Neural network from scratch in C/C++ (MNIST digit recognition) (recommended)
- Multilayer perceptron (MLP): forward pass, backpropagation, SGD.
- Matrix multiplication with `parallel for collapse(2)` + `simd`.
- Batch samples are split across threads, and gradients are summed with `reduction`.
- **Result:** an accuracy chart and training speedup for 1–N threads.
- **Extra:** `target` on the GPU.

### ML-2. Small Transformer / GPT inference in C (most current topic)
- Text generation with a small language model (a few million parameters).
- Parallelize matmul and the attention heads.
- Measure **tokens/sec** with 1, 2, 4, 8 threads.
- Open-source projects show that plain C + OpenMP is enough to run small LLMs.

### ML-3. Matrix multiplication (GEMM) optimization
- The "heart" of all ML.
- Step by step: naive → loop reordering → blocking (`tile`) → `simd` → OpenMP.
- Compare with OpenBLAS and compute GFLOPS.

### ML-4. Convolutional layer (CNN)
- Direct convolution vs im2col + GEMM.
- Parallelize over the batch and over channels.

### ML-5. K-means clustering
- Assigning points to clusters with `parallel for`, updating centers with `reduction`.
- Simple, classic and easy to visualize.

### ML-6. Random Forest
- Each tree is built as a separate `task`.
- Shows task parallelism well.

### ML-7. KNN classifier
- Distance computation with `parallel for` + `simd`, top-k selection.

### ML-8. Hogwild! — lock-free parallel SGD
- Threads update shared weights without synchronization.
- Research topic: compare accuracy and speed with `atomic`/`critical` versions.

**ML recommendation:** **ML-1** for a complete, easy-to-follow project, or **ML-2** for the most current topic.

---

## What a good report should contain
1. A serial version first, checked for correctness.
2. An OpenMP version with the same result as the serial one.
3. **Speedup = T_serial / T_parallel** and **efficiency = speedup / threads**, with a chart for 1–N threads.
4. A comparison of `schedule` kinds and chunk sizes.
5. A discussion of **Amdahl's law**, false sharing and load imbalance.
6. (Extra) A CPU vs GPU comparison.

## How to compile
```bash
gcc -O3 -fopenmp main.c -o app        # GCC (on Windows: MSYS2 / MinGW)
clang -O3 -fopenmp main.c -o app      # Clang
OMP_NUM_THREADS=8 ./app
```
In Visual Studio use `/openmp:llvm` for newer OpenMP support (plain `/openmp` supports only version 2.0).

**My recommendation:** **#1 (ray tracer)** for visual impact, or **#5 (Cholesky with tasks)** to show modern OpenMP.
