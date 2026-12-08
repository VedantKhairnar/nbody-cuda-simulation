# N-Body Simulation on the GPU (CUDA)

A gravitational N-body simulator that runs on the GPU. It compares a naive CUDA kernel with an optimized shared-memory kernel, benchmarks both against a CPU reference, and renders the result as an animation. Built as RIT coursework.

Everything is in one notebook: [N_Body_Problem_VAdvanced.ipynb](N_Body_Problem_VAdvanced.ipynb).

## Results

| Comparison | Result |
|---|---|
| Naive CUDA kernel vs CPU (N = 300) | about 4,680x faster |
| Optimized CUDA kernel vs CPU (N = 300) | about 6,390x faster |
| Optimized vs naive kernel | about 37% faster from tiling |

## What is in the notebook

- **Naive kernel:** an array-of-structures layout, with every thread reading all other bodies from global memory.
- **Optimized kernel:** a structure-of-arrays layout with shared-memory tiling, so each block loads a tile of bodies once and reuses it.
- **CPU reference:** a NumPy implementation used for correctness checks and as the benchmark baseline.
- **Build and load:** the `.cu` files are written with `%%writefile`, compiled with `nvcc` into shared libraries, and loaded through `ctypes`.
- **Benchmarks:** CPU vs naive vs optimized across particle counts, with a four-panel plot of time, both speedups, and the gain from optimizing.
- **Memory-efficient rendering:** matplotlib frames are streamed to ffmpeg to produce a video, so long runs do not hold every frame in RAM.
- **Interactive view:** a Plotly view of the trajectories.
- **Configurable:** particle count, frames, time step, softening, gravity multiplier, optional walls and trail length are set in one `CONFIG` dictionary.

## Run it

1. Open the notebook in Google Colab, or on any machine with an NVIDIA GPU, CUDA toolkit (`nvcc`) and ffmpeg.
2. Choose a GPU runtime (in Colab: Runtime, then Change runtime type, then GPU).
3. Edit `CONFIG` in the first code cell if you want a different N or number of frames.
4. Run the cells in order. Set `USE_OPTIMIZED = False` in the final cell to use the naive kernel instead.

Generated output goes to `outputs/`.

## Notes

- The speedups depend on the GPU and on N. At very small N (for example 3), launch overhead dominates and the CPU is faster, which the benchmark output shows. The large speedups above are at N = 300.
- A slide deck for this project will be added to `docs/`.
