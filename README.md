# Scaling N-Body Simulations with GPU Acceleration

From O(N²) physics to a high-performance CUDA system. Built by Vedant Khairnar and Ryan Hewitson as RIT coursework.

Every frame of an N-body simulation needs N² pairwise force calculations, which quickly becomes too expensive for a CPU. This project runs the force computation on the GPU and compares three implementations: a CPU reference, a naive CUDA kernel, and an optimized CUDA kernel.

The notebook is [N_Body_Problem.ipynb](N_Body_Problem.ipynb). It was developed and run on a Google Colab T4 GPU.

## Results

Physics-only timing, with render time excluded. Speedups are relative to the CPU reference.

| N | CPU | GPU naive | GPU optimized |
|---|---|---|---|
| 10 | 0.0435 s | 0.0011 s (40.6x) | 0.0010 s (43.2x) |
| 20 | 0.2310 s | 0.0010 s (240x) | 0.0010 s (240x) |
| 50 | 0.7097 s | 0.0014 s (524x) | 0.0013 s (551x) |
| 100 | 2.97 s | 0.0021 s (1,411x) | 0.0018 s (1,608x) |
| 200 | 11.77 s | 0.0038 s (3,092x) | 0.0030 s (3,920x) |
| 300 | 26.21 s | 0.0056 s (about 4,680x) | 0.0041 s (about 6,390x) |
| 500 | 74.59 s | 0.0091 s (8,195x) | 0.0063 s (11,796x) |

At N from 100,000 to 500,000 the CPU is no longer practical, so only the GPU kernels were timed. At N = 500,000 the naive kernel took 107.3 s and the optimized kernel 94.9 s.

Screenshots of the benchmark output: [N = 10 to 50](docs/benchmark-n10-50.png), [N = 100 to 500](docs/benchmark-n100-500.png), [N = 100,000 to 500,000](docs/benchmark-gpu-only-100k-500k.png).

## System design

1. **CUDA kernels:** GPU implementations of the simulation, one naive and one optimized with memory tiling.
2. **Configuration:** particle and simulation setup lives in a single `CONFIG` dictionary (particle count, frames, time step, softening, initialization mode, walls, trail length, video settings).
3. **Benchmark:** times the CPU, naive GPU and optimized GPU implementations on physics only.
4. **Renderer:** turns each computed frame into an image and combines them into one continuous video.

## GPU optimizations

- **Structure of Arrays (SoA):** the naive kernel uses an interleaved array-of-structures layout. The optimized kernel uses separate `pos_x`, `pos_y`, `pos_z` arrays, so threads in a warp make coalesced global memory reads.
- **Shared-memory tiling:** particles are loaded into on-chip shared memory in blocks of `TILE_SIZE = 128`. Every thread in the block reuses each tile, which cuts redundant global memory traffic.
- **Loop unrolling:** the inner force loop uses `#pragma unroll 8`, which reduces loop overhead and exposes more instruction-level parallelism.
- **Single simulation run:** the physics runs once and stores a `(FRAMES x N x 3)` float32 coordinate array in RAM. The Plotly preview and the MP4 render both read from that array, so nothing is recomputed. Because the notebook stores coordinates and not images, memory use does not depend on figure size. Frames are streamed to ffmpeg, so they are never all in memory at once.

## Simulation variants

- 2D and 3D simulations at 10, 20 and 50 particles.
- Initialization modes: `circle`, `random` and `half-half` (a mix of the two).
- Optional elastic walls on any combination of the x, y and z axes.
- A per-body escape factor to throw individual bodies out of orbit, or a fully custom list of particles with position, velocity and mass.

## Notebook flow

1. Configuration
2. Write and compile the CUDA kernels (`%%writefile`, `nvcc`)
3. Load the libraries through `ctypes`, plus helper functions
4. CPU reference and benchmark functions
5. Particle initialization
6. Run the benchmark
7. Single simulation run, storing the 3D coordinates
8. Interactive 3D preview in Plotly (drag to rotate, scroll to zoom)
9. Render an MP4 from the stored coordinates
10. Playback

## Run it

1. Open the notebook in Google Colab, or on a machine with an NVIDIA GPU, the CUDA toolkit (`nvcc`) and ffmpeg.
2. Choose a GPU runtime (in Colab: Runtime, Change runtime type, GPU).
3. Edit `CONFIG` in the first code cell for a different N, number of frames or init mode.
4. Run the cells in order. Set `USE_OPTIMIZED = False` in the simulation cell to use the naive kernel.

## Repository layout

- `N_Body_Problem.ipynb`: the main notebook, matching the project slides.
- `docs/`: benchmark screenshots from the presentation.
- `earlier-versions/`: an earlier notebook variant (a simpler 2D-style version with `CONFIG["N"]`-driven setup), kept for reference.

## Notes

- At very small N the GPU launch overhead dominates, so the optimized kernel is roughly equal to the naive one. The benefit of tiling grows with N.
- Timings depend on the GPU. These were measured on a Colab T4.
