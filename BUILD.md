# RTPT — Build Instructions

## Prerequisites

| Tool | Where to get |
|------|-------------|
| CUDA Toolkit 12.8+ | https://developer.nvidia.com/cuda-downloads |
| OptiX 8.1 SDK | https://developer.nvidia.com/optix (free, needs NVIDIA account) |
| Visual Studio 2022 | With "Desktop development with C++" workload |
| CMake 3.28+ | https://cmake.org/download |
| Git | For GLFW (fetched automatically by CMake) |

## Steps

```powershell
# 1. Clone / open project
cd C:\Users\Steven\Projects\RTPT

# 2. Create build directory
mkdir build
cd build

# 3. Configure — set OPTIX_ROOT to your install path
cmake .. -G "Visual Studio 17 2022" -A x64 `
    -DOPTIX_ROOT="C:\ProgramData\NVIDIA Corporation\OptiX SDK 8.1.0"

# 4. Build Release
cmake --build . --config Release --parallel

# 5. Run
.\Release\rtpt.exe
```

## Controls

| Key | Action |
|-----|--------|
| `SPACE` | Pause/resume camera |
| `ESC` / `Q` | Quit |

## What you're seeing

A **nature-themed Cornell box** rendered with full **bidirectional path tracing**:

- **Floor**: mossy stone (subsurface diffuse)
- **Walls**: bark (left), moss-stone (right), wet rock face (back, GGX specular)  
- **Ceiling**: dark bark
- **Water pool**: glass/dielectric BSDF (IOR 1.33)
- **Rocks**: rough conductor (wet granite)
- **Ferns**: subsurface leaf material
- **Canopy lights**: 8 emissive panels near ceiling (dappled forest light)
- **Fireflies**: 5 small point-like emitters (yellow-green)
- **Sky/Sun**: directional sun with angular disc + golden-hour gradient

The camera does a slow continuous arc (like a CS:S benchmark loop). Accumulation
resets whenever the camera moves, so samples build up between keyframes.

## Tuning for maximum GPU load

Edit these constants in `src/main.cpp`:

```cpp
static constexpr int SPP        = 4;   // ↑ more samples per frame
static constexpr int MAX_DEPTH  = 12;  // ↑ longer paths
static constexpr int LIGHT_SUB_DEPTH = 6; // ↑ more light subpath vertices
```

And in `shaders/optix_programs.cu`, increasing `cam_len` / `light_len` array
sizes (currently 16/8) allows even deeper paths at the cost of register pressure.

## Expected performance (RTX 5080, 1920×1080)

At default settings (SPP=2, depth=8): ~15–30 FPS, GPU utilization >95%.
At SPP=4, depth=12: ~5–12 FPS, GPU pegged near TDP.
