#pragma once
#include <optix.h>
#include <cuda_runtime.h>
#include <vector_types.h>

// ── Math helpers (device + host) ───────────────────────────────────────────────
#ifndef M_PIf
#define M_PIf 3.14159265358979323846f
#endif
#define INV_PI  (1.0f / M_PIf)
#define INV_2PI (0.5f / M_PIf)

// ── Material types ─────────────────────────────────────────────────────────────
enum class MatType : unsigned int {
    Diffuse      = 0,
    Conductor    = 1,   // mirror-like metal
    Dielectric   = 2,   // glass / water
    Emitter      = 3,   // area light
    Subsurface   = 4,   // layered diffuse (fern leaves, bark)
};

struct Material {
    float3   albedo;        // base color / reflectance
    float3   emission;      // emitted radiance (non-zero for Emitter)
    float    roughness;     // GGX alpha for Conductor
    float    ior;           // index of refraction for Dielectric
    float    subsurface;    // blend weight for Subsurface mat
    MatType  type;
};

// ── Geometry hit record (SBT data) ────────────────────────────────────────────
struct HitGroupData {
    float3*   vertices;
    uint3*    indices;
    float3*   normals;
    float2*   uvs;
    Material  material;
};

// ── Miss program data ──────────────────────────────────────────────────────────
struct MissData {
    float3 sky_color;
    float3 horizon_color;
    float3 sun_dir;
    float3 sun_color;
    float  sun_angular_radius;   // radians
};

// ── BDPT vertex (shared between subpaths) ─────────────────────────────────────
struct PathVertex {
    float3   pos;
    float3   normal;
    float3   throughput;    // accumulated weight to this vertex
    float    pdf_fwd;       // solid-angle PDF of sampling this vertex forward
    float    pdf_bwd;       // reverse PDF (filled in during connection)
    Material mat;
    bool     is_light;
    bool     is_camera;
    bool     on_surface;
};

// ── Per-pixel BDPT accumulation buffer ────────────────────────────────────────
struct AccumPixel {
    float4 color;   // .xyz = RGB sum, .w = sample count
};

// ── Launch parameters (uploaded once per frame) ───────────────────────────────
struct LaunchParams {
    // Output
    AccumPixel*  accum_buffer;
    float4*      hdr_resolved;     // resolved running-mean HDR (input to denoiser)
    float4*      aov_albedo;       // primary-hit base color    (denoiser guide)
    float4*      aov_normal;       // primary-hit world normal  (denoiser guide)
    uchar4*      display_buffer;   // RGBA8 for OpenGL (written by tonemap kernel)
    int          width;
    int          height;
    int          frame_index;      // monotonically increasing

    // Camera
    float3  cam_pos;
    float3  cam_dir;       // normalized forward
    float3  cam_up;
    float3  cam_right;
    float   cam_fov_tan;   // tan(fov/2)

    // BDPT settings
    int     max_depth;         // max total path length
    int     light_subpath_len; // how many vertices to trace from light
    int     samples_per_pixel; // per frame accumulation budget

    // Scene
    OptixTraversableHandle scene_handle;

    // Sky / lighting
    MissData sky;

    // RNG seed
    unsigned int rng_seed;
};
