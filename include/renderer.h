#pragma once
#include <optix.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include "shared.h"

// ── CUDA error macros ──────────────────────────────────────────────────────────
#define CUDA_CHECK(call) do {                                               \
    cudaError_t rc = call;                                                  \
    if(rc != cudaSuccess){                                                  \
        fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,        \
                cudaGetErrorString(rc)); exit(1); }                         \
} while(0)

#define OPTIX_CHECK(call) do {                                              \
    OptixResult rc = call;                                                  \
    if(rc != OPTIX_SUCCESS){                                               \
        fprintf(stderr,"OptiX error %s:%d: %d\n",__FILE__,__LINE__,(int)rc);\
        exit(1); }                                                          \
} while(0)

// ── Mesh uploaded to GPU ───────────────────────────────────────────────────────
struct GpuMesh {
    CUdeviceptr d_vertices = 0;
    CUdeviceptr d_indices  = 0;
    CUdeviceptr d_normals  = 0;
    CUdeviceptr d_uvs      = 0;
    int         num_verts  = 0;
    int         num_tris   = 0;
    Material    material   = {};
};

// ── Main renderer class ────────────────────────────────────────────────────────
class Renderer {
public:
    Renderer(int width, int height);
    ~Renderer();

    // Upload scene meshes and build BVH
    void set_scene(const std::vector<GpuMesh>& meshes);

    // Render one frame; writes to d_display_buffer
    void render_frame(const LaunchParams& params);

    // Reset accumulation (call when camera moves)
    void reset_accumulation();

    CUdeviceptr d_display_buffer = 0;  // RGBA8, width*height uchar4
    CUdeviceptr d_accum_buffer   = 0;  // AccumPixel, width*height
    CUdeviceptr d_hdr_resolved   = 0;  // float4, raygen output (denoiser input)
    CUdeviceptr d_hdr_denoised   = 0;  // float4, denoiser output (tonemap input)
    CUdeviceptr d_aov_albedo     = 0;  // float4, primary-hit base color (denoiser guide)
    CUdeviceptr d_aov_normal     = 0;  // float4, primary-hit world normal (denoiser guide)
    int         width  = 0;
    int         height = 0;

private:
    void init_optix();
    void create_pipeline();
    void build_sbt(const std::vector<GpuMesh>& meshes);
    void build_accel(const std::vector<GpuMesh>& meshes);
    void create_denoiser();

    OptixDeviceContext  m_ctx      = nullptr;
    OptixPipeline       m_pipeline = nullptr;
    OptixModule         m_module   = nullptr;

    OptixProgramGroup   m_raygen_pg  = nullptr;
    OptixProgramGroup   m_miss_pg[2] = {};    // [0]=radiance [1]=shadow
    OptixProgramGroup   m_hit_pg[2]  = {};    // [0]=radiance [1]=shadow

    OptixShaderBindingTable m_sbt = {};
    CUdeviceptr             d_sbt_raygen  = 0;
    CUdeviceptr             d_sbt_miss    = 0;
    CUdeviceptr             d_sbt_hitgroup= 0;

    OptixTraversableHandle  m_scene_handle = 0;
    CUdeviceptr             d_accel_output = 0;

    CUstream m_stream = nullptr;

    CUdeviceptr d_launch_params = 0;
    int         m_frame_index   = 0;

    // OptiX denoiser
    OptixDenoiser  m_denoiser       = nullptr;
    CUdeviceptr    d_denoiser_state = 0;
    CUdeviceptr    d_denoiser_scratch = 0;
    size_t         m_denoiser_state_size   = 0;
    size_t         m_denoiser_scratch_size = 0;
};

// Forward decl for tonemap launcher defined in shaders/tonemap.cu
extern "C" void launch_tonemap(const float4* hdr, uchar4* display,
                               int width, int height, cudaStream_t stream);
