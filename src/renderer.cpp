#include "renderer.h"
#include "shared.h"
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

// OptiX-IR blob embedded by cmake/embed_ptx.cmake at build time
#include "ptx_embedded.h"  // defines: g_optixir_data[], g_optixir_size

// ── SBT record templates ───────────────────────────────────────────────────────
template<typename T>
struct SbtRecord {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
using RaygenRecord   = SbtRecord<int>;            // no extra data
using MissRecord     = SbtRecord<MissData>;
using HitGroupRecord = SbtRecord<HitGroupData>;

// ── OptiX log callback ─────────────────────────────────────────────────────────
static void optix_log_cb(unsigned int level, const char* tag, const char* msg, void*){
    if(level <= 2) fprintf(stderr,"[OptiX][%s] %s\n", tag, msg);
}

// ── Constructor ────────────────────────────────────────────────────────────────
Renderer::Renderer(int w, int h) : width(w), height(h) {
    CUDA_CHECK(cudaStreamCreate(&m_stream));

    size_t accum_bytes   = w * h * sizeof(AccumPixel);
    size_t display_bytes = w * h * sizeof(uchar4);
    size_t hdr_bytes     = w * h * sizeof(float4);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_accum_buffer),   accum_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_display_buffer), display_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hdr_resolved),   hdr_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hdr_denoised),   hdr_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_aov_albedo),     hdr_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_aov_normal),     hdr_bytes));
    CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(d_accum_buffer), 0, accum_bytes));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_launch_params), sizeof(LaunchParams)));

    init_optix();
    create_pipeline();
    create_denoiser();
}

Renderer::~Renderer(){
    if(m_denoiser) optixDenoiserDestroy(m_denoiser);
    if(m_pipeline) optixPipelineDestroy(m_pipeline);
    if(m_module)   optixModuleDestroy(m_module);
    if(m_ctx)      optixDeviceContextDestroy(m_ctx);
    cudaFree(reinterpret_cast<void*>(d_accum_buffer));
    cudaFree(reinterpret_cast<void*>(d_display_buffer));
    cudaFree(reinterpret_cast<void*>(d_hdr_resolved));
    cudaFree(reinterpret_cast<void*>(d_hdr_denoised));
    cudaFree(reinterpret_cast<void*>(d_aov_albedo));
    cudaFree(reinterpret_cast<void*>(d_aov_normal));
    cudaFree(reinterpret_cast<void*>(d_launch_params));
    cudaFree(reinterpret_cast<void*>(d_sbt_raygen));
    cudaFree(reinterpret_cast<void*>(d_sbt_miss));
    cudaFree(reinterpret_cast<void*>(d_sbt_hitgroup));
    cudaFree(reinterpret_cast<void*>(d_accel_output));
    cudaFree(reinterpret_cast<void*>(d_denoiser_state));
    cudaFree(reinterpret_cast<void*>(d_denoiser_scratch));
}

// ── init_optix ─────────────────────────────────────────────────────────────────
void Renderer::init_optix(){
    CUDA_CHECK(cudaFree(nullptr)); // force context creation

    CUcontext cu_ctx = nullptr; // use current context
    OPTIX_CHECK(optixInit());
    OptixDeviceContextOptions opts = {};
    opts.logCallbackFunction       = &optix_log_cb;
    opts.logCallbackLevel          = 4;
    opts.validationMode            = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
    OPTIX_CHECK(optixDeviceContextCreate(cu_ctx, &opts, &m_ctx));
}

// ── create_pipeline ────────────────────────────────────────────────────────────
void Renderer::create_pipeline(){
    // Module compile options
    OptixModuleCompileOptions mod_opts = {};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel         = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mod_opts.debugLevel       = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    // Pipeline compile options
    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.usesMotionBlur                   = false;
    pipe_opts.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues                 = 2;   // lo + hi pointer
    pipe_opts.numAttributeValues               = 2;   // barycentrics
    pipe_opts.exceptionFlags                   =
        OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW |
        OPTIX_EXCEPTION_FLAG_TRACE_DEPTH    |
        OPTIX_EXCEPTION_FLAG_USER;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.usesPrimitiveTypeFlags           = (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char   log[4096]; size_t log_size = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(
        m_ctx,
        &mod_opts,
        &pipe_opts,
        reinterpret_cast<const char*>(g_optixir_data), g_optixir_size,
        log, &log_size,
        &m_module
    ));
    if(log_size > 1) fprintf(stdout,"Module log:\n%s\n",log);

    // Program groups
    OptixProgramGroupOptions pg_opts = {};

    // Raygen
    OptixProgramGroupDesc rg_desc = {};
    rg_desc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module            = m_module;
    rg_desc.raygen.entryFunctionName = "__raygen__bdpt";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(m_ctx,&rg_desc,1,&pg_opts,log,&log_size,&m_raygen_pg));

    // Miss — radiance
    OptixProgramGroupDesc miss_desc[2] = {};
    miss_desc[0].kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
    miss_desc[0].miss.module            = m_module;
    miss_desc[0].miss.entryFunctionName = "__miss__radiance";
    // Miss — shadow
    miss_desc[1].kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
    miss_desc[1].miss.module            = m_module;
    miss_desc[1].miss.entryFunctionName = "__miss__shadow";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(m_ctx,miss_desc,2,&pg_opts,log,&log_size,m_miss_pg));

    // Hit groups — radiance
    OptixProgramGroupDesc hit_desc[2] = {};
    hit_desc[0].kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hit_desc[0].hitgroup.moduleCH            = m_module;
    hit_desc[0].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
    // Hit groups — shadow
    hit_desc[1].kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hit_desc[1].hitgroup.moduleCH            = m_module;
    hit_desc[1].hitgroup.entryFunctionNameCH = "__closesthit__shadow";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(m_ctx,hit_desc,2,&pg_opts,log,&log_size,m_hit_pg));

    // Link pipeline
    OptixProgramGroup all_pgs[] = { m_raygen_pg, m_miss_pg[0], m_miss_pg[1],
                                     m_hit_pg[0], m_hit_pg[1] };
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 4;
    log_size = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(
        m_ctx, &pipe_opts, &link_opts,
        all_pgs, (unsigned int)(sizeof(all_pgs)/sizeof(all_pgs[0])),
        log, &log_size,
        &m_pipeline
    ));
    if(log_size > 1) fprintf(stdout,"Pipeline log:\n%s\n",log);

    // Stack sizes
    OptixStackSizes ss = {};
    for(auto& pg : all_pgs){
        OptixStackSizes s2;
        optixProgramGroupGetStackSize(pg,&s2,m_pipeline);
        ss.cssRG  = std::max(ss.cssRG,  s2.cssRG);
        ss.cssMS  = std::max(ss.cssMS,  s2.cssMS);
        ss.cssCH  = std::max(ss.cssCH,  s2.cssCH);
        ss.cssAH  = std::max(ss.cssAH,  s2.cssAH);
        ss.cssIS  = std::max(ss.cssIS,  s2.cssIS);
        ss.cssCC  = std::max(ss.cssCC,  s2.cssCC);
        ss.dssDC  = std::max(ss.dssDC,  s2.dssDC);
    }
    OPTIX_CHECK(optixPipelineSetStackSize(
        m_pipeline,
        ss.dssDC,
        ss.cssCC,
        ss.cssRG + ss.cssMS + ss.cssCH + ss.cssAH + ss.cssIS,
        1
    ));
}

// ── set_scene ──────────────────────────────────────────────────────────────────
void Renderer::set_scene(const std::vector<GpuMesh>& meshes){
    build_accel(meshes);
    build_sbt(meshes);
}

void Renderer::build_accel(const std::vector<GpuMesh>& meshes){
    std::vector<OptixBuildInput> build_inputs(meshes.size());
    std::vector<unsigned int>    flags(meshes.size(), OPTIX_GEOMETRY_FLAG_NONE);

    for(size_t i=0; i<meshes.size(); ++i){
        auto& bi = build_inputs[i];
        bi = {};
        bi.type                          = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat    = OPTIX_VERTEX_FORMAT_FLOAT3;
        bi.triangleArray.numVertices     = meshes[i].num_verts;
        bi.triangleArray.vertexBuffers   = &meshes[i].d_vertices;
        bi.triangleArray.indexFormat     = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        bi.triangleArray.numIndexTriplets= meshes[i].num_tris;
        bi.triangleArray.indexBuffer     = meshes[i].d_indices;
        bi.triangleArray.flags           = &flags[i];
        bi.triangleArray.numSbtRecords   = 1;
        bi.triangleArray.sbtIndexOffsetBuffer    = 0;
        bi.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(unsigned int);
        bi.triangleArray.sbtIndexOffsetStrideInBytes = 0;
    }

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(m_ctx,&accel_opts,
        build_inputs.data(),(unsigned int)build_inputs.size(),&sizes));

    CUdeviceptr d_temp, d_output, d_compact_size;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp),         sizes.tempSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_output),       sizes.outputSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_compact_size), sizeof(size_t)));

    OptixAccelEmitDesc emit = {};
    emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = d_compact_size;

    OPTIX_CHECK(optixAccelBuild(m_ctx, m_stream,
        &accel_opts,
        build_inputs.data(), (unsigned int)build_inputs.size(),
        d_temp, sizes.tempSizeInBytes,
        d_output, sizes.outputSizeInBytes,
        &m_scene_handle, &emit, 1
    ));
    CUDA_CHECK(cudaStreamSynchronize(m_stream));
    cudaFree(reinterpret_cast<void*>(d_temp));

    // Compact
    size_t compact_size;
    CUDA_CHECK(cudaMemcpy(&compact_size, reinterpret_cast<void*>(d_compact_size),
                          sizeof(size_t), cudaMemcpyDeviceToHost));
    cudaFree(reinterpret_cast<void*>(d_compact_size));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_accel_output), compact_size));
    OPTIX_CHECK(optixAccelCompact(m_ctx, m_stream,
        m_scene_handle, d_accel_output, compact_size, &m_scene_handle));
    CUDA_CHECK(cudaStreamSynchronize(m_stream));
    cudaFree(reinterpret_cast<void*>(d_output));
}

void Renderer::build_sbt(const std::vector<GpuMesh>& meshes){
    // Raygen
    RaygenRecord rg_rec{};
    OPTIX_CHECK(optixSbtRecordPackHeader(m_raygen_pg, &rg_rec));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sbt_raygen), sizeof(rg_rec)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_sbt_raygen), &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice));

    // Miss
    MissRecord miss_recs[2]{};
    OPTIX_CHECK(optixSbtRecordPackHeader(m_miss_pg[0], &miss_recs[0]));
    OPTIX_CHECK(optixSbtRecordPackHeader(m_miss_pg[1], &miss_recs[1]));
    // Sky data will be passed via LaunchParams, MissRecord data unused for sky
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sbt_miss), 2*sizeof(MissRecord)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_sbt_miss), miss_recs, 2*sizeof(MissRecord), cudaMemcpyHostToDevice));

    // Hit groups — 2 per mesh (ray type 0=radiance, 1=shadow)
    size_t hit_count = meshes.size() * 2;
    std::vector<HitGroupRecord> hit_recs(hit_count);
    for(size_t i=0; i<meshes.size(); ++i){
        // Radiance hit
        OPTIX_CHECK(optixSbtRecordPackHeader(m_hit_pg[0], &hit_recs[i*2+0]));
        hit_recs[i*2+0].data.vertices = reinterpret_cast<float3*>(meshes[i].d_vertices);
        hit_recs[i*2+0].data.indices  = reinterpret_cast<uint3*> (meshes[i].d_indices);
        hit_recs[i*2+0].data.normals  = reinterpret_cast<float3*>(meshes[i].d_normals);
        hit_recs[i*2+0].data.uvs      = reinterpret_cast<float2*>(meshes[i].d_uvs);
        hit_recs[i*2+0].data.material = meshes[i].material;
        // Shadow hit
        OPTIX_CHECK(optixSbtRecordPackHeader(m_hit_pg[1], &hit_recs[i*2+1]));
        hit_recs[i*2+1].data = hit_recs[i*2+0].data;
    }
    size_t hit_bytes = hit_count * sizeof(HitGroupRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sbt_hitgroup), hit_bytes));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_sbt_hitgroup), hit_recs.data(), hit_bytes, cudaMemcpyHostToDevice));

    m_sbt.raygenRecord                = d_sbt_raygen;
    m_sbt.missRecordBase              = d_sbt_miss;
    m_sbt.missRecordStrideInBytes     = sizeof(MissRecord);
    m_sbt.missRecordCount             = 2;
    m_sbt.hitgroupRecordBase          = d_sbt_hitgroup;
    m_sbt.hitgroupRecordStrideInBytes = sizeof(HitGroupRecord);
    m_sbt.hitgroupRecordCount         = (unsigned int)hit_count;
}

// ── create_denoiser ────────────────────────────────────────────────────────────
void Renderer::create_denoiser(){
    OptixDenoiserOptions opts = {};
    opts.guideAlbedo  = 1;      // primary-hit base color
    opts.guideNormal  = 1;      // primary-hit world normal
    opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    OPTIX_CHECK(optixDenoiserCreate(m_ctx, OPTIX_DENOISER_MODEL_KIND_HDR, &opts, &m_denoiser));

    OptixDenoiserSizes sizes = {};
    OPTIX_CHECK(optixDenoiserComputeMemoryResources(m_denoiser,
        (unsigned)width, (unsigned)height, &sizes));
    m_denoiser_state_size   = sizes.stateSizeInBytes;
    m_denoiser_scratch_size = sizes.withoutOverlapScratchSizeInBytes;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_denoiser_state),   m_denoiser_state_size));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_denoiser_scratch), m_denoiser_scratch_size));

    OPTIX_CHECK(optixDenoiserSetup(m_denoiser, m_stream,
        (unsigned)width, (unsigned)height,
        d_denoiser_state,   m_denoiser_state_size,
        d_denoiser_scratch, m_denoiser_scratch_size));
}

// ── render_frame ───────────────────────────────────────────────────────────────
void Renderer::render_frame(const LaunchParams& host_params){
    LaunchParams p = host_params;
    p.accum_buffer   = reinterpret_cast<AccumPixel*>(d_accum_buffer);
    p.hdr_resolved   = reinterpret_cast<float4*>(d_hdr_resolved);
    p.aov_albedo     = reinterpret_cast<float4*>(d_aov_albedo);
    p.aov_normal     = reinterpret_cast<float4*>(d_aov_normal);
    p.display_buffer = reinterpret_cast<uchar4*>(d_display_buffer);
    p.scene_handle   = m_scene_handle;
    p.frame_index    = m_frame_index++;
    p.rng_seed       = (unsigned int)(p.frame_index * 1973u + 9277u);

    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_launch_params), &p,
                               sizeof(LaunchParams), cudaMemcpyHostToDevice, m_stream));

    // 1. Path-trace into accum + hdr_resolved
    OPTIX_CHECK(optixLaunch(m_pipeline, m_stream,
        d_launch_params, sizeof(LaunchParams),
        &m_sbt,
        (unsigned int)width, (unsigned int)height, 1
    ));

    // 2. Denoise hdr_resolved -> hdr_denoised
    OptixImage2D layer_in = {};
    layer_in.data               = d_hdr_resolved;
    layer_in.width              = (unsigned)width;
    layer_in.height             = (unsigned)height;
    layer_in.rowStrideInBytes   = (unsigned)(width * sizeof(float4));
    layer_in.pixelStrideInBytes = (unsigned)sizeof(float4);
    layer_in.format             = OPTIX_PIXEL_FORMAT_FLOAT4;

    OptixImage2D layer_out = layer_in;
    layer_out.data = d_hdr_denoised;

    OptixDenoiserLayer layer = {};
    layer.input  = layer_in;
    layer.output = layer_out;

    // Guide layers: albedo + normal AOVs share format/stride with the HDR layer
    OptixImage2D albedo_img = layer_in; albedo_img.data = d_aov_albedo;
    OptixImage2D normal_img = layer_in; normal_img.data = d_aov_normal;

    OptixDenoiserGuideLayer guide = {};
    guide.albedo = albedo_img;
    guide.normal = normal_img;
    OptixDenoiserParams dn_params = {};
    dn_params.blendFactor      = 0.f;    // 0 = fully denoised, 1 = passthrough
    dn_params.hdrIntensity     = 0;      // optional auto-exposure buffer
    dn_params.hdrAverageColor  = 0;

    OPTIX_CHECK(optixDenoiserInvoke(m_denoiser, m_stream, &dn_params,
        d_denoiser_state, m_denoiser_state_size,
        &guide, &layer, 1,
        0, 0,
        d_denoiser_scratch, m_denoiser_scratch_size));

    // 3. Tonemap hdr_denoised -> display_buffer (uchar4)
    launch_tonemap(reinterpret_cast<const float4*>(d_hdr_denoised),
                   reinterpret_cast<uchar4*>(d_display_buffer),
                   width, height, m_stream);

    CUDA_CHECK(cudaStreamSynchronize(m_stream));
}

void Renderer::reset_accumulation(){
    CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(d_accum_buffer), 0,
                          width*height*sizeof(AccumPixel)));
    m_frame_index = 0;
}
