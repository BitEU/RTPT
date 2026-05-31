// OptiX device programs: ray generation (BDPT), closest-hit, miss
// Compiled to PTX and embedded into the host binary.

#include <optix.h>
#include <optix_device.h>
#include "shared.h"
#include "math_util.h"

// ── Globals injected by OptiX ──────────────────────────────────────────────────
extern "C" { __constant__ LaunchParams params; }

// ── Payload helpers ────────────────────────────────────────────────────────────
// We pack two 32-bit registers to pass a pointer to a hit record struct.
struct HitPayload {
    float3   pos;
    float3   normal;
    float3   geom_normal;
    Material mat;
    float    t;
    bool     hit;
};

__device__ unsigned int ptr_lo(void* p){ return (unsigned int)((unsigned long long)p & 0xFFFFFFFF); }
__device__ unsigned int ptr_hi(void* p){ return (unsigned int)((unsigned long long)p >> 32); }
__device__ HitPayload*  ptr_from(unsigned int lo, unsigned int hi){
    return reinterpret_cast<HitPayload*>((unsigned long long)lo | ((unsigned long long)hi<<32));
}

// ── Trace wrapper ──────────────────────────────────────────────────────────────
__device__ HitPayload trace(float3 origin, float3 dir, float tmin=1e-4f, float tmax=1e30f){
    HitPayload pay{};
    pay.hit = false;
    unsigned int lo = ptr_lo(&pay), hi = ptr_hi(&pay);
    optixTrace(
        params.scene_handle,
        origin, dir,
        tmin, tmax, 0.f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,
        0, 2, 0,   // SBT offset (ray type 0=radiance), stride 2 (radiance+shadow per mesh), miss 0
        lo, hi
    );
    return pay;
}

// Shadow ray — returns true if occluded
__device__ bool occluded(float3 origin, float3 target){
    float3 dir = target - origin;
    float dist = length(dir) - 2e-4f;
    dir = normalize(dir);
    unsigned int vis = 0;
    optixTrace(
        params.scene_handle,
        origin, dir,
        1e-4f, dist, 0.f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        1, 2, 1,   // SBT offset 1 (shadow), stride 2, miss 1 (shadow miss)
        vis
    );
    return vis == 0; // 0 means miss program NOT called → hit something → occluded
}

// ── BSDF evaluation ────────────────────────────────────────────────────────────
// All directions in local shading frame (z = normal).
__device__ float3 bsdf_eval(const Material& mat, float3 wi, float3 wo){
    float cos_o = wo.z;
    if(cos_o <= 0.f) return {0,0,0};

    switch(mat.type){
    case MatType::Diffuse:
    case MatType::Subsurface:
        return mat.albedo * INV_PI;

    case MatType::Conductor: {
        // GGX specular
        float alpha = fmaxf(mat.roughness*mat.roughness, 0.001f);
        float3 wh = normalize(wi+wo);
        if(wh.z<=0.f) return {0,0,0};
        float D = ggx_ndf(wh, alpha);
        float G = ggx_smith_g1(wi,alpha)*ggx_smith_g1(wo,alpha);
        float F = fresnel_schlick(fmaxf(dot(wi,wh),0.f), 1.5f);
        float denom = 4.f*fabsf(wi.z)*fabsf(wo.z)+1e-7f;
        return mat.albedo * (D*G*F/denom);
    }
    case MatType::Dielectric:
        // Evaluated at sample time, not here
        return {0,0,0};
    default:
        return {0,0,0};
    }
}

__device__ float bsdf_pdf(const Material& mat, float3 wi, float3 wo){
    float cos_o = wo.z;
    if(cos_o<=0.f) return 0.f;
    switch(mat.type){
    case MatType::Diffuse:
    case MatType::Subsurface:
        return cos_o * INV_PI;
    case MatType::Conductor: {
        float alpha = fmaxf(mat.roughness*mat.roughness, 0.001f);
        float3 wh = normalize(wi+wo);
        if(wh.z<=0.f) return 0.f;
        return ggx_ndf(wh,alpha)*wh.z/(4.f*fabsf(dot(wi,wh))+1e-7f);
    }
    default: return 0.f;
    }
}

// Sample BSDF, return sampled direction (local frame) and update throughput
__device__ float3 bsdf_sample(const Material& mat, float3 wi, PCG& rng,
                               float3& throughput, float& pdf_out){
    switch(mat.type){
    case MatType::Diffuse:
    case MatType::Subsurface: {
        float3 wo = sample_cosine_hemisphere(rng.f32x2());
        pdf_out   = wo.z * INV_PI;
        throughput *= mat.albedo; // cosine cancels with pdf
        return wo;
    }
    case MatType::Conductor: {
        float alpha = fmaxf(mat.roughness*mat.roughness, 0.001f);
        float3 wh = sample_ggx(rng.f32x2(), alpha);
        float3 wo = reflect(-wi, wh);
        if(wo.z<=0.f){ pdf_out=0.f; return {0,0,1}; }
        float D = ggx_ndf(wh,alpha);
        float G = ggx_smith_g1(wi,alpha)*ggx_smith_g1(wo,alpha);
        float F = fresnel_schlick(fmaxf(dot(wi,wh),0.f),1.5f);
        pdf_out   = D*wh.z/(4.f*fabsf(dot(wi,wh))+1e-7f);
        float3 f  = mat.albedo*(D*G*F/(4.f*fabsf(wi.z)*fabsf(wo.z)+1e-7f));
        throughput *= f * fabsf(wo.z) / (pdf_out+1e-10f);
        return wo;
    }
    case MatType::Dielectric: {
        float cos_i = wi.z;
        bool  entering = cos_i>0.f;
        float eta = entering ? (1.f/mat.ior) : mat.ior;
        float3 n  = entering ? make_float3(0,0,1) : make_float3(0,0,-1);
        float F   = fresnel_schlick(fabsf(cos_i), mat.ior);
        float3 wo;
        if(rng.f32() < F){
            wo = reflect(-wi,n);
        } else {
            if(!refract(-wi,n,eta,wo)) wo = reflect(-wi,n);
        }
        pdf_out = 1.f; // delta distribution
        throughput *= mat.albedo;
        return normalize(wo);
    }
    default:
        pdf_out=0.f; return {0,0,1};
    }
}

// ── Build light subpath ────────────────────────────────────────────────────────
// Returns number of valid vertices written into `verts`.
// `light_pos` and `light_emission` come from the scene's emissive geometry
// or the sky sun.  We sample a random emitter from the ones the host registered.

struct EmitterSample { float3 pos; float3 normal; float3 Le; float pdf; };

// The host passes an emitter list via a device pointer in LaunchParams
// For simplicity we embed the emitter sampling inline (the host fills
// params.sky with a powerful directional sun, and the mesh lights are
// the emissive hit-group triangles; we sample by tracing from a bbox).

__device__ EmitterSample sample_emitter(PCG& rng){
    // We use the sun as the primary emitter here.
    // A proper implementation would also importance-sample mesh lights.
    EmitterSample s;
    float3 sun = normalize(params.sky.sun_dir);
    // Sample a cone around sun direction
    float r = params.sky.sun_angular_radius;
    float xi1 = rng.f32(), xi2 = rng.f32();
    float cos_max = cosf(r);
    float cos_t   = 1.f - xi1*(1.f-cos_max);
    float sin_t   = sqrtf(fmaxf(0.f,1.f-cos_t*cos_t));
    float phi     = 2.f*M_PIf*xi2;
    ONB onb; onb.build(sun);
    float3 dir = onb.local({cosf(phi)*sin_t, sinf(phi)*sin_t, cos_t});
    // Pretend a far-away disc at distance 1e6
    s.pos    = params.cam_pos - dir*1e6f;
    s.normal = dir;
    s.Le     = params.sky.sun_color;
    s.pdf    = 1.f/( 2.f*M_PIf*(1.f-cos_max) );
    return s;
}

// ── Ray generation program ────────────────────────────────────────────────────
extern "C" __global__ void __raygen__bdpt(){
    const int ix = optixGetLaunchIndex().x;
    const int iy = optixGetLaunchIndex().y;
    if(ix>=params.width || iy>=params.height) return;

    const int pixel_idx = iy*params.width + ix;

    // Per-pixel RNG seeded by frame + pixel
    PCG rng;
    rng.seed((unsigned long long)params.rng_seed * 1000003ULL
             + (unsigned long long)pixel_idx * 65537ULL);

    float3 L = {0,0,0};

    // Denoiser-guide AOVs (written from the FIRST sample's primary hit only).
    float3 aov_albedo_val = {0,0,0};
    float3 aov_normal_val = {0,0,0};
    bool   aov_written    = false;

    for(int s=0; s<params.samples_per_pixel; ++s){
        // ── Camera ray ─────────────────────────────────────────────────────
        float jx = (float)ix + rng.f32();
        float jy = (float)iy + rng.f32();
        float u  = (2.f*jx/(float)params.width  - 1.f) * params.cam_fov_tan
                   * ((float)params.width/(float)params.height);
        float v  = (1.f - 2.f*jy/(float)params.height) * params.cam_fov_tan;

        float3 ray_origin = params.cam_pos;
        float3 ray_dir    = normalize(params.cam_dir + u*params.cam_right + v*params.cam_up);

        // ── Build camera subpath ────────────────────────────────────────────
        const int MAX_DEPTH = params.max_depth;
        PathVertex cam_path[16];
        int cam_len = 0;

        {
            PathVertex& cv  = cam_path[cam_len++];
            cv.pos          = ray_origin;
            cv.normal       = params.cam_dir;
            cv.throughput   = {1,1,1};
            cv.is_camera    = true;
            cv.is_light     = false;
            cv.on_surface   = false;
            cv.pdf_fwd      = 1.f;
        }

        float3 cur_origin    = ray_origin;
        float3 cur_dir       = ray_dir;
        float3 cur_throughput= {1,1,1};

        for(int depth=0; depth<MAX_DEPTH && cam_len<16; ++depth){
            HitPayload pay = trace(cur_origin, cur_dir);
            if(!pay.hit){
                // Primary-ray miss: record sky color as albedo, zero normal
                if(depth==0 && !aov_written){
                    aov_albedo_val = params.sky.horizon_color;
                    aov_normal_val = {0,0,0};
                    aov_written    = true;
                }
                break;
            }

            // First primary hit: capture AOV guides for the denoiser
            if(depth==0 && !aov_written){
                aov_albedo_val = (pay.mat.type == MatType::Emitter)
                                 ? clamp3(pay.mat.emission * 0.1f, 0.f, 1.f)
                                 : pay.mat.albedo;
                aov_normal_val = pay.normal;
                aov_written    = true;
            }

            PathVertex& cv = cam_path[cam_len++];
            cv.pos       = pay.pos;
            cv.normal    = pay.normal;
            cv.mat       = pay.mat;
            cv.is_camera = false;
            cv.is_light  = (pay.mat.type == MatType::Emitter);
            cv.on_surface= true;
            cv.throughput= cur_throughput;

            // Emitter hit — collect direct Le
            if(cv.is_light){
                // Only count if not t==1 (we'll handle that via connection)
                L += cur_throughput * pay.mat.emission;
                break;
            }

            // Russian roulette
            float survive = clampf(fmaxf(cur_throughput.x,
                                   fmaxf(cur_throughput.y,cur_throughput.z)), 0.01f, 0.99f);
            if(depth>3 && rng.f32()>survive) break;
            if(depth>3) cur_throughput *= 1.f/survive;

            // Sample BSDF
            ONB onb; onb.build(cv.normal);
            float3 wi_local = onb.local(-cur_dir); // incoming in local frame
            // flip to local-space incoming (towards surface)
            wi_local = {dot(-cur_dir,onb.u), dot(-cur_dir,onb.v), dot(-cur_dir,onb.w)};
            float pdf_bsdf;
            float3 wo_local = bsdf_sample(cv.mat, wi_local, rng, cur_throughput, pdf_bsdf);
            if(pdf_bsdf < 1e-10f) break;

            float3 wo_world = onb.u*wo_local.x + onb.v*wo_local.y + onb.w*wo_local.z;
            cur_origin = pay.pos + pay.normal*1e-4f;
            cur_dir    = normalize(wo_world);
            cv.pdf_fwd = pdf_bsdf;
        }

        // ── Direct light connection (s=1 BDPT: connect last cam vertex to light) ──
        if(cam_len >= 2){
            const PathVertex& last = cam_path[cam_len-1];
            if(!last.is_light && last.on_surface){
                EmitterSample es = sample_emitter(rng);
                float3 to_light  = es.pos - last.pos;
                float  dist2     = dot(to_light,to_light);
                float3 to_light_n= to_light/sqrtf(dist2);
                float  cos_surf  = dot(last.normal, to_light_n);
                if(cos_surf > 0.f && !occluded(last.pos + last.normal*1e-4f, es.pos)){
                    ONB onb; onb.build(last.normal);
                    float3 wi_l = { dot(-cur_dir,onb.u),dot(-cur_dir,onb.v),dot(-cur_dir,onb.w) };
                    float3 wo_l = { dot(to_light_n,onb.u),dot(to_light_n,onb.v),dot(to_light_n,onb.w) };
                    float3 f    = bsdf_eval(last.mat, wi_l, wo_l);
                    float  G    = cos_surf / dist2;
                    float3 contrib = last.throughput * f * G * es.Le / (es.pdf + 1e-10f);
                    L += clamp3(contrib, 0.f, 50.f);
                }
            }
        }

        // ── Build light subpath and connect to camera subpath ──────────────
        // (t vertices from light, connect each to each camera vertex)
        {
            EmitterSample es = sample_emitter(rng);
            float3 lp_origin = es.pos + es.normal*1e-4f;
            // Sample direction from light (cosine weighted)
            ONB light_onb; light_onb.build(es.normal);
            float3 ld_local  = sample_cosine_hemisphere(rng.f32x2());
            float3 lp_dir    = normalize(light_onb.u*ld_local.x
                                       + light_onb.v*ld_local.y
                                       + light_onb.w*ld_local.z);
            float3 lp_thru   = es.Le * ld_local.z * INV_PI / (es.pdf + 1e-10f);

            PathVertex light_path[8];
            int light_len = 0;
            {
                PathVertex& lv = light_path[light_len++];
                lv.pos        = es.pos;
                lv.normal     = es.normal;
                lv.throughput = lp_thru;
                lv.is_light   = true;
                lv.is_camera  = false;
                lv.on_surface = true;
            }

            float3 l_origin = lp_origin;
            float3 l_dir    = lp_dir;
            float3 l_thru   = lp_thru;

            int light_depth_cap = min(params.light_subpath_len, 7);
            for(int depth=0; depth<light_depth_cap && light_len<8; ++depth){
                HitPayload pay = trace(l_origin, l_dir);
                if(!pay.hit || pay.mat.type==MatType::Emitter) break;

                PathVertex& lv = light_path[light_len++];
                lv.pos       = pay.pos;
                lv.normal    = pay.normal;
                lv.mat       = pay.mat;
                lv.is_light  = false;
                lv.is_camera = false;
                lv.on_surface= true;
                lv.throughput= l_thru;

                // Try connecting this light vertex to each camera subpath vertex
                for(int ci=1; ci<cam_len; ++ci){
                    const PathVertex& cv = cam_path[ci];
                    if(!cv.on_surface || cv.is_light) continue;

                    float3 connect    = cv.pos - lv.pos;
                    float  dist2      = dot(connect,connect);
                    float3 connect_n  = connect/sqrtf(dist2);

                    float cos_l = dot(lv.normal, connect_n);
                    float cos_c = dot(cv.normal, -connect_n);
                    if(cos_l<=0.f || cos_c<=0.f) continue;
                    if(occluded(lv.pos+lv.normal*1e-4f, cv.pos+cv.normal*1e-4f)) continue;

                    // Light side BSDF
                    ONB lonb; lonb.build(lv.normal);
                    float3 lwi = {dot(-l_dir,lonb.u),dot(-l_dir,lonb.v),dot(-l_dir,lonb.w)};
                    float3 lwo = {dot(connect_n,lonb.u),dot(connect_n,lonb.v),dot(connect_n,lonb.w)};
                    float3 lf  = bsdf_eval(lv.mat, lwi, lwo);

                    // Camera side BSDF (approximate wi as the prev cam direction)
                    float3 cam_prev_dir = ci>1
                        ? normalize(cv.pos - cam_path[ci-1].pos)
                        : params.cam_dir;
                    ONB conb; conb.build(cv.normal);
                    float3 cwi = {dot(-cam_prev_dir,conb.u),dot(-cam_prev_dir,conb.v),dot(-cam_prev_dir,conb.w)};
                    float3 cwo = {dot(-connect_n,conb.u),dot(-connect_n,conb.v),dot(-connect_n,conb.w)};
                    float3 cf  = bsdf_eval(cv.mat, cwi, cwo);

                    float G = cos_l * cos_c / dist2;
                    float3 contrib = lv.throughput * lf * G * cf * cv.throughput;
                    L += clamp3(contrib, 0.f, 50.f);
                }

                // Extend light path
                float survive = clampf(fmaxf(l_thru.x,fmaxf(l_thru.y,l_thru.z)),0.01f,0.99f);
                if(depth>2 && rng.f32()>survive) break;
                if(depth>2) l_thru *= 1.f/survive;

                ONB lonb; lonb.build(pay.normal);
                float3 lwi = {dot(-l_dir,lonb.u),dot(-l_dir,lonb.v),dot(-l_dir,lonb.w)};
                float  lpdf;
                float3 lwo_local = bsdf_sample(pay.mat, lwi, rng, l_thru, lpdf);
                if(lpdf<1e-10f) break;
                float3 lwo_world = lonb.u*lwo_local.x+lonb.v*lwo_local.y+lonb.w*lwo_local.z;
                l_origin = pay.pos + pay.normal*1e-4f;
                l_dir    = normalize(lwo_world);
            }
        }
    } // sample loop

    L = L / (float)params.samples_per_pixel;

    // Accumulate running mean
    AccumPixel& pix = params.accum_buffer[pixel_idx];
    float n = pix.color.w + 1.f;
    float t = 1.f/n;
    pix.color.x = pix.color.x*(1.f-t) + L.x*t;
    pix.color.y = pix.color.y*(1.f-t) + L.y*t;
    pix.color.z = pix.color.z*(1.f-t) + L.z*t;
    pix.color.w = n;

    // Hand off resolved HDR mean to the denoiser stage (run by host on this stream)
    params.hdr_resolved[pixel_idx] = make_float4(pix.color.x, pix.color.y, pix.color.z, 1.f);
    params.aov_albedo [pixel_idx] = make_float4(aov_albedo_val.x, aov_albedo_val.y, aov_albedo_val.z, 0.f);
    params.aov_normal [pixel_idx] = make_float4(aov_normal_val.x, aov_normal_val.y, aov_normal_val.z, 0.f);
}

// ── Closest-hit program ───────────────────────────────────────────────────────
extern "C" __global__ void __closesthit__radiance(){
    unsigned int lo = optixGetPayload_0();
    unsigned int hi = optixGetPayload_1();
    HitPayload* pay = ptr_from(lo, hi);

    pay->hit = true;
    pay->t   = optixGetRayTmax();

    const HitGroupData* data = reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());

    // Interpolate geometry
    const float2 bary = optixGetTriangleBarycentrics();
    const float  b0   = 1.f - bary.x - bary.y;
    const float  b1   = bary.x;
    const float  b2   = bary.y;
    const uint3  tri  = data->indices[optixGetPrimitiveIndex()];

    float3 n0 = data->normals[tri.x];
    float3 n1 = data->normals[tri.y];
    float3 n2 = data->normals[tri.z];
    float3 n  = normalize(b0*n0 + b1*n1 + b2*n2);

    float3 v0 = data->vertices[tri.x];
    float3 v1 = data->vertices[tri.y];
    float3 v2 = data->vertices[tri.z];
    float3 p  = b0*v0 + b1*v1 + b2*v2;

    // Geometric normal for offset
    float3 gn = normalize(cross(v1-v0, v2-v0));

    // Flip normals to face incoming ray
    float3 rd = optixGetWorldRayDirection();
    if(dot(n, rd)>0.f)  n  = -n;
    if(dot(gn,rd)>0.f) gn = -gn;

    pay->pos         = p;
    pay->normal      = n;
    pay->geom_normal = gn;
    pay->mat         = data->material;
}

// ── Shadow closest-hit ────────────────────────────────────────────────────────
extern "C" __global__ void __closesthit__shadow(){
    optixSetPayload_0(0u); // 0 = occluded
}

// ── Miss programs ─────────────────────────────────────────────────────────────
extern "C" __global__ void __miss__radiance(){
    unsigned int lo = optixGetPayload_0();
    unsigned int hi = optixGetPayload_1();
    HitPayload* pay = ptr_from(lo, hi);
    pay->hit = false;

    // Sky gradient + sun disc
    float3 rd  = normalize(optixGetWorldRayDirection());
    float  t   = clampf(rd.y*0.5f+0.5f, 0.f, 1.f);
    float3 sky = lerp(params.sky.horizon_color, params.sky.sky_color, t*t);
    float  sun_dot = dot(rd, normalize(params.sky.sun_dir));
    if(sun_dot > cosf(params.sky.sun_angular_radius)){
        sky = sky + params.sky.sun_color * powf(sun_dot, 1000.f);
    }
    pay->mat.emission = sky;
    pay->mat.type     = MatType::Emitter;
}

extern "C" __global__ void __miss__shadow(){
    optixSetPayload_0(1u); // 1 = not occluded
}
