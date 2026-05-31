#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include "shared.h"

// ── float3 operators ───────────────────────────────────────────────────────────
__host__ __device__ inline float3 operator+(float3 a, float3 b){ return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__host__ __device__ inline float3 operator-(float3 a, float3 b){ return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__host__ __device__ inline float3 operator*(float3 a, float3 b){ return {a.x*b.x, a.y*b.y, a.z*b.z}; }
__host__ __device__ inline float3 operator*(float3 a, float  s){ return {a.x*s,   a.y*s,   a.z*s  }; }
__host__ __device__ inline float3 operator*(float  s, float3 a){ return a*s; }
__host__ __device__ inline float3 operator/(float3 a, float  s){ float r=1.f/s; return a*r; }
__host__ __device__ inline float3& operator+=(float3& a,float3 b){ a.x+=b.x;a.y+=b.y;a.z+=b.z; return a; }
__host__ __device__ inline float3& operator*=(float3& a,float  s){ a.x*=s;a.y*=s;a.z*=s; return a; }
__host__ __device__ inline float3& operator*=(float3& a,float3 b){ a.x*=b.x;a.y*=b.y;a.z*=b.z; return a; }
__host__ __device__ inline float3 operator-(float3 a)            { return {-a.x,-a.y,-a.z}; }

__host__ __device__ inline float dot(float3 a,float3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
__host__ __device__ inline float3 cross(float3 a,float3 b){
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
__host__ __device__ inline float  length(float3 a){ return sqrtf(dot(a,a)); }
__host__ __device__ inline float3 normalize(float3 a){ return a/length(a); }
__host__ __device__ inline float3 lerp(float3 a,float3 b,float t){ return a*(1.f-t)+b*t; }
__host__ __device__ inline float  clampf(float v,float lo,float hi){ return fmaxf(lo,fminf(hi,v)); }
__host__ __device__ inline float3 clamp3(float3 v,float lo,float hi){
    return {clampf(v.x,lo,hi),clampf(v.y,lo,hi),clampf(v.z,lo,hi)};
}
__host__ __device__ inline bool   near_zero(float3 v){ return dot(v,v)<1e-14f; }
__host__ __device__ inline float3 reflect(float3 wi,float3 n){ return wi - 2.f*dot(wi,n)*n; }

__host__ __device__ inline bool refract(float3 wi, float3 n, float eta, float3& wt){
    float cos_i = -dot(wi,n);
    float sin2_t = eta*eta*(1.f-cos_i*cos_i);
    if(sin2_t>=1.f) return false; // TIR
    float cos_t = sqrtf(1.f-sin2_t);
    wt = eta*wi + (eta*cos_i - cos_t)*n;
    return true;
}

// Schlick Fresnel
__host__ __device__ inline float fresnel_schlick(float cos_theta, float ior){
    float r0 = (1.f-ior)/(1.f+ior); r0*=r0;
    float c = 1.f-cos_theta;
    return r0 + (1.f-r0)*c*c*c*c*c;
}

// ── Orthonormal basis ──────────────────────────────────────────────────────────
struct ONB {
    float3 u, v, w; // w = shading normal
    __host__ __device__ void build(float3 n){
        w = normalize(n);
        float3 up = fabsf(w.y)<0.999f ? make_float3(0,1,0) : make_float3(1,0,0);
        u = normalize(cross(up,w));
        v = cross(w,u);
    }
    __host__ __device__ float3 local(float3 a)const{ return a.x*u + a.y*v + a.z*w; }
};

// ── PCG RNG ────────────────────────────────────────────────────────────────────
struct PCG {
    unsigned long long state;
    unsigned long long inc;
    __host__ __device__ void seed(unsigned long long s, unsigned long long seq=1){
        state=0; inc=(seq<<1)|1;
        next(); state+=s; next();
    }
    __host__ __device__ unsigned int next(){
        unsigned long long old=state;
        state=old*6364136223846793005ULL+inc;
        unsigned int xsh=((old>>18)^old)>>27;
        unsigned int rot=old>>59;
        return (xsh>>rot)|(xsh<<((-rot)&31));
    }
    __host__ __device__ float f32(){ return (next()>>8)*0x1p-24f; }
    __host__ __device__ float2 f32x2(){ return {f32(),f32()}; }
};

// ── Sampling utilities ────────────────────────────────────────────────────────
__host__ __device__ inline float3 sample_cosine_hemisphere(float2 xi){
    float phi   = 2.f*M_PIf*xi.x;
    float sin_t = sqrtf(xi.y);
    float cos_t = sqrtf(1.f-xi.y);
    return {cosf(phi)*sin_t, sinf(phi)*sin_t, cos_t};
}

__host__ __device__ inline float3 sample_ggx(float2 xi, float alpha){
    float phi   = 2.f*M_PIf*xi.x;
    float tan2t = alpha*alpha*xi.y/(1.f-xi.y);
    float cos_t = 1.f/sqrtf(1.f+tan2t);
    float sin_t = sqrtf(fmaxf(0.f,1.f-cos_t*cos_t));
    return {cosf(phi)*sin_t, sinf(phi)*sin_t, cos_t};
}

__host__ __device__ inline float ggx_ndf(float3 wh, float alpha){
    float cos_t = wh.z;
    if(cos_t<=0.f) return 0.f;
    float a2    = alpha*alpha;
    float d     = (a2-1.f)*cos_t*cos_t+1.f;
    return a2/(M_PIf*d*d);
}

__host__ __device__ inline float ggx_smith_g1(float3 w, float alpha){
    float cos_t = fabsf(w.z);
    float a2    = alpha*alpha;
    return 2.f*cos_t/(cos_t+sqrtf(a2+(1.f-a2)*cos_t*cos_t));
}

// Balance heuristic MIS weight (nf*pf vs ng*pg, just 2 strategies)
__host__ __device__ inline float mis_weight(float pf, float pg){
    return pf/(pf+pg+1e-10f);
}
