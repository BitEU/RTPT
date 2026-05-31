// Post-denoise tonemap: float4 HDR → uchar4 sRGB.
// Compiled by CMake's regular CUDA pipeline (not OptiX-IR), so any CUDA toolkit works.
#include <cuda_runtime.h>
#include <vector_types.h>

__device__ static inline float aces(float x){
    const float a=2.51f, b=0.03f, c=2.43f, d=0.59f, e=0.14f;
    float v = (x*(a*x+b))/(x*(c*x+d)+e);
    return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
}

__global__ void tonemap_kernel(const float4* __restrict__ hdr,
                               uchar4* __restrict__ display,
                               int width, int height){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= width || y >= height) return;
    int idx = y*width + x;

    float4 c = hdr[idx];
    float r = aces(c.x), g = aces(c.y), b = aces(c.z);
    // gamma 2.2
    r = powf(r, 1.f/2.2f);
    g = powf(g, 1.f/2.2f);
    b = powf(b, 1.f/2.2f);

    display[idx] = make_uchar4(
        (unsigned char)(r*255.f),
        (unsigned char)(g*255.f),
        (unsigned char)(b*255.f),
        255);
}

extern "C" void launch_tonemap(const float4* hdr, uchar4* display,
                               int width, int height, cudaStream_t stream){
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1)/block.x, (height + block.y - 1)/block.y);
    tonemap_kernel<<<grid, block, 0, stream>>>(hdr, display, width, height);
}
