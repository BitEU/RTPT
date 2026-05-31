#pragma once
// glad.h MUST come before any header that pulls <GL/gl.h>
// (cuda_gl_interop.h does). glad sets __gl_h_ to prevent gl.h re-inclusion.
#include <glad/glad.h>
#include <cuda.h>           // CUdeviceptr
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

struct GLFWwindow;

class Display {
public:
    Display(GLFWwindow* window, int width, int height);
    ~Display();

    // Copy CUDA device buffer → screen via PBO interop
    void present(CUdeviceptr d_rgba8, int width, int height);

    // Draw FPS + sample count overlay (basic OpenGL immediate mode)
    void draw_overlay(float fps, int sample_count, float gpu_temp_c);

private:
    void init_gl();

    GLFWwindow* m_window  = nullptr;
    unsigned int m_pbo    = 0;  // pixel buffer object
    unsigned int m_tex    = 0;  // display texture
    unsigned int m_vao    = 0;
    unsigned int m_vbo    = 0;
    unsigned int m_shader = 0;  // fullscreen quad shader

    cudaGraphicsResource* m_cuda_pbo = nullptr;
    int m_width  = 0;
    int m_height = 0;
};
