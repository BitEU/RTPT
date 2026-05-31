#include "display.h"  // pulls glad (first), then cuda interop
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define CUDA_CHECK(c) do { cudaError_t r=(c); if(r!=cudaSuccess){ \
    fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(r)); exit(1);} }while(0)

// ── Fullscreen quad shaders ────────────────────────────────────────────────────
static const char* k_vert_src = R"(
#version 460 core
layout(location=0) in vec2 pos;
layout(location=1) in vec2 uv;
out vec2 vUV;
void main(){ gl_Position=vec4(pos,0,1); vUV=uv; }
)";

static const char* k_frag_src = R"(
#version 460 core
in vec2 vUV;
layout(location=0) out vec4 color;
uniform sampler2D tex;
void main(){ color = texture(tex, vUV); }
)";

static unsigned int compile_shader(GLenum type, const char* src){
    unsigned int s = glCreateShader(type);
    glShaderSource(s,1,&src,nullptr);
    glCompileShader(s);
    int ok; glGetShaderiv(s,GL_COMPILE_STATUS,&ok);
    if(!ok){ char buf[512]; glGetShaderInfoLog(s,512,nullptr,buf); fprintf(stderr,"Shader: %s\n",buf); }
    return s;
}

Display::Display(GLFWwindow* window, int w, int h)
    : m_window(window), m_width(w), m_height(h)
{
    init_gl();
}

Display::~Display(){
    if(m_cuda_pbo) cudaGraphicsUnregisterResource(m_cuda_pbo);
    if(m_pbo) glDeleteBuffers(1,&m_pbo);
    if(m_tex) glDeleteTextures(1,&m_tex);
    if(m_vao) glDeleteVertexArrays(1,&m_vao);
    if(m_vbo) glDeleteBuffers(1,&m_vbo);
    if(m_shader) glDeleteProgram(m_shader);
}

void Display::init_gl(){
    // PBO
    glGenBuffers(1,&m_pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, m_pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, m_width*m_height*4, nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&m_cuda_pbo, m_pbo,
                                            cudaGraphicsRegisterFlagsWriteDiscard));

    // Texture
    glGenTextures(1,&m_tex);
    glBindTexture(GL_TEXTURE_2D,m_tex);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,m_width,m_height,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);

    // Fullscreen quad
    float quad[] = {
        -1,-1, 0,1,   1,-1, 1,1,   1,1, 1,0,
        -1,-1, 0,1,   1, 1, 1,0,  -1,1, 0,0
    };
    glGenVertexArrays(1,&m_vao);
    glGenBuffers(1,&m_vbo);
    glBindVertexArray(m_vao);
    glBindBuffer(GL_ARRAY_BUFFER,m_vbo);
    glBufferData(GL_ARRAY_BUFFER,sizeof(quad),quad,GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,16,(void*)0);
    glEnableVertexAttribArray(1); glVertexAttribPointer(1,2,GL_FLOAT,GL_FALSE,16,(void*)8);
    glBindVertexArray(0);

    // Shader
    unsigned int vs = compile_shader(GL_VERTEX_SHADER,   k_vert_src);
    unsigned int fs = compile_shader(GL_FRAGMENT_SHADER, k_frag_src);
    m_shader = glCreateProgram();
    glAttachShader(m_shader,vs); glAttachShader(m_shader,fs);
    glLinkProgram(m_shader);
    glDeleteShader(vs); glDeleteShader(fs);
}

void Display::present(CUdeviceptr d_rgba8, int w, int h){
    // Map PBO so CUDA can write into it
    CUDA_CHECK(cudaGraphicsMapResources(1,&m_cuda_pbo,nullptr));
    void*  pbo_ptr;
    size_t pbo_size;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&pbo_ptr,&pbo_size,m_cuda_pbo));
    CUDA_CHECK(cudaMemcpy(pbo_ptr,reinterpret_cast<void*>(d_rgba8),w*h*4,cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaGraphicsUnmapResources(1,&m_cuda_pbo,nullptr));

    // Upload PBO → texture
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,m_pbo);
    glBindTexture(GL_TEXTURE_2D,m_tex);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);

    // Draw fullscreen quad
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(m_shader);
    glUniform1i(glGetUniformLocation(m_shader,"tex"),0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,m_tex);
    glBindVertexArray(m_vao);
    glDrawArrays(GL_TRIANGLES,0,6);
    glBindVertexArray(0);
}

void Display::draw_overlay(float fps, int samples, float gpu_temp_c){
    // Print overlay to terminal — a proper in-scene HUD would need a font atlas
    static int tick = 0;
    if(tick++ % 30 == 0){
        printf("\r[RTPT] FPS: %6.1f | Samples: %5d | GPU Temp: %.0f°C    ",
               fps, samples, gpu_temp_c);
        fflush(stdout);
    }
}
