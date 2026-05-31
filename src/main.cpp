#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <string>

#include "renderer.h"
#include "display.h"
#include "scene.h"
#include "shared.h"

// ── Window config ──────────────────────────────────────────────────────────────
static constexpr int   WIDTH  = 1920;
static constexpr int   HEIGHT = 1080;
static constexpr float FOV_DEG= 65.f;
static constexpr int   SPP    = 2;    // samples per pixel per frame (accumulates)
static constexpr int   MAX_DEPTH       = 8;
static constexpr int   LIGHT_SUB_DEPTH = 4;

// ── Camera path (CS:S benchmark style: slow dolly arc) ────────────────────────
struct CameraState {
    float3 pos;
    float3 target;
    float  fov_tan;
};

static CameraState eval_camera_path(float t){
    // t in [0,1] loops continuously
    // Slow orbit around the water pool + gentle elevation change
    float angle      = t * 2.f * 3.14159265f;
    float radius     = 3.5f + 1.5f * sinf(angle * 1.3f);
    float elevation  = 1.8f + 1.2f * sinf(angle * 0.7f + 0.5f);

    CameraState cam;
    cam.pos    = { cosf(angle)*radius,
                   elevation,
                   sinf(angle)*radius };
    cam.target = { 0.f, 1.0f, 0.f }; // always look at pool center
    cam.fov_tan= tanf((FOV_DEG * 0.5f) * 3.14159265f / 180.f);
    return cam;
}

// ── Build LaunchParams from camera state ───────────────────────────────────────
static LaunchParams make_launch_params(const CameraState& cam, int w, int h){
    LaunchParams p{};
    p.width  = w;
    p.height = h;

    // Camera basis
    float3 fwd   = { cam.target.x - cam.pos.x,
                     cam.target.y - cam.pos.y,
                     cam.target.z - cam.pos.z };
    float  flen  = sqrtf(fwd.x*fwd.x + fwd.y*fwd.y + fwd.z*fwd.z);
    fwd.x/=flen; fwd.y/=flen; fwd.z/=flen;

    float3 world_up = {0,1,0};
    // right = fwd x up
    float3 right = {
        fwd.y*world_up.z - fwd.z*world_up.y,
        fwd.z*world_up.x - fwd.x*world_up.z,
        fwd.x*world_up.y - fwd.y*world_up.x
    };
    float rlen = sqrtf(right.x*right.x+right.y*right.y+right.z*right.z);
    right.x/=rlen; right.y/=rlen; right.z/=rlen;
    float3 up = {
        right.y*fwd.z - right.z*fwd.y,
        right.z*fwd.x - right.x*fwd.z,
        right.x*fwd.y - right.y*fwd.x
    };

    p.cam_pos     = cam.pos;
    p.cam_dir     = fwd;
    p.cam_right   = right;
    p.cam_up      = up;
    p.cam_fov_tan = cam.fov_tan;

    // BDPT settings
    p.max_depth          = MAX_DEPTH;
    p.light_subpath_len  = LIGHT_SUB_DEPTH;
    p.samples_per_pixel  = SPP;

    // Sky — golden-hour dappled forest light
    p.sky.sky_color            = {0.08f, 0.15f, 0.08f};   // dark canopy green
    p.sky.horizon_color         = {0.40f, 0.30f, 0.15f};  // warm amber horizon
    p.sky.sun_dir               = {0.6f, 0.9f, 0.3f};     // high sun angle
    float sl = sqrtf(p.sky.sun_dir.x*p.sky.sun_dir.x+p.sky.sun_dir.y*p.sky.sun_dir.y+p.sky.sun_dir.z*p.sky.sun_dir.z);
    p.sky.sun_dir.x/=sl; p.sky.sun_dir.y/=sl; p.sky.sun_dir.z/=sl;
    p.sky.sun_color             = {4.5f, 3.8f, 2.2f};     // warm sun radiance
    p.sky.sun_angular_radius    = 0.015f;                  // ~0.86° half-angle

    return p;
}

// ── GLFW key callback ──────────────────────────────────────────────────────────
static bool g_paused = false;
static bool g_quit   = false;

static void key_callback(GLFWwindow* win, int key, int /*sc*/, int action, int /*mods*/){
    if(action != GLFW_PRESS) return;
    if(key == GLFW_KEY_ESCAPE || key == GLFW_KEY_Q) g_quit = true;
    if(key == GLFW_KEY_SPACE) g_paused = !g_paused;
}

// ── GPU temp query (NVML optional) ────────────────────────────────────────────
static float query_gpu_temp(){
    // nvidia-smi is too slow to poll each frame; return 0 as placeholder.
    // A proper impl would use NVML: nvmlDeviceGetTemperature().
    return 0.f;
}

// ── Main ───────────────────────────────────────────────────────────────────────
int main(){
    printf("RTPT — Nature Cornell Box | Bidirectional Path Tracer\n");
    printf("  Resolution : %dx%d\n", WIDTH, HEIGHT);
    printf("  Max depth  : %d\n",    MAX_DEPTH);
    printf("  Light sub  : %d\n",    LIGHT_SUB_DEPTH);
    printf("  SPP/frame  : %d\n",    SPP);
    printf("  [SPACE]=pause  [ESC/Q]=quit\n\n");

    // ── GLFW / OpenGL ──────────────────────────────────────────────────────
    if(!glfwInit()){ fprintf(stderr,"GLFW init failed\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    GLFWwindow* window = glfwCreateWindow(WIDTH, HEIGHT,
        "RTPT — Nature BDPT Benchmark", nullptr, nullptr);
    if(!window){ fprintf(stderr,"Window creation failed\n"); return 1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0); // vsync off — no frame cap
    glfwSetKeyCallback(window, key_callback);

    if(!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)){
        fprintf(stderr,"GLAD init failed\n"); return 1;
    }

    // ── Renderer + Scene ───────────────────────────────────────────────────
    Renderer renderer(WIDTH, HEIGHT);
    auto meshes = build_nature_scene();
    renderer.set_scene(meshes);
    printf("Scene built: %zu meshes uploaded to GPU.\n", meshes.size());

    Display display(window, WIDTH, HEIGHT);

    // ── Timing ─────────────────────────────────────────────────────────────
    using Clock = std::chrono::high_resolution_clock;
    auto   last_time     = Clock::now();
    double cam_time      = 0.0;        // seconds of camera path elapsed
    double cam_speed     = 0.02;       // path units per second (slow dolly)
    int    total_samples = 0;
    float  fps           = 0.f;
    float3 last_cam_pos  = {1e9f,0,0};

    const float cam_move_thresh = 0.005f; // reset accumulation if cam moved more than this

    while(!glfwWindowShouldClose(window) && !g_quit){
        glfwPollEvents();
        if(g_quit) break;

        auto now  = Clock::now();
        float dt  = std::chrono::duration<float>(now - last_time).count();
        last_time = now;
        fps       = 0.9f * fps + 0.1f * (dt > 0.f ? 1.f/dt : 0.f);

        if(!g_paused){
            cam_time += cam_speed * dt;
            if(cam_time > 1.0) cam_time -= 1.0;
        }

        float    t   = (float)cam_time;
        CameraState cam = eval_camera_path(t);

        // Detect camera movement and reset accumulation
        float3 dp = { cam.pos.x - last_cam_pos.x,
                      cam.pos.y - last_cam_pos.y,
                      cam.pos.z - last_cam_pos.z };
        float moved = sqrtf(dp.x*dp.x+dp.y*dp.y+dp.z*dp.z);
        if(moved > cam_move_thresh){
            renderer.reset_accumulation();
            total_samples = 0;
            last_cam_pos  = cam.pos;
        }

        LaunchParams lp = make_launch_params(cam, WIDTH, HEIGHT);
        renderer.render_frame(lp);
        total_samples += SPP;

        display.present(renderer.d_display_buffer, WIDTH, HEIGHT);
        display.draw_overlay(fps, total_samples, query_gpu_temp());

        glfwSwapBuffers(window);
    }

    printf("\nShutting down.\n");
    free_scene(meshes);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
