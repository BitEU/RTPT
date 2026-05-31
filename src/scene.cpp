#include "scene.h"
#include "renderer.h"
#include "shared.h"
#include "math_util.h"
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <cstdlib>

// ── Host-side float3 helpers ───────────────────────────────────────────────────
static float3 f3(float x,float y,float z){ return {x,y,z}; }
static float3 hsub(float3 a,float3 b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
static float3 hcross(float3 a,float3 b){
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
static float hlen(float3 v){ return sqrtf(v.x*v.x+v.y*v.y+v.z*v.z); }
static float3 hnorm(float3 v){ float l=hlen(v); return {v.x/l,v.y/l,v.z/l}; }

// ── Upload helpers ─────────────────────────────────────────────────────────────
static GpuMesh upload_mesh(
    const std::vector<float3>& verts,
    const std::vector<uint3>&  tris,
    const std::vector<float3>& normals,
    const Material& mat)
{
    GpuMesh m;
    m.num_verts = (int)verts.size();
    m.num_tris  = (int)tris.size();
    m.material  = mat;

    size_t vb = verts.size()  * sizeof(float3);
    size_t ib = tris.size()   * sizeof(uint3);
    size_t nb = normals.size()* sizeof(float3);

    cudaMalloc(reinterpret_cast<void**>(&m.d_vertices), vb);
    cudaMalloc(reinterpret_cast<void**>(&m.d_indices),  ib);
    cudaMalloc(reinterpret_cast<void**>(&m.d_normals),  nb);
    cudaMemcpy(reinterpret_cast<void*>(m.d_vertices), verts.data(),   vb, cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(m.d_indices),  tris.data(),    ib, cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(m.d_normals),  normals.data(), nb, cudaMemcpyHostToDevice);
    return m;
}

// ── Quad helper (2 triangles, outward normal = provided) ──────────────────────
static void add_quad(
    std::vector<float3>& V, std::vector<uint3>& I, std::vector<float3>& N,
    float3 p0, float3 p1, float3 p2, float3 p3, float3 normal)
{
    unsigned int base = (unsigned int)V.size();
    V.push_back(p0); V.push_back(p1); V.push_back(p2); V.push_back(p3);
    N.push_back(normal); N.push_back(normal); N.push_back(normal); N.push_back(normal);
    I.push_back({base+0, base+1, base+2});
    I.push_back({base+0, base+2, base+3});
}

// ── Rock (multi-face pseudo-sphere via subdivided icosahedron, deformed) ───────
static void add_rock(std::vector<float3>& V, std::vector<uint3>& I, std::vector<float3>& N,
                     float3 center, float radius, unsigned int seed){
    // Simple octahedron subdivided once for a rock look
    auto rand_f = [](unsigned int& s, float lo, float hi) -> float {
        s = s*1664525u+1013904223u;
        float t = (s>>8)*0x1p-24f;
        return lo + t*(hi-lo);
    };

    std::vector<float3> pts = {
        {0,1,0},{0,-1,0},{1,0,0},{-1,0,0},{0,0,1},{0,0,-1}
    };
    std::vector<uint3> faces = {
        {0,2,4},{0,4,3},{0,3,5},{0,5,2},
        {1,4,2},{1,3,4},{1,5,3},{1,2,5}
    };

    // Subdivide once
    for(int iter=0; iter<2; ++iter){
        std::vector<uint3> new_faces;
        for(auto& f : faces){
            float3 m01 = hnorm({pts[f.x].x+pts[f.y].x,pts[f.x].y+pts[f.y].y,pts[f.x].z+pts[f.y].z});
            float3 m12 = hnorm({pts[f.y].x+pts[f.z].x,pts[f.y].y+pts[f.z].y,pts[f.y].z+pts[f.z].z});
            float3 m20 = hnorm({pts[f.z].x+pts[f.x].x,pts[f.z].y+pts[f.x].y,pts[f.z].z+pts[f.x].z});
            unsigned int a=(unsigned int)pts.size(); pts.push_back(m01);
            unsigned int b=(unsigned int)pts.size(); pts.push_back(m12);
            unsigned int c=(unsigned int)pts.size(); pts.push_back(m20);
            new_faces.push_back({f.x, a, c});
            new_faces.push_back({a, f.y, b});
            new_faces.push_back({c, b, f.z});
            new_faces.push_back({a, b, c});
        }
        faces = new_faces;
    }

    // Deform vertices
    for(auto& p : pts){
        float r2 = radius * (0.7f + rand_f(seed, 0.f, 0.3f));
        // Flatten Y a bit (rocks sit on ground)
        p = {center.x + p.x*r2*0.9f,
             center.y + p.y*r2*0.5f,
             center.z + p.z*r2};
    }

    unsigned int base = (unsigned int)V.size();
    for(auto& p : pts) V.push_back(p);
    for(auto& f : faces){
        uint3 fi = {base+f.x, base+f.y, base+f.z};
        I.push_back(fi);
        float3 n = hnorm(hcross(hsub(pts[f.y],pts[f.x]),hsub(pts[f.z],pts[f.x])));
        N.push_back(n); N.push_back(n); N.push_back(n);
    }
    // Fix: normals should be per-vertex for smooth shading — rebuild
    // (for rocks flat is fine, already done above)
}

// ── Fern leaf (thin triangle cluster) ────────────────────────────────────────
static void add_fern(std::vector<float3>& V, std::vector<uint3>& I, std::vector<float3>& N,
                     float3 base_pos, float height, float spread, unsigned int seed){
    auto rand_f = [](unsigned int& s, float lo, float hi) -> float {
        s = s*1664525u+1013904223u;
        float t = (s>>8)*0x1p-24f;
        return lo + t*(hi-lo);
    };

    int num_fronds = 8;
    for(int i=0; i<num_fronds; ++i){
        float angle = (float)i / num_fronds * 6.2832f + rand_f(seed, -0.2f, 0.2f);
        float r     = spread * rand_f(seed, 0.5f, 1.0f);
        float h     = height * rand_f(seed, 0.6f, 1.0f);
        float3 tip  = { base_pos.x + cosf(angle)*r,
                        base_pos.y + h,
                        base_pos.z + sinf(angle)*r };
        float3 left = { base_pos.x + cosf(angle+0.4f)*r*0.4f,
                        base_pos.y + h*0.3f,
                        base_pos.z + sinf(angle+0.4f)*r*0.4f };
        float3 right= { base_pos.x + cosf(angle-0.4f)*r*0.4f,
                        base_pos.y + h*0.3f,
                        base_pos.z + sinf(angle-0.4f)*r*0.4f };
        float3 stem = base_pos;

        float3 n = hnorm(hcross(hsub(left,stem),hsub(tip,stem)));
        unsigned int b = (unsigned int)V.size();
        V.push_back(stem); V.push_back(left); V.push_back(tip); V.push_back(right);
        N.push_back(n); N.push_back(n); N.push_back(n); N.push_back(n);
        I.push_back({b+0,b+1,b+2});
        I.push_back({b+0,b+2,b+3});
        // Back faces
        N.push_back({-n.x,-n.y,-n.z}); N.push_back({-n.x,-n.y,-n.z}); N.push_back({-n.x,-n.y,-n.z}); N.push_back({-n.x,-n.y,-n.z});
        V.push_back(stem); V.push_back(right); V.push_back(tip); V.push_back(left);
        b = (unsigned int)V.size()-4;
        I.push_back({b+0,b+1,b+2});
        I.push_back({b+0,b+2,b+3});
    }
}

// ── Canopy leaf cluster (emissive light panel) ─────────────────────────────────
static void add_canopy_light(std::vector<float3>& V, std::vector<uint3>& I, std::vector<float3>& N,
                              float3 center, float size){
    float h = center.y, x = center.x, z = center.z;
    float s = size * 0.5f;
    float3 n = {0,-1,0};
    add_quad(V,I,N,
        {x-s,h,z-s},{x+s,h,z-s},{x+s,h,z+s},{x-s,h,z+s}, n);
}

// ── Main scene builder ────────────────────────────────────────────────────────
std::vector<GpuMesh> build_nature_scene(){
    std::vector<GpuMesh> scene;

    // Box dimensions: 10x10x10, floor at y=0, ceiling at y=10
    const float W = 5.f, H = 10.f, D = 5.f; // half-extents x,y,z

    // ── Floor — mossy stone ──────────────────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_quad(V,I,N, {-W,0,-D},{W,0,-D},{W,0,D},{-W,0,D}, {0,1,0});
        Material mat;
        mat.type      = MatType::Subsurface;
        mat.albedo    = {0.15f, 0.35f, 0.08f}; // mossy green
        mat.roughness = 0.9f;
        mat.subsurface= 0.6f;
        mat.ior       = 1.4f;
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Ceiling — dark bark ──────────────────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_quad(V,I,N, {-W,H,D},{W,H,D},{W,H,-D},{-W,H,-D}, {0,-1,0});
        Material mat;
        mat.type      = MatType::Diffuse;
        mat.albedo    = {0.12f, 0.07f, 0.04f}; // dark bark
        mat.roughness = 0.95f;
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Back wall — stone / rock face ────────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_quad(V,I,N, {-W,0,-D},{-W,H,-D},{W,H,-D},{W,0,-D}, {0,0,1});
        Material mat;
        mat.type      = MatType::Conductor;
        mat.albedo    = {0.35f, 0.30f, 0.25f}; // wet stone
        mat.roughness = 0.6f;
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Left wall — bark / wood ──────────────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_quad(V,I,N, {-W,0,D},{-W,H,D},{-W,H,-D},{-W,0,-D}, {1,0,0});
        Material mat;
        mat.type      = MatType::Subsurface;
        mat.albedo    = {0.28f, 0.14f, 0.06f}; // warm bark
        mat.roughness = 0.85f;
        mat.subsurface= 0.3f;
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Right wall — moss-covered stone ─────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_quad(V,I,N, {W,0,-D},{W,H,-D},{W,H,D},{W,0,D}, {-1,0,0});
        Material mat;
        mat.type      = MatType::Subsurface;
        mat.albedo    = {0.18f, 0.32f, 0.10f}; // green moss
        mat.roughness = 0.88f;
        mat.subsurface= 0.5f;
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Water pool on floor ──────────────────────────────────────────────────
    {
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        float py = 0.05f; // just above floor
        add_quad(V,I,N, {-2.f,py,-1.5f},{2.f,py,-1.5f},{2.f,py,1.5f},{-2.f,py,1.5f}, {0,1,0});
        Material mat;
        mat.type      = MatType::Dielectric;
        mat.albedo    = {0.85f, 0.95f, 1.0f};
        mat.roughness = 0.02f;
        mat.ior       = 1.33f; // water
        mat.emission  = {0,0,0};
        scene.push_back(upload_mesh(V,I,N,mat));
    }

    // ── Rocks ────────────────────────────────────────────────────────────────
    struct RockDef { float3 pos; float r; unsigned int seed; };
    std::vector<RockDef> rocks = {
        {{-3.5f, 0.f,  1.f},  0.6f, 0xDEAD},
        {{ 3.2f, 0.f, -2.f},  0.8f, 0xBEEF},
        {{ 2.5f, 0.f,  2.5f}, 0.5f, 0xCAFE},
        {{-2.f,  0.f, -3.f},  0.7f, 0xF00D},
        {{ 0.5f, 0.f,  4.f},  0.4f, 0xACE1},
    };
    Material rock_mat;
    rock_mat.type      = MatType::Conductor;
    rock_mat.albedo    = {0.30f, 0.27f, 0.22f};
    rock_mat.roughness = 0.55f;
    rock_mat.emission  = {0,0,0};
    for(auto& rd : rocks){
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_rock(V,I,N, rd.pos, rd.r, rd.seed);
        scene.push_back(upload_mesh(V,I,N,rock_mat));
    }

    // ── Ferns ────────────────────────────────────────────────────────────────
    Material fern_mat;
    fern_mat.type      = MatType::Subsurface;
    fern_mat.albedo    = {0.08f, 0.45f, 0.06f}; // bright leaf green
    fern_mat.roughness = 0.7f;
    fern_mat.subsurface= 0.7f;
    fern_mat.emission  = {0,0,0};
    struct FernDef { float3 pos; float h; float spread; unsigned int seed; };
    std::vector<FernDef> ferns = {
        {{-4.0f,0.f,-1.f}, 1.4f, 0.8f, 0x1111},
        {{-3.5f,0.f, 2.f}, 1.2f, 0.7f, 0x2222},
        {{ 4.0f,0.f, 0.f}, 1.5f, 0.9f, 0x3333},
        {{ 3.5f,0.f,-3.f}, 1.0f, 0.6f, 0x4444},
        {{-1.5f,0.f,-4.5f},1.3f, 0.75f,0x5555},
        {{ 1.5f,0.f,-4.5f},1.1f, 0.65f,0x6666},
        {{-4.5f,0.f,-3.f}, 1.2f, 0.8f, 0x7777},
        {{ 4.5f,0.f, 3.f}, 1.4f, 0.9f, 0x8888},
    };
    for(auto& fd : ferns){
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_fern(V,I,N, fd.pos, fd.h, fd.spread, fd.seed);
        scene.push_back(upload_mesh(V,I,N,fern_mat));
    }

    // ── Canopy lights (emissive leaf panels in the ceiling area) ─────────────
    Material canopy_mat;
    canopy_mat.type     = MatType::Emitter;
    canopy_mat.albedo   = {1,1,1};
    canopy_mat.emission = {3.5f, 5.0f, 2.5f}; // warm-green sunlight dapple
    canopy_mat.roughness= 1.f;
    // Scatter several panels near ceiling
    struct CanopyDef { float3 center; float size; };
    std::vector<CanopyDef> canopy = {
        {{ 0.0f, 9.6f,  0.0f}, 2.5f},
        {{-2.5f, 9.5f, -1.5f}, 1.5f},
        {{ 2.5f, 9.4f,  1.5f}, 1.8f},
        {{-1.5f, 9.3f,  2.0f}, 1.2f},
        {{ 1.5f, 9.6f, -2.0f}, 1.4f},
        {{-3.0f, 9.2f,  0.5f}, 1.0f},
        {{ 3.0f, 9.5f, -0.5f}, 1.1f},
        {{ 0.5f, 9.4f,  3.0f}, 0.9f},
    };
    for(auto& cd : canopy){
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        add_canopy_light(V,I,N, cd.center, cd.size);
        scene.push_back(upload_mesh(V,I,N,canopy_mat));
    }

    // ── Firefly lights (small glowing spheres, approximated as tiny quads) ───
    Material firefly_mat;
    firefly_mat.type     = MatType::Emitter;
    firefly_mat.albedo   = {1,1,1};
    firefly_mat.emission = {8.f, 12.f, 2.f}; // yellow-green firefly
    struct FFDef { float3 pos; };
    std::vector<FFDef> fireflies = {
        {{-2.f, 2.f, 1.f}}, {{ 1.f, 3.f, -1.f}}, {{ 3.f, 1.5f, 2.f}},
        {{-3.f, 4.f, -2.f}}, {{ 0.f, 2.5f, 3.f}},
    };
    for(auto& ff : fireflies){
        std::vector<float3> V; std::vector<uint3> I; std::vector<float3> N;
        float s = 0.05f;
        add_quad(V,I,N,
            {ff.pos.x-s, ff.pos.y-s, ff.pos.z},
            {ff.pos.x+s, ff.pos.y-s, ff.pos.z},
            {ff.pos.x+s, ff.pos.y+s, ff.pos.z},
            {ff.pos.x-s, ff.pos.y+s, ff.pos.z},
            {0,0,-1});
        scene.push_back(upload_mesh(V,I,N,firefly_mat));
    }

    return scene;
}

void free_scene(std::vector<GpuMesh>& meshes){
    for(auto& m : meshes){
        if(m.d_vertices) cudaFree(reinterpret_cast<void*>(m.d_vertices));
        if(m.d_indices)  cudaFree(reinterpret_cast<void*>(m.d_indices));
        if(m.d_normals)  cudaFree(reinterpret_cast<void*>(m.d_normals));
        if(m.d_uvs)      cudaFree(reinterpret_cast<void*>(m.d_uvs));
    }
    meshes.clear();
}
