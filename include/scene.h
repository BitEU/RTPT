#pragma once
#include "renderer.h"
#include <vector>

// Builds the nature Cornell box scene and returns GPU meshes ready to upload.
// The box is 10x10x10 units. Camera sits at (0, 2, 8) looking at (0, 2, 0).
std::vector<GpuMesh> build_nature_scene();
void free_scene(std::vector<GpuMesh>& meshes);
