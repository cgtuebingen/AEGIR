#pragma once

#include <raytracing/common.h>
#include <raytracing/disk.cuh>
#include <raytracing/bounding_box.cuh>
#include <raytracing/gpu_memory.h>

#include <memory>

namespace raytracing {

// BVH node. ``left_idx`` and ``right_idx`` mirror the triangle BVH's
// negative-encoded-leaf convention: a node is a leaf iff ``left_idx < 0``,
// in which case the disk index range is [-left_idx - 1, -right_idx - 1).
// Internal nodes store ``left_idx`` = first-child node index (with
// ``BRANCHING_FACTOR`` consecutive children) and ``right_idx`` = one-past-
// last node index.
struct DiskBvhNode {
    BoundingBox bb;
    int left_idx;   // negative -> leaf, encodes (start_disk + 1)
    int right_idx;  // for leaf: encodes (end_disk + 1)
};

// Wider-than-default stack for the disk transmittance traversal.
//
// The triangle BVH's ``FixedIntStack`` has ``MAX_SIZE = 32`` which is
// fine for a closest-hit ray-trace (sorted children prune most of the
// tree). The transmittance traversal here is fundamentally different: it
// descends EVERY child whose AABB the ray hits within ``t_max`` (no early
// termination, no ordering), so the live stack can hold every reachable
// internal node simultaneously. On a 4-ary BVH with ~600 k disks the tree
// is ~10 deep but each level can fan out to ~10 reachable children, so a
// 32-deep stack overflows. Bumping to 64 covers up to ~1.6 M disks
// without intrusion on the shared triangle headers.
template <typename T, int MAX_SIZE = 64>
class FixedStack64 {
public:
    __host__ __device__ void push(T val) {
        if (m_count >= MAX_SIZE - 1) {
            printf("WARNING DiskBvh stack overflow\n");
            return;
        }
        m_elems[m_count++] = val;
    }

    __host__ __device__ T pop() {
        return m_elems[--m_count];
    }

    __host__ __device__ bool empty() const {
        return m_count <= 0;
    }

private:
    T m_elems[MAX_SIZE];
    int m_count = 0;
};

using DiskIntStack = FixedStack64<int>;


// Abstract disk BVH. Mirrors ``TriangleBvh`` so callers can swap in the
// disk implementation without learning a new interface.
class DiskBvh {
protected:
    std::vector<DiskBvhNode> m_nodes;
    GPUMemory<DiskBvhNode> m_nodes_gpu;
    DiskBvh() {};

public:
    virtual ~DiskBvh() {}

    virtual void build(std::vector<Disk>& disks, uint32_t n_primitives_per_leaf) = 0;

    // Per-ray transmittance kernel launcher.
    // - rays_o / rays_d: ``[n_elements, 3]`` floats on GPU.
    // - rays_n: ``[n_elements, 3]`` floats on GPU. Per-ray shading-point
    //          normal in world space used for the normal-aware self-skip
    //          (kernel computes ``t_eps_local = t_eps / max(|N.d|, 0.1)``
    //          so grazing rays don't self-occlude through their own
    //          originating-surface disk shell).
    // - t_max: ``[n_elements]`` floats on GPU; the ray is integrated over
    //          ``[t_eps, t_max[i]]``.
    // - transmittance: ``[n_elements]`` float output on GPU.
    // - t_eps: scalar shadow bias to skip the originating-surface disk(s).
    // - gpu_disks: device pointer to the disk array bound to this BVH.
    virtual void transmittance_gpu(
        uint32_t n_elements,
        const float* rays_o,
        const float* rays_d,
        const float* rays_n,
        const float* t_max,
        float* transmittance,
        float t_eps,
        const Disk* gpu_disks,
        cudaStream_t stream
    ) = 0;

    static std::unique_ptr<DiskBvh> make();

    DiskBvhNode* nodes_gpu() const {
        return m_nodes_gpu.data();
    }
};

}
