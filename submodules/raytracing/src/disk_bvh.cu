#include <raytracing/common.h>
#include <raytracing/disk.cuh>
#include <raytracing/disk_bvh.cuh>
#include <raytracing/bounding_box.cuh>

#include <stack>
#include <iostream>
#include <cstdio>
#include <array>

using namespace Eigen;
using namespace raytracing;

namespace raytracing {

// Sentinel "no hit" t value -- must be larger than any realistic per-ray
// t_max so it cleanly disambiguates a miss from a real hit.
constexpr float DISK_MAX_DIST = 1e6f;

// Forward declaration of the transmittance kernel so the launcher below
// can reference it from outside the templated class.
template <uint32_t BRANCHING_FACTOR>
__global__ void disk_transmittance_kernel(
    uint32_t n_rays,
    const Vector3f* __restrict__ rays_o,
    const Vector3f* __restrict__ rays_d,
    const Vector3f* __restrict__ rays_n,
    const float* __restrict__ t_max,
    float* __restrict__ transmittance,
    float t_eps,
    const DiskBvhNode* __restrict__ nodes,
    const Disk* __restrict__ disks);


// Disk AABB inflation along the disk normal during build.
//
// 0 would make the AABB perfectly flat for axis-aligned disks, which is
// brittle under FP error: a ray sliding along the disk plane can miss
// the slab even though the disk should be hit. 1 cm is a typical
// indoor-scene minimum surface clearance and matches the order of the
// shadow bias used downstream, so it cannot inflate the BVH meaningfully
// while still guaranteeing the leaf AABB enclosure of every grazing hit.
constexpr float DISK_AABB_EPS_N = 0.01f;


// ---------------------------------------------------------------------------
// BVH builder + launcher
// ---------------------------------------------------------------------------

template <uint32_t BRANCHING_FACTOR>
class DiskBvhWithBranchingFactor : public DiskBvh {
public:

    // Build a BVH over ``disks`` IN PLACE (the input is reordered by
    // ``std::nth_element`` on each split axis, so leaf ranges into the
    // post-build ``disks`` array are contiguous).
    //
    // Algorithm: same median-split-on-max-variance-axis as the triangle
    // BVH. The only differences are (a) per-primitive AABBs come from
    // ``Disk::aabb()`` instead of triangle vertices and (b) we don't
    // skip empty children -- the build asserts ``begin != end`` (an
    // empty range would mean the partition is degenerate and the build
    // would loop forever; this matches the triangle BVH's assumption).
    void build(std::vector<Disk>& disks, uint32_t n_primitives_per_leaf) override {
        m_nodes.clear();

        // Root node + its BB.
        m_nodes.emplace_back();
        m_nodes.front().bb = compute_range_bb(std::begin(disks), std::end(disks));

        struct BuildNode {
            int node_idx;
            std::vector<Disk>::iterator begin;
            std::vector<Disk>::iterator end;
        };

        std::stack<BuildNode> build_stack;
        build_stack.push({0, std::begin(disks), std::end(disks)});

        while (!build_stack.empty()) {
            const BuildNode& curr = build_stack.top();
            size_t node_idx = curr.node_idx;

            std::array<BuildNode, BRANCHING_FACTOR> children;
            children[0].begin = curr.begin;
            children[0].end = curr.end;

            build_stack.pop();

            // Recursively bisect children[*] until we have BRANCHING_FACTOR
            // partitions. Each pass doubles the partition count.
            int n_children = 1;
            while (n_children < (int)BRANCHING_FACTOR) {
                for (int i = n_children - 1; i >= 0; --i) {
                    auto& child = children[i];

                    // Choose split axis = axis of max centroid variance.
                    Vector3f mean = Vector3f::Zero();
                    for (auto it = child.begin; it != child.end; ++it) {
                        mean += it->centroid();
                    }
                    mean /= (float)std::distance(child.begin, child.end);

                    Vector3f var = Vector3f::Zero();
                    for (auto it = child.begin; it != child.end; ++it) {
                        Vector3f diff = it->centroid() - mean;
                        var += diff.cwiseProduct(diff);
                    }
                    var /= (float)std::distance(child.begin, child.end);

                    Vector3f::Index axis;
                    var.maxCoeff(&axis);

                    // Median-split along that axis.
                    auto m = child.begin + std::distance(child.begin, child.end) / 2;
                    std::nth_element(child.begin, m, child.end,
                        [&](const Disk& d1, const Disk& d2) {
                            return d1.centroid(axis) < d2.centroid(axis);
                        }
                    );

                    children[i * 2].begin     = children[i].begin;
                    children[i * 2 + 1].end   = children[i].end;
                    children[i * 2].end       = children[i * 2 + 1].begin = m;
                }
                n_children *= 2;
            }

            m_nodes[node_idx].left_idx = (int)m_nodes.size();
            for (uint32_t i = 0; i < BRANCHING_FACTOR; ++i) {
                auto& child = children[i];
                assert(child.begin != child.end);
                child.node_idx = (int)m_nodes.size();

                m_nodes.emplace_back();
                m_nodes.back().bb = compute_range_bb(child.begin, child.end);

                if (std::distance(child.begin, child.end) <= (ptrdiff_t)n_primitives_per_leaf) {
                    m_nodes.back().left_idx  = -(int)std::distance(std::begin(disks), child.begin) - 1;
                    m_nodes.back().right_idx = -(int)std::distance(std::begin(disks), child.end)   - 1;
                } else {
                    build_stack.push(child);
                }
            }
            m_nodes[node_idx].right_idx = (int)m_nodes.size();
        }

        m_nodes_gpu.resize_and_copy_from_host(m_nodes);
    }

    void transmittance_gpu(
        uint32_t n_elements,
        const float* rays_o,
        const float* rays_d,
        const float* rays_n,
        const float* t_max,
        float* transmittance,
        float t_eps,
        const Disk* gpu_disks,
        cudaStream_t stream
    ) override {
        const Vector3f* rays_o_vec = (const Vector3f*)rays_o;
        const Vector3f* rays_d_vec = (const Vector3f*)rays_d;
        const Vector3f* rays_n_vec = (const Vector3f*)rays_n;

        linear_kernel(disk_transmittance_kernel<BRANCHING_FACTOR>, 0, stream,
            n_elements,
            rays_o_vec,
            rays_d_vec,
            rays_n_vec,
            t_max,
            transmittance,
            t_eps,
            m_nodes_gpu.data(),
            gpu_disks
        );
    }

    DiskBvhWithBranchingFactor() {}

private:

    static BoundingBox compute_range_bb(
        std::vector<Disk>::iterator begin,
        std::vector<Disk>::iterator end
    ) {
        BoundingBox bb;
        bb.min = Vector3f::Constant( std::numeric_limits<float>::infinity());
        bb.max = Vector3f::Constant(-std::numeric_limits<float>::infinity());
        for (auto it = begin; it != end; ++it) {
            Vector3f mn, mx;
            it->aabb(mn, mx, DISK_AABB_EPS_N);
            bb.min = bb.min.cwiseMin(mn);
            bb.max = bb.max.cwiseMax(mx);
        }
        return bb;
    }
};

using DiskBvh4 = DiskBvhWithBranchingFactor<4>;

std::unique_ptr<DiskBvh> DiskBvh::make() {
    return std::unique_ptr<DiskBvh>(new DiskBvh4());
}


// ---------------------------------------------------------------------------
// Transmittance kernel
// ---------------------------------------------------------------------------
//
// Per-ray traversal that accumulates ``log(T) = sum log(1 - alpha)`` over
// every disk the ray hits within ``[t_eps, t_max]``. This is alpha
// compositing (the same that the 2DGS rasterizer does), NOT Beer-Lambert
// integration: no ``dt``, no density, just a product of per-disk
// transmittances. Order of accumulation does not matter because the
// product is commutative, so children are descended in arbitrary order
// (no sorting network -- the triangle BVH needs sorted descent to prune
// the search after the closest hit, but we can never prune here since a
// far disk still contributes to the same product).
//
// Numerics: ``log1pf(-alpha)`` keeps small alphas accurate; ``alpha`` is
// clamped to 0.99 so we never hit ``log(0) = -inf``.

template <uint32_t BRANCHING_FACTOR>
__global__ void disk_transmittance_kernel(
    uint32_t n_rays,
    const Vector3f* __restrict__ rays_o,
    const Vector3f* __restrict__ rays_d,
    const Vector3f* __restrict__ rays_n,
    const float* __restrict__ t_max,
    float* __restrict__ transmittance,
    float t_eps,
    const DiskBvhNode* __restrict__ nodes,
    const Disk* __restrict__ disks)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;

    const Vector3f ro = rays_o[i];
    const Vector3f rd = rays_d[i];
    const float tmax = t_max[i];

    // Normal-aware self-skip. The originating surface is a flat sheet
    // of disks whose AABBs are inflated by ~DISK_AABB_EPS_N along the
    // local normal, so at a grazing angle (small |N.d|) the shell
    // extends along the ray by arc-length ~ DISK_AABB_EPS_N / |N.d|.
    // A scalar ``t_eps`` measured along the ray therefore self-occludes
    // through the originating surface on glancing pixels (sofa backs,
    // etc.). Stretch the local skip by 1/|cos(N, d)| so it tracks the
    // shell's true ray-arc thickness.
    //
    // EPS_MIN = 0.1 clamps the 1/cos factor at 10x: a near-tangent ray
    // (|N.d| -> 0) would otherwise push t_eps_local past t_max and
    // silently return T = 1 for the entire ray.
    const Vector3f rn  = rays_n[i];
    const float    rn_n = rn.norm();
    const Vector3f n_unit = (rn_n > 0.0f) ? (rn / rn_n) : Vector3f(0.0f, 0.0f, 1.0f);
    const float    rd_n = rd.norm();
    const Vector3f d_unit = (rd_n > 0.0f) ? (rd / rd_n) : Vector3f(0.0f, 0.0f, 1.0f);
    const float    cos_nd = fabsf(n_unit.dot(d_unit));
    const float    t_eps_local = t_eps / fmaxf(cos_nd, 0.1f);

    float log_T = 0.0f;

    DiskIntStack stack;
    stack.push(0);

    while (!stack.empty()) {
        int idx = stack.pop();
        const DiskBvhNode& node = nodes[idx];

        if (node.left_idx < 0) {
            // Leaf: iterate every disk in this leaf's range.
            int end = -node.right_idx - 1;
            for (int j = -node.left_idx - 1; j < end; ++j) {
                const Disk& d = disks[j];
                Vector2f res = d.ray_intersect(ro, rd, t_eps_local, tmax);
                const float t   = res.x();
                const float pdf = res.y();
                if (t >= tmax) continue;  // miss / out of range.

                float alpha = d.opacity * pdf;
                // Clamp away from 1 so log1p(-1) = -inf never appears.
                // 0.99 matches the per-Gaussian opacity cap used in the
                // 2DGS rasterizer (saturated alphas can otherwise nuke
                // an entire ray to T = 0 on a single primitive).
                alpha = fminf(alpha, 0.99f);
                log_T += log1pf(-alpha);
            }
        } else {
            // Internal: descend every child whose AABB the ray hits
            // before ``tmax``. Order does not matter; the accumulation
            // is commutative.
            const int first_child = node.left_idx;
            #pragma unroll
            for (uint32_t c = 0; c < BRANCHING_FACTOR; ++c) {
                const DiskBvhNode& child = nodes[first_child + c];
                Vector2f t_pair = child.bb.ray_intersect(ro, rd);
                // ``ray_intersect`` returns ``(tmin, tmax)`` of the AABB
                // entry/exit. The AABB is reachable iff ``tmin < tmax``
                // (ray actually intersects the slab) AND ``tmin < tmax_ray``
                // (entry is before our ray's cutoff). We don't require
                // ``tmax_aabb > 0`` because a ray ORIGIN inside the AABB
                // gives ``tmin < 0`` and we want to descend in that case.
                if (t_pair.x() < tmax && t_pair.x() < t_pair.y()) {
                    stack.push(first_child + c);
                }
            }
        }
    }

    transmittance[i] = expf(log_T);
}

// Explicit instantiation for the only branching factor we actually use.
// Without this, the templated kernel symbol isn't emitted because the
// only callers live inside a templated class method whose instantiation
// site is in the same TU but the kernel symbol still needs to escape.
template __global__ void disk_transmittance_kernel<4>(
    uint32_t n_rays,
    const Vector3f* __restrict__ rays_o,
    const Vector3f* __restrict__ rays_d,
    const Vector3f* __restrict__ rays_n,
    const float* __restrict__ t_max,
    float* __restrict__ transmittance,
    float t_eps,
    const DiskBvhNode* __restrict__ nodes,
    const Disk* __restrict__ disks);

} // namespace raytracing
