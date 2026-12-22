#pragma once

#include <raytracing/common.h>

namespace raytracing {

// ---------------------------------------------------------------------------
// 2DGS disk primitive
// ---------------------------------------------------------------------------
//
// Each disk is a flat, oriented 2D Gaussian in 3D space. The disk's two
// tangents ``tu`` and ``tv`` form an orthonormal in-plane frame in world
// coords (so a world point ``p`` projects to UV coords ``u = (p - c) . tu``,
// ``v = (p - c) . tv``); the disk's normal is ``tu x tv``. ``scale_u`` and
// ``scale_v`` are the per-axis world-space standard deviations (NOT 3-sigma
// extents -- those are computed in ``aabb()``).
//
// Field layout is chosen so the struct fits in ~56 bytes (within a single
// cache line for typical 64 B reads), keeping leaf traversal fast.
//
// Convention: the rotation matrix R from the trained 2DGS Gaussian has its
// three local axes as COLUMNS (matches ``utils.general_utils.build_rotation``
// in the main AEGIR repo), so the host-side factory sets
//   tu = R.col(0), tv = R.col(1), normal = R.col(2)
// and the third (thin) scale is ignored -- the disk is geometrically flat.
struct Disk {
    Eigen::Vector3f center;     // 12 B
    Eigen::Vector3f tu;         // 12 B  (unit tangent in world)
    Eigen::Vector3f tv;         // 12 B  (unit tangent in world)
    Eigen::Vector3f normal;     // 12 B  (unit normal = tu x tv)
    float scale_u;              //  4 B  (world std-dev along tu)
    float scale_v;              //  4 B  (world std-dev along tv)
    float opacity;              //  4 B  (post-activation, in [0, 1])

    __host__ __device__ Eigen::Vector3f centroid() const { return center; }
    __host__ __device__ float centroid(int axis) const { return center[axis]; }

    // 3-sigma in-plane AABB in world coords, plus a thin slab along the disk
    // normal of half-thickness ``eps_n``. The slab is what makes a flat disk
    // robustly intersect the BVH's ray-AABB test: a zero-thickness AABB is
    // brittle under FP error and can be missed by rays grazing the plane.
    __host__ __device__ void aabb(Eigen::Vector3f& mn, Eigen::Vector3f& mx, float eps_n) const {
        const Eigen::Vector3f half_u = 3.0f * scale_u * Eigen::Vector3f(
            fabsf(tu.x()), fabsf(tu.y()), fabsf(tu.z()));
        const Eigen::Vector3f half_v = 3.0f * scale_v * Eigen::Vector3f(
            fabsf(tv.x()), fabsf(tv.y()), fabsf(tv.z()));
        const Eigen::Vector3f half_n = eps_n * Eigen::Vector3f(
            fabsf(normal.x()), fabsf(normal.y()), fabsf(normal.z()));
        const Eigen::Vector3f half = half_u + half_v + half_n;
        mn = center - half;
        mx = center + half;
    }

    // Ray-disk intersection.
    //
    // Returns (t, pdf):
    //   t   = distance along ``rd`` to the disk plane (in ``rd`` units,
    //         NOT arc length -- callers should pass an arbitrarily-scaled
    //         direction and compare with the same units).
    //         Set to a large miss value (>= MAX_DIST) if the ray is
    //         parallel to the disk, if t falls outside ``[t_eps, t_max]``,
    //         or the intersection is otherwise invalid.
    //   pdf = exp(-0.5 * ((u/scale_u)^2 + (v/scale_v)^2)) -- the disk's
    //         2D Gaussian PDF evaluated at the hit point's UV coords,
    //         normalised to peak 1 at the disk center. Multiplied by
    //         ``opacity`` downstream to get a per-hit alpha.
    //
    // TWO-SIDED (no backface culling). The disk acts as a soft 2D
    // extinction probability regardless of incident direction, mirroring
    // how the 2DGS rasterizer composites Gaussians independently of the
    // viewing hemisphere.
    __host__ __device__ Eigen::Vector2f ray_intersect(
        const Eigen::Vector3f& ro,
        const Eigen::Vector3f& rd,
        float t_eps,
        float t_max
    ) const {
        const float denom = rd.dot(normal);
        if (fabsf(denom) < 1e-6f) {
            return Eigen::Vector2f(1e6f, 0.0f);
        }

        const float t = (center - ro).dot(normal) / denom;
        if (t < t_eps || t > t_max) {
            return Eigen::Vector2f(1e6f, 0.0f);
        }

        const Eigen::Vector3f p = ro + t * rd;
        const Eigen::Vector3f rel = p - center;
        const float u = rel.dot(tu);
        const float v = rel.dot(tv);
        const float exponent = 0.5f * ((u * u) / (scale_u * scale_u + 1e-12f)
                                     + (v * v) / (scale_v * scale_v + 1e-12f));
        const float pdf = expf(-exponent);
        return Eigen::Vector2f(t, pdf);
    }
};

}
