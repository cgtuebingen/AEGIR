#pragma once

#include <Eigen/Dense>
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>
#include <cuda_runtime.h>

namespace raytracing {

// Abstract per-ray shadow-transmittance tracer over a BVH of 2DGS disks.
//
// Mirrors the existing ``RayTracer`` (triangle, closest-hit) but exposes
// a fundamentally different query: per-ray TRANSMITTANCE T in [0, 1]
// computed by alpha-compositing every disk the ray hits along
// ``[t_eps, t_max]``, NOT a closest-hit ``(depth, normal, prim_idx)``.
class DiskRayTracer {
public:
    DiskRayTracer() {}
    virtual ~DiskRayTracer() {}

    // - rays_o:           [N, 3] CUDA float, ray origins.
    // - rays_d:           [N, 3] CUDA float, ray directions (t is along rd
    //                     in the SAME units as ``rd`` -- callers control
    //                     whether ``t`` is arc length by normalising
    //                     ``rd`` themselves).
    // - rays_n:           [N, 3] CUDA float, shading-point normal in world
    //                     space (not necessarily unit; the kernel
    //                     re-normalises). Drives the normal-aware
    //                     self-skip: at a grazing angle the originating
    //                     surface's disk shell extends along the ray by
    //                     ``t_eps / |N . d|``, so the kernel stretches its
    //                     local skip by that 1/cos factor instead of
    //                     using the scalar ``t_eps`` directly.
    // - t_max:            [N]   CUDA float, per-ray cutoff distance.
    // - transmittance_out:[N]   CUDA float, output, in-place.
    // - t_eps:            shadow bias to skip the originating-surface disks.
    virtual void transmittance(
        at::Tensor rays_o,
        at::Tensor rays_d,
        at::Tensor rays_n,
        at::Tensor t_max,
        at::Tensor transmittance_out,
        float t_eps
    ) = 0;
};

// Factory. All inputs are CPU arrays (the BVH build runs on the host;
// disks are copied to the GPU once).
//   positions: [N, 3] float   -- world-space disk centers.
//   scales:    [N, 2] float   -- post-activation world-space std-devs (tu, tv).
//   rotations: [N, 4] float   -- quaternion (w, x, y, z), unit-normalised.
//                                ``utils.general_utils.build_rotation`` /
//                                ``quaternion_to_rotation_matrix`` define
//                                the same convention; columns of R are
//                                local axes -> (tu, tv, normal) = R cols
//                                (0, 1, 2).
//   opacities: [N] float      -- post-sigmoid alphas in [0, 1].
DiskRayTracer* create_disk_raytracer(
    Eigen::Ref<const Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>> positions,
    Eigen::Ref<const Eigen::Matrix<float, Eigen::Dynamic, 2, Eigen::RowMajor>> scales,
    Eigen::Ref<const Eigen::Matrix<float, Eigen::Dynamic, 4, Eigen::RowMajor>> rotations,
    Eigen::Ref<const Eigen::Matrix<float, Eigen::Dynamic, 1, Eigen::ColMajor>> opacities
);

}
