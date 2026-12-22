#include <raytracing/disk_raytracer.h>

#include <raytracing/common.h>
#include <raytracing/disk.cuh>
#include <raytracing/disk_bvh.cuh>
#include <raytracing/gpu_memory.h>

#include <Eigen/Dense>
#include <stdexcept>

using namespace Eigen;
using namespace raytracing;

namespace raytracing {

// Quaternion (w, x, y, z) -> 3x3 rotation. Matches
// ``utils.general_utils.quaternion_to_rotation_matrix`` in the main repo:
//
//   R = [ 1-2(y^2+z^2)   2(xy-wz)     2(xz+wy)   ]
//       [ 2(xy+wz)       1-2(x^2+z^2) 2(yz-wx)   ]
//       [ 2(xz-wy)       2(yz+wx)     1-2(x^2+y^2)]
//
// Columns of R are the local axes in world space; tu, tv, normal are
// columns 0, 1, 2.
static Matrix3f quat_wxyz_to_rotation(float w, float x, float y, float z) {
    // Defensive renormalise (the Python side already normalises, but a
    // single-precision dot of a normalised quaternion can drift by ~1e-7
    // and the rotation matrix formula is sensitive to that).
    const float n = std::sqrt(w * w + x * x + y * y + z * z);
    const float inv = (n > 0.0f) ? (1.0f / n) : 1.0f;
    w *= inv; x *= inv; y *= inv; z *= inv;

    Matrix3f R;
    R(0, 0) = 1.0f - 2.0f * (y * y + z * z);
    R(0, 1) = 2.0f * (x * y - w * z);
    R(0, 2) = 2.0f * (x * z + w * y);
    R(1, 0) = 2.0f * (x * y + w * z);
    R(1, 1) = 1.0f - 2.0f * (x * x + z * z);
    R(1, 2) = 2.0f * (y * z - w * x);
    R(2, 0) = 2.0f * (x * z - w * y);
    R(2, 1) = 2.0f * (y * z + w * x);
    R(2, 2) = 1.0f - 2.0f * (x * x + y * y);
    return R;
}


class DiskRayTracerImpl : public DiskRayTracer {
public:

    DiskRayTracerImpl(
        Ref<const Matrix<float, Dynamic, 3, RowMajor>> positions,
        Ref<const Matrix<float, Dynamic, 2, RowMajor>> scales,
        Ref<const Matrix<float, Dynamic, 4, RowMajor>> rotations,
        Ref<const Matrix<float, Dynamic, 1, ColMajor>> opacities
    ) : DiskRayTracer() {

        const size_t N = positions.rows();
        if (scales.rows()     != (long)N
         || rotations.rows()  != (long)N
         || opacities.rows()  != (long)N) {
            throw std::runtime_error(
                "create_disk_raytracer: positions/scales/rotations/opacities "
                "must agree on N"
            );
        }

        // Build the CPU disk array.
        disks_cpu.resize(N);
        for (size_t i = 0; i < N; ++i) {
            const float w = rotations(i, 0);
            const float x = rotations(i, 1);
            const float y = rotations(i, 2);
            const float z = rotations(i, 3);
            const Matrix3f R = quat_wxyz_to_rotation(w, x, y, z);

            Disk& d  = disks_cpu[i];
            d.center  = positions.row(i).transpose();
            d.tu      = R.col(0);
            d.tv      = R.col(1);
            d.normal  = R.col(2);
            d.scale_u = scales(i, 0);
            d.scale_v = scales(i, 1);
            d.opacity = opacities(i, 0);
        }

        if (!disk_bvh) {
            disk_bvh = DiskBvh::make();
        }
        disk_bvh->build(disks_cpu, /*n_primitives_per_leaf=*/8);

        // Upload the (post-build, REORDERED) disks to GPU. The build's
        // ``std::nth_element`` calls reorder ``disks_cpu`` in place so leaf
        // ranges are contiguous in the post-build layout -- which is exactly
        // what the kernel iterates over.
        disks_gpu.resize_and_copy_from_host(disks_cpu);
    }

    void transmittance(
        at::Tensor rays_o,
        at::Tensor rays_d,
        at::Tensor rays_n,
        at::Tensor t_max,
        at::Tensor transmittance_out,
        float t_eps
    ) override {

        // Shape / type guards. The Python wrapper enforces these too, but
        // the C++ side is the trust boundary against future direct callers.
        const int64_t N = rays_o.size(0);
        if (rays_o.dim() != 2 || rays_o.size(1) != 3) {
            throw std::runtime_error("rays_o must be [N, 3]");
        }
        if (rays_d.dim() != 2 || rays_d.size(1) != 3 || rays_d.size(0) != N) {
            throw std::runtime_error("rays_d must be [N, 3] and match rays_o");
        }
        if (rays_n.dim() != 2 || rays_n.size(1) != 3 || rays_n.size(0) != N) {
            throw std::runtime_error("rays_n must be [N, 3] and match rays_o");
        }
        if (t_max.dim() != 1 || t_max.size(0) != N) {
            throw std::runtime_error("t_max must be [N] and match rays_o");
        }
        if (transmittance_out.dim() != 1 || transmittance_out.size(0) != N) {
            throw std::runtime_error("transmittance must be [N] and match rays_o");
        }

        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        disk_bvh->transmittance_gpu(
            (uint32_t)N,
            rays_o.data_ptr<float>(),
            rays_d.data_ptr<float>(),
            rays_n.data_ptr<float>(),
            t_max.data_ptr<float>(),
            transmittance_out.data_ptr<float>(),
            t_eps,
            disks_gpu.data(),
            stream
        );
    }

    std::vector<Disk>          disks_cpu;
    GPUMemory<Disk>            disks_gpu;
    std::shared_ptr<DiskBvh>   disk_bvh;
};

DiskRayTracer* create_disk_raytracer(
    Ref<const Matrix<float, Dynamic, 3, RowMajor>> positions,
    Ref<const Matrix<float, Dynamic, 2, RowMajor>> scales,
    Ref<const Matrix<float, Dynamic, 4, RowMajor>> rotations,
    Ref<const Matrix<float, Dynamic, 1, ColMajor>> opacities
) {
    return new DiskRayTracerImpl(positions, scales, rotations, opacities);
}

} // namespace raytracing
