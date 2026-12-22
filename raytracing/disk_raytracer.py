import numpy as np
import torch

# CUDA extension (same module as the triangle RayTracer).
import _raytracing as _backend


class DiskRayTracer:
    """CUDA BVH over the 2D Gaussian disks, returning per-ray transmittance.

    The transmittance alpha-composites every disk a ray hits in `[t_eps, t_max]`.
    Inputs: positions [N, 3], scales [N, 2], rotations [N, 4], opacities [N].
    """

    def __init__(self, positions, scales, rotations, opacities):
        def _np_f32(x, expected_cols):
            if torch.is_tensor(x):
                x = x.detach().cpu().numpy()
            x = np.ascontiguousarray(x, dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != expected_cols:
                raise ValueError(
                    f"Expected (N, {expected_cols}), got {x.shape}"
                )
            return x

        positions = _np_f32(positions, 3)
        scales = _np_f32(scales, 2)
        rotations = _np_f32(rotations, 4)

        if torch.is_tensor(opacities):
            opacities = opacities.detach().cpu().numpy()
        opacities = np.ascontiguousarray(opacities, dtype=np.float32).reshape(-1, 1)

        N = positions.shape[0]
        if not (scales.shape[0] == N
                and rotations.shape[0] == N
                and opacities.shape[0] == N):
            raise ValueError(
                "Inconsistent N across positions/scales/rotations/opacities: "
                f"{positions.shape[0]}, {scales.shape[0]}, "
                f"{rotations.shape[0]}, {opacities.shape[0]}"
            )

        self.num_disks = int(N)
        self.impl = _backend.create_disk_raytracer(
            positions, scales, rotations, opacities
        )

    @torch.no_grad()
    def transmittance(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        rays_n: torch.Tensor,
        t_max: torch.Tensor,
        t_eps: float = 1e-4,
    ) -> torch.Tensor:
        """Transmittance [...] in [0, 1] of rays `rays_o`, `rays_d` [..., 3] up to `t_max` [...].

        `t` is measured in units of `rays_d`. `rays_n` [..., 3] is the normal at the ray
        origin: hits closer than `t_eps / max(|n . d|, 0.1)` are skipped to avoid self-occlusion.
        """
        if rays_o.shape[-1] != 3:
            raise ValueError(f"rays_o must end in 3, got {rays_o.shape}")
        if rays_d.shape[-1] != 3:
            raise ValueError(f"rays_d must end in 3, got {rays_d.shape}")
        if rays_n.shape[-1] != 3:
            raise ValueError(f"rays_n must end in 3, got {rays_n.shape}")
        if rays_o.shape[:-1] != rays_d.shape[:-1]:
            raise ValueError(
                f"rays_o and rays_d must share leading shape, "
                f"got {rays_o.shape} vs {rays_d.shape}"
            )
        if rays_o.shape[:-1] != rays_n.shape[:-1]:
            raise ValueError(
                f"rays_o and rays_n must share leading shape, "
                f"got {rays_o.shape} vs {rays_n.shape}"
            )
        if t_max.shape != rays_o.shape[:-1]:
            raise ValueError(
                f"t_max must match the leading shape of rays_o "
                f"({tuple(rays_o.shape[:-1])}), got {tuple(t_max.shape)}"
            )

        prefix = rays_o.shape[:-1]
        rays_o_flat = rays_o.contiguous().float().view(-1, 3)
        rays_d_flat = rays_d.contiguous().float().view(-1, 3)
        rays_n_flat = rays_n.contiguous().float().view(-1, 3)
        t_max_flat  = t_max.contiguous().float().view(-1)

        if not rays_o_flat.is_cuda:
            rays_o_flat = rays_o_flat.cuda()
        if not rays_d_flat.is_cuda:
            rays_d_flat = rays_d_flat.cuda()
        if not rays_n_flat.is_cuda:
            rays_n_flat = rays_n_flat.cuda()
        if not t_max_flat.is_cuda:
            t_max_flat = t_max_flat.cuda()

        N = rays_o_flat.shape[0]
        if N == 0:
            return torch.empty(prefix, device=rays_o.device, dtype=torch.float32)

        out = torch.empty(N, device=rays_o_flat.device, dtype=torch.float32)

        self.impl.transmittance(
            rays_o_flat, rays_d_flat, rays_n_flat, t_max_flat, out, float(t_eps)
        )

        return out.reshape(prefix)
