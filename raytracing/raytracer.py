
import torch

# CUDA extension.
import _raytracing as _backend


class RayTracer():
    """CUDA triangle-BVH ray tracer over a mesh (vertices [N, 3], triangles [M, 3]).

    A miss returns a zero face normal, `prim_idx == -1` and `depth = MAX_DIST` (1e3 in `bvh.cu`).
    """

    def __init__(self, vertices, triangles):
        if torch.is_tensor(vertices): vertices = vertices.detach().cpu().numpy()
        if torch.is_tensor(triangles): triangles = triangles.detach().cpu().numpy()

        assert triangles.shape[0] > 8, "BVH needs at least 8 triangles."

        self.impl = _backend.create_raytracer(vertices, triangles)

    def trace(self, rays_o, rays_d, inplace=False, double_sided=False):
        """Closest hits of rays [..., 3]: positions, face normals, depth and triangle index.

        `inplace` writes positions into `rays_o` and normals into `rays_d`;
        `double_sided` also hits back faces and returns normals facing the ray.
        """
        rays_o = rays_o.float().contiguous()
        rays_d = rays_d.float().contiguous()

        if not rays_o.is_cuda: rays_o = rays_o.cuda()
        if not rays_d.is_cuda: rays_d = rays_d.cuda()

        prefix = rays_o.shape[:-1]
        rays_o = rays_o.view(-1, 3)
        rays_d = rays_d.view(-1, 3)

        N = rays_o.shape[0]

        if not inplace:
            positions = torch.empty_like(rays_o)
            face_normals = torch.empty_like(rays_d)
        else:
            positions = rays_o
            face_normals = rays_d

        depth = torch.empty(N, device=rays_o.device, dtype=torch.float32)
        prim_idx = torch.empty(N, device=rays_o.device, dtype=torch.int32)

        self.impl.trace(rays_o, rays_d, positions, face_normals, depth, prim_idx, double_sided)

        positions = positions.view(*prefix, 3)
        face_normals = face_normals.view(*prefix, 3)
        depth = depth.view(*prefix)
        prim_idx = prim_idx.view(*prefix)

        return positions, face_normals, depth, prim_idx
