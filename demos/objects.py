"""Gaussian objects for virtual object insertion: loading, clean-up and placement.

An object is a dict of CPU tensors holding the raw (pre-activation) per-Gaussian
parameters named in `GAUSSIAN_KEYS`, with the conventions of `GaussianModel`.

    obj = place_object(load_object("<object.pth>"), size=0.5, up="y")
"""

import math
import os

import numpy as np
import torch

from utils.general_utils import load_checkpoint

GAUSSIAN_KEYS = ("xyz", "metallic", "roughness", "base_color", "features_dc",
                 "features_rest", "scaling", "rotation", "opacity")
SPHERE_ALIASES = ("sphere", "mirror_ball", "chrome_ball", "ball")

# Index of each parameter inside the supported checkpoint tuples.
_AEGIR_SLOTS = dict(xyz=1, metallic=2, roughness=3, base_color=4, features_dc=5,
                    features_rest=6, scaling=7, rotation=8, opacity=9)
_IRGS_SLOTS = dict(xyz=1, metallic=2, roughness=3, base_color=4, features_dc=5,
                   features_rest=6, scaling=9, rotation=10, opacity=11)

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def is_sphere(spec):
    """True when `spec` names the synthetic sphere instead of a checkpoint path."""
    return str(spec).strip().lower() in SPHERE_ALIASES


def make_sphere(radius=0.6, num_points=30000):
    """Build a glossy white sphere of surface-aligned Gaussians on a Fibonacci lattice."""
    phi = math.pi * (3.0 - math.sqrt(5.0))
    indices = torch.arange(num_points, dtype=torch.float32)
    y = 1.0 - (indices / float(num_points - 1)) * 2.0
    r = torch.sqrt(1.0 - y * y)
    theta = phi * indices
    dirs = torch.stack([torch.cos(theta) * r, y, torch.sin(theta) * r], dim=1)

    # Quaternion [w, x, y, z] turning the disk normal (+z) onto the outward direction.
    d = dirs[:, 2]
    rotation = torch.stack([1.0 + d, -dirs[:, 1], dirs[:, 0], torch.zeros(num_points)], dim=-1)
    rotation[d < -0.9999] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)

    point_radius = math.sqrt((4.0 * math.pi * (radius ** 2)) / num_points)
    log_scale = math.log(point_radius * 1.5)

    return dict(
        xyz=dirs * radius,
        metallic=torch.full((num_points, 1), -5.0, dtype=torch.float32),
        roughness=torch.full((num_points, 1), -1.0, dtype=torch.float32),
        base_color=torch.full((num_points, 3), 5.0, dtype=torch.float32),
        features_dc=torch.full((num_points, 1, 3), 1.06, dtype=torch.float32),
        features_rest=torch.zeros((num_points, 15, 3), dtype=torch.float32),
        scaling=torch.full((num_points, 2), log_scale, dtype=torch.float32),
        rotation=rotation,
        opacity=torch.full((num_points, 1), 10.0, dtype=torch.float32),
    )


def _has_shape(state, index, n, *tail):
    """True when `state[index]` is a tensor of shape (n, *tail); a `None` entry matches any size."""
    if index >= len(state) or not torch.is_tensor(state[index]):
        return False
    shape = tuple(state[index].shape)
    return (len(shape) == len(tail) + 1 and shape[0] == n
            and all(t is None or s == t for s, t in zip(shape[1:], tail)))


def _detect_layout(state):
    """Return the slot table of a checkpoint tuple, or None when the layout is unknown."""
    if not isinstance(state, (tuple, list)) or len(state) < 2 or not torch.is_tensor(state[1]):
        return None
    n = state[1].shape[0]
    if not _has_shape(state, 1, n, 3):
        return None
    if _has_shape(state, 5, n, 1, 3) and _has_shape(state, 7, n, 1, 3) and _has_shape(state, 9, n, 2):
        slots = _IRGS_SLOTS
    elif len(state) == 16 and _has_shape(state, 5, n, 1, 3) and _has_shape(state, 7, n, 2):
        slots = _AEGIR_SLOTS
    else:
        return None
    expected = dict(xyz=(3,), metallic=(1,), roughness=(1,), base_color=(3,), features_dc=(1, 3),
                    features_rest=(None, 3), scaling=(2,), rotation=(4,), opacity=(1,))
    if all(_has_shape(state, slots[k], n, *expected[k]) for k in GAUSSIAN_KEYS):
        return slots
    return None


def _describe(state):
    """Summarise a checkpoint tuple for the error message."""
    if not isinstance(state, (tuple, list)):
        return type(state).__name__
    return ", ".join("%d:%s" % (i, tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
                     for i, v in enumerate(state))


def _quantiles(xyz, lo, hi):
    """Per-axis `lo` and `hi` quantiles of an (N, 3) tensor, as float64 arrays."""
    q = np.quantile(xyz.detach().cpu().numpy().astype(np.float64), [lo, hi], axis=0)
    return q[0], q[1]


def drop_floaters(obj, min_opacity=0.2):
    """Keep the opaque Gaussians inside their 0.3%-99.7% per-axis quantile box padded by 3%."""
    opaque = torch.sigmoid(obj["opacity"]).squeeze(-1) > min_opacity
    if not bool(opaque.any()):
        raise ValueError(f"No Gaussian has opacity above {min_opacity}.")
    lo, hi = _quantiles(obj["xyz"][opaque], 0.003, 0.997)
    pad = 0.03 * (hi - lo)
    xyz = obj["xyz"].detach().cpu().numpy()
    inside = torch.from_numpy(((xyz >= lo - pad) & (xyz <= hi + pad)).all(axis=1))
    keep = opaque & inside.to(opaque.device)
    return {k: v[keep] for k, v in obj.items()}


def load_object(spec, *, radius=0.6, num_points=30000, min_opacity=0.2):
    """Return the object dict of the synthetic sphere or of an object checkpoint path.

    Checkpoint objects are passed through `drop_floaters` unless `min_opacity` is None.
    """
    if is_sphere(spec):
        return make_sphere(radius=radius, num_points=num_points)
    if not os.path.isfile(spec):
        raise FileNotFoundError(
            f"Object checkpoint not found: {spec!r}. Use one of {SPHERE_ALIASES} or a checkpoint path.")
    checkpoint = load_checkpoint(spec, map_location="cpu")
    state = checkpoint[0] if isinstance(checkpoint, (tuple, list)) and len(checkpoint) > 0 else checkpoint
    slots = _detect_layout(state)
    if slots is None:
        raise ValueError(
            f"Unsupported object checkpoint layout in {spec!r}: expected an AEGIR or an "
            f"IRGS / Ref-Gaussian model tuple, got ({_describe(state)}).")
    obj = {k: state[i].detach().float().cpu() for k, i in slots.items()}
    return obj if min_opacity is None else drop_floaters(obj, min_opacity)


def axis_vector(axis):
    """Unit vector of an axis name ("x", "-y", ...) or of a 3-vector."""
    if isinstance(axis, str):
        name = axis.strip().lower()
        sign = -1.0 if name.startswith("-") else 1.0
        key = name.lstrip("+-")
        if key not in _AXES:
            raise ValueError(f"Unknown axis {axis!r}; use x, y, z, -x, -y or -z.")
        return sign * np.asarray(_AXES[key], dtype=np.float64)
    v = np.asarray(axis, dtype=np.float64)
    return v / np.linalg.norm(v)


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotation_between(a, b):
    """Smallest rotation matrix taking the unit vector `a` onto the unit vector `b`."""
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-8:
        # Opposite vectors: half turn about any axis perpendicular to `a`.
        k = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        k /= np.linalg.norm(k)
        return 2.0 * np.outer(k, k) - np.eye(3)
    K = _skew(np.cross(a, b))
    return np.eye(3) + K + K @ K / (1.0 + c)


def axis_angle_matrix(axis, angle_deg):
    """Rotation matrix of `angle_deg` degrees about the unit vector `axis`."""
    th = math.radians(angle_deg)
    K = _skew(axis)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def rotmat_to_quat(R):
    """Unit quaternion [w, x, y, z] (float32 tensor) of a 3x3 rotation matrix."""
    m = np.asarray(R, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return torch.tensor(q / np.linalg.norm(q), dtype=torch.float32)


def quat_multiply(q1, q2):
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def transform_gaussians(obj, scale=1.0, rotation=None, translation=None):
    """Apply `x -> R (s x) + t` to an object dict; `rotation` is a 3x3 matrix."""
    out = dict(obj)
    device = obj["xyz"].device
    s = float(scale)
    xyz = obj["xyz"] * s
    out["scaling"] = obj["scaling"] + math.log(max(s, 1e-8))
    if rotation is not None:
        R = torch.tensor(np.asarray(rotation), dtype=torch.float32, device=device)
        q = rotmat_to_quat(rotation).to(device)
        xyz = xyz @ R.T
        out["rotation"] = quat_multiply(q.unsqueeze(0).expand_as(obj["rotation"]), obj["rotation"])
    if translation is not None:
        xyz = xyz + torch.tensor(translation, dtype=torch.float32, device=device)
    out["xyz"] = xyz
    return out


def place_object(obj, *, size=None, scale=1.0, up="z", yaw_deg=0.0, upright=True, scene_up="z"):
    """Resize and orient an object about its origin.

    `size` sets the longest extent (1%-99% quantiles) and `scale` multiplies it. With
    `upright` the object axis `up` is turned onto `scene_up`; the yaw is about that axis.
    """
    s = float(scale)
    if size is not None:
        lo, hi = _quantiles(obj["xyz"], 0.01, 0.99)
        s *= float(size) / max(float((hi - lo).max()), 1e-8)
    a = axis_vector(up)
    b = axis_vector(scene_up) if upright else a
    R = axis_angle_matrix(b, yaw_deg) @ rotation_between(a, b)
    return transform_gaussians(obj, scale=s, rotation=None if np.array_equal(R, np.eye(3)) else R)
