#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import os
import pickle
import random

import numpy as np
import torch


def inverse_sigmoid(x):
    """Logit of `x`."""
    return torch.log(x / (1 - x))


def PILtoTorch(pil_image, resolution):
    """Resize a PIL image and return it as a CHW float tensor in [0, 1]."""
    resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)


def get_expon_lr_func(lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000):
    """Return a step -> lr function: exponential decay from `lr_init` to `lr_final` over `max_steps`.

    With `lr_delay_steps > 0` the rate is also scaled by a factor easing from
    `lr_delay_mult` to 1 over that many steps.
    """
    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            return 0.0
        if lr_delay_steps > 0:
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        if t == 1 and lr_final == 0.0:
            return 0.0
        log_lerp = np.exp(np.log(lr_init + 1e-6) * (1 - t) + np.log(lr_final + 1e-6) * t)
        return delay_rate * log_lerp

    return helper


def strip_lowerdiag(L):
    """Pack the upper triangle of symmetric matrices [N, 3, 3] into [N, 6]."""
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")
    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty


def strip_symmetric(sym):
    """Alias of `strip_lowerdiag`."""
    return strip_lowerdiag(sym)


def build_rotation(r):
    """Convert quaternions [w, x, y, z] to rotation matrices [N, 3, 3]."""
    norm = torch.sqrt(r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3])
    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')
    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_scaling_rotation(s, r):
    """R @ diag(s) for quaternions `r` [N, 4] and scales `s` [N, 3]."""
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]

    return R @ L


def safe_state(silent):
    """Seed the Python, NumPy and PyTorch RNGs and select `cuda:0`."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))


def safe_normalize(x: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """L2-normalize along the last dimension with the norm clamped to `eps`."""
    norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    norm = torch.clamp(norm, min=eps)
    return x / norm


def flip_align_view(normal, viewdir):
    """Flip normals to face the viewer; also returns the mask of normals left unflipped."""
    dotprod = torch.sum(normal * -viewdir, dim=-1, keepdims=True)
    non_flip = dotprod >= 0
    normal_flipped = normal * torch.where(non_flip, 1, -1)
    return normal_flipped, non_flip


def rotation_to_quaternion(R):
    """Convert [N, 3, 3] rotations to unit quaternions [N, 4] in (w, x, y, z) order."""
    r11, r12, r13 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    r21, r22, r23 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    r31, r32, r33 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

    qw = torch.sqrt((1 + r11 + r22 + r33).clamp_min(1e-7)) / 2
    qx = (r32 - r23) / (4 * qw)
    qy = (r13 - r31) / (4 * qw)
    qz = (r21 - r12) / (4 * qw)

    quaternion = torch.stack((qw, qx, qy, qz), dim=-1)
    return torch.nn.functional.normalize(quaternion, dim=-1)


def quaternion_to_rotation_matrix(q):
    """Convert quaternions [N, 4] in (w, x, y, z) order to rotation matrices [N, 3, 3]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    r11 = 1 - 2 * y * y - 2 * z * z
    r12 = 2 * x * y - 2 * w * z
    r13 = 2 * x * z + 2 * w * y

    r21 = 2 * x * y + 2 * w * z
    r22 = 1 - 2 * x * x - 2 * z * z
    r23 = 2 * y * z - 2 * w * x

    r31 = 2 * x * z - 2 * w * y
    r32 = 2 * y * z + 2 * w * x
    r33 = 1 - 2 * x * x - 2 * y * y

    return torch.stack((torch.stack((r11, r12, r13), dim=1),
                        torch.stack((r21, r22, r23), dim=1),
                        torch.stack((r31, r32, r33), dim=1)), dim=1)


def quaternion_multiply(q1, q2):
    """Hamilton product of two batched quaternions (w first)."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((w, x, y, z), dim=1)


def to_builtin(obj):
    """Copy of a nested checkpoint structure with NumPy scalars replaced by Python numbers
    and NumPy arrays by tensors, so the saved file loads with `load_checkpoint`."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    if isinstance(obj, dict):
        return type(obj)((key, to_builtin(value)) for key, value in obj.items())
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_builtin(value) for value in obj)
    return obj


def load_checkpoint(path, map_location=None):
    """`torch.load` restricted to tensors and plain Python containers.

    A checkpoint is a pickle file, and unpickling arbitrary objects can run code.
    Files written by this repository hold tensors, numbers and strings only. A file
    that holds anything else is refused unless the environment variable
    `AEGIR_TRUST_CHECKPOINTS=1` is set, which loads it without restrictions.

    The restricted mode is a safeguard, not a guarantee: PyTorch before 2.6.0, which
    includes the pinned 2.4.1, can be made to run code by a crafted file even with
    `weights_only=True` (CVE-2025-32434). Load files from trusted sources only.
    """
    if os.environ.get("AEGIR_TRUST_CHECKPOINTS") == "1":
        return torch.load(path, map_location=map_location, weights_only=False)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as err:
        raise RuntimeError(
            f"{path} could not be loaded in restricted mode: it is damaged or holds Python objects "
            "other than tensors, numbers and strings (checkpoints of other codebases and AEGIR "
            "checkpoints written before the restricted loader often do). Loading such a file can "
            "run arbitrary code. If you trust where it comes from, set AEGIR_TRUST_CHECKPOINTS=1 "
            f"and run again.\nOriginal error: {str(err).splitlines()[0]}") from err
