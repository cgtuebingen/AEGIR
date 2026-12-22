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
from errno import EEXIST
from os import makedirs, path

import torch


class Timing:
    """Context manager that prints the CUDA time of its body in ms."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record()

    def __exit__(self, type, value, traceback):
        self.end.record()
        torch.cuda.synchronize()
        print(self.name, "elapsed", self.start.elapsed_time(self.end), "ms")


def mkdir_p(folder_path):
    """Create a directory tree, ignoring an existing one."""
    try:
        makedirs(folder_path)
    except OSError as exc:
        if exc.errno == EEXIST and path.isdir(folder_path):
            pass
        else:
            raise


def searchForMaxIteration(folder):
    """Largest N among the `iteration_<N>` entries of `folder`."""
    saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir(folder)]
    return max(saved_iters)


def resolve_mesh_path(args, raise_on_missing=True):
    """Path of the ray-tracer mesh.

    Order: `args.mesh_path`, `<source_path>/scene.ply`, `<source_path>/scene.obj`,
    the cached `<model_path>/scene_extracted.ply`. When none exists, raises or,
    with `raise_on_missing=False`, returns "".
    """
    cli = getattr(args, "mesh_path", "") or ""
    if cli:
        return cli

    source_path = getattr(args, "source_path", "") or ""
    for candidate in ("scene.ply", "scene.obj"):
        cp = os.path.join(source_path, candidate)
        if os.path.exists(cp):
            return cp

    model_path = getattr(args, "model_path", "") or ""
    if model_path:
        cache_path = os.path.join(model_path, "scene_extracted.ply")
        # Cache files of 1000 bytes or less are treated as corrupt.
        if os.path.exists(cache_path):
            try:
                if os.path.getsize(cache_path) > 1000:
                    return cache_path
            except OSError:
                pass

    if not raise_on_missing:
        return ""

    raise RuntimeError(
        "No mesh path available for the BVH ray tracer. "
        "Provide --mesh_path or place scene.ply/scene.obj at "
        "<source_path>/, or run a script that goes through "
        "utils.mesh_extraction.ensure_mesh to auto-extract one."
    )
