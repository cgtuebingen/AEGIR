<h1 align="center">
  <img src="assets/readme/title.svg" alt="AEGIR: Modeling Area Emitters for Indoor Inverse Rendering using Gaussian Splatting" width="100%">
</h1>

<p align="center">
  <a href="https://mshawkysabae.github.io/"><strong>Mohamed Shawky Sabae</strong></a>
   · 
  <a href="https://graphics.cs.uni-tuebingen.de/team/person?name=Philipp%20Langsteiner"><strong>Philipp Langsteiner</strong></a>
   · 
  <a href="https://graphics.cs.uni-tuebingen.de/team/person?name=Jan-Niklas%20Dihlmann"><strong>Jan-Niklas Dihlmann</strong></a>
   · 
  <a href="https://graphics.cs.uni-tuebingen.de/team/person?name=Hendrik%20Lensch"><strong>Hendrik Lensch</strong></a>
</p>

<p align="center">University of Tübingen</p>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.28635"><img src="https://img.shields.io/badge/arXiv-2606.28635-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2606.28635"></a>
  <a href="https://mshawkysabae.github.io/projects/aegir/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?logo=githubpages&logoColor=white" alt="Project page"></a>
  <img src="https://img.shields.io/badge/Python-3.8-3776ab?logo=python&logoColor=white" alt="Python 3.8">
  <img src="https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.4.1">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-Non--commercial%20research-lightgrey" alt="License"></a>
</p>

<p align="center">
  <img src="assets/readme/teaser.png" alt="AEGIR overview" width="100%">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#rendering-and-evaluation">Evaluation</a> ·
  <a href="#editing-demos">Demos</a> ·
  <a href="#citation">Citation</a>
</p>

AEGIR recovers geometry, physically based materials and **explicit local area emitters** of an indoor scene from multi-view images. Each emitter is an ellipsoid with a learned position, extent, orientation, colour and anisotropic angular emission profile, so the recovered lighting can be edited directly.

- 💡 **Editable lighting.** Emitters can be switched off, recoloured, resized or moved.
- 🪑 **Object insertion.** New objects are lit and shadowed by the recovered emitters.
- 🏠 **Synthetic and real scenes.** Hypersim, FIPT, ScanNet++ and Replica layouts are supported.
- 🖱️ **Interactive viewer.** Edit lights and place objects in the browser.

<table>
  <tr>
    <th align="center">Light editing</th>
    <th align="center">Object insertion</th>
    <th align="center">Light editing (real capture)</th>
  </tr>
  <tr>
    <td><img src="assets/readme/light_editing_bedroom.gif" alt="Light editing in a bedroom"></td>
    <td><img src="assets/readme/object_insertion.gif" alt="Inserted objects lit by the recovered emitters"></td>
    <td><img src="assets/readme/light_editing_office.gif" alt="Light editing in an office"></td>
  </tr>
</table>

## Method

<p align="center">
  <img src="assets/readme/pipeline.png" alt="AEGIR pipeline" width="100%">
</p>

The scene is represented with 2D Gaussians that carry base colour, roughness and metallic values. Emitters are initialised from bright image regions and optimised together with geometry and materials through a Monte Carlo estimate of the rendering equation with multiple importance sampling and ray-traced visibility. Emitters are split and pruned adaptively during optimisation. Training has two stages: a joint stage for geometry, materials and emitters, followed by an emitter-only refinement.

## Installation

The code was developed with Python 3.8, PyTorch 2.4.1 and CUDA 11.8 on an NVIDIA RTX 4090 (24 GB) under Linux.

The three vendored CUDA extensions and [nvdiffrast](https://github.com/NVlabs/nvdiffrast) are compiled during installation. Building them requires the following tools in addition to the PyTorch wheels.

- the CUDA toolkit with the `nvcc` compiler, in the CUDA version of the PyTorch build (11.8). Check with `nvcc --version`.
- a C++ compiler supported by that CUDA version, such as GCC 11 on Linux. Check with `gcc --version`.

Both can be installed into the conda environment, as shown below. Skip that block when the system already provides them.

```bash
git clone https://github.com/cgtuebingen/AEGIR.git aegir && cd aegir
conda env create --file environment.yml
conda activate aegir

# CUDA 11.8 toolkit and GCC 11, only when the system does not provide them
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
conda install -c conda-forge gxx_linux-64=11
conda deactivate && conda activate aegir    # activates the new compiler
export CUDA_HOME=$CONDA_PREFIX              # build against the toolkit of the environment

# nvdiffrast, built against the installed PyTorch
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae

# 2D Gaussian rasterizer, k-nearest-neighbour helper and triangle-mesh ray tracer
pip install submodules/diff-surfel-rasterization submodules/simple-knn submodules/raytracing
```

The ray tracer build uses a system installation of [Eigen](https://libeigen.gitlab.io/) when it finds a supported version and otherwise downloads Eigen 3.3.7, which needs network access.

Rendering, the demos and the relighting evaluation denoise their output with the OptiX denoiser of [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) (`cuda_ad_rgb` variant), which needs an OptiX-capable NVIDIA driver. Training does not use Mitsuba.

The video scripts encode MP4 files with [FFmpeg](https://ffmpeg.org) (`libx264`), which `environment.yml` installs. Without it they still write the frames and skip the video.

### Loading files from other people

**Load checkpoints (`*.pth`, `*.ckpt`) and emitter files (`*.map`) only from sources you trust.** They are pickle files, and loading a crafted one can run arbitrary code on your machine.

AEGIR loads its own checkpoints, emitter files and object checkpoints in PyTorch's restricted mode (`weights_only=True`), which restricts the types it can deserialize. The pinned PyTorch 2.4.1 has a known vulnerability that lets a crafted file run code even in restricted mode ([CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6), fixed in PyTorch 2.6.0). The pin is kept because the results were produced with this version.

- DN-Splatter checkpoints passed via `--dn_splatter_checkpoint` always load without restrictions.
- If restricted mode rejects a trusted legacy AEGIR or object checkpoint, `AEGIR_TRUST_CHECKPOINTS=1` disables restricted loading for all checkpoints and emitter files opened by the command.

The saved configuration (`cfg_args`) is plain text and is read without executing it.

## Data

A scene is a folder with `transforms_train.json`, `transforms_test.json` (NeRF-style camera poses with intrinsics) and a point cloud `points3d.ply`. Two folder layouts are supported and selected with `--dataset`:

| `--dataset` | Used for | Images |
| --- | --- | --- |
| `hypersim` | Hypersim, FIPT-Synthetic, FIPT-Real | `.png`, in the folder named by `file_path` (for example `rgb/` or `Image/`) |
| `scannetpp` | ScanNet++, Replica | `.jpg`, in `rgb/` or `results/` |

Optional per-image inputs are read from folders next to the image folder, with the same file names as the images:

```
<scene>/
├── transforms_train.json
├── transforms_test.json
├── points3d.ply
├── rgb/                 # input images
├── albedo_prior/        # material priors: base colour
├── roughness_prior/     # material priors: roughness
├── metallic_prior/      # material priors: metallic
├── depth/               # depth maps (.npy), used to initialise the emitters
├── masks/               # optional foreground masks
├── mirror_masks/        # optional masks of mirrors, excluded from the losses
└── light_masks/         # optional emitter masks (only with --use_light_mask_init)
```

### Preparing a scene

AEGIR starts from posed images and requires a geometry checkpoint produced outside this repository. Material priors can also be provided.

**1. Poses and point cloud.** `transforms_train.json` and `transforms_test.json` follow the Nerfstudio convention: intrinsics at the top level (`fl_x`, `fl_y`, `cx`, `cy`, `w`, `h`, or only `camera_angle_x`), and one entry per image in `frames` with `file_path` and a 4×4 camera-to-world `transform_matrix` in the OpenGL camera convention (y up, z backwards). `points3d.ply` is a point cloud of the scene in the same world frame, for example from COLMAP or from back-projected depth.

**2. Geometry initialisation.** Train [DN-Splatter](https://github.com/maturk/dn-splatter) with 2D Gaussians on the same scene folder. Monocular normals are estimated first:

```bash
python dn_splatter/scripts/normals_from_pretrain.py --data-dir <scene_dir>

ns-train dn-splatter \
    --pipeline.model.use-depth-loss True --pipeline.model.depth-loss-type EdgeAwareLogL1 --pipeline.model.depth-lambda 0.2 \
    --pipeline.model.use-normal-loss True --pipeline.model.use-normal-tv-loss True --pipeline.model.normal-supervision mono \
    --pipeline.model.two-d-gaussians True \
    normal-nerfstudio --data <scene_dir> --load-3D-points True --load-normals True --load-depths True \
    --normal-format omnidata --load-pcd-normals True \
    --orientation-method none --center-method none --auto-scale-poses False
```

The last three options keep the checkpoint, camera poses and depth maps in the same world frame, as AEGIR requires. Pass the resulting DN-Splatter checkpoint to `--dn_splatter_checkpoint`. For a 30,000-step run, this is typically `nerfstudio_models/step-000029999.ckpt` in the DN-Splatter output folder. ScanNet++ scenes can be trained with DN-Splatter's own `scannetpp` data parser instead of `normal-nerfstudio`.

**3. Depth maps.** `depth/<image_name>.npy` holds one `float32` array of shape `H×W` per image with the depth along the camera z-axis in scene units, rendered from the geometry initialisation. Zeros mark invalid pixels. The maps place the initial emitters in 3D and may have a lower resolution than the images.

**4. Material priors.** Run the inverse renderer of [DiffusionRenderer](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer/) ([code](https://github.com/nv-tlabs/cosmos-transfer1-diffusion-renderer), `cosmos_predict1/diffusion/inference/inference_inverse_renderer.py`) on the input images and store its base colour, roughness and metallic outputs as 8-bit images in `albedo_prior/`, `roughness_prior/` and `metallic_prior/`, each with the file name of its input image. They act as soft priors during optimisation and are resized to the image resolution when loaded. Views without a prior image are trained without the prior, and a warning lists how many are affected.

## Training

```bash
python train.py -s <scene_dir> -m <output_dir> --dataset hypersim \
    --dn_splatter_checkpoint <dn_splatter_checkpoint.ckpt>
```

High-resolution captures such as the ScanNet++ iPhone frames (1920×1440) may require half resolution on a 24 GB GPU. Add `-r 2` to the training command to downsample by a factor of two.

The defaults are the configuration described in the paper: 20,000 iterations, of which the first 15,000 optimise geometry, materials and emitters jointly and the last 5,000 refine the emitters only. Training hyperparameters are available as command-line flags in [`arguments/__init__.py`](arguments/__init__.py).

`run.sh` runs training, evaluation of the held-out views and, optionally, a fly-through video:

```bash
./run.sh <scene_dir> <hypersim|scannetpp> <dn_splatter_checkpoint.ckpt> <output_dir> [gpu] [video: true|false]
```

## Rendering and evaluation

```bash
# Held-out views: images, material and lighting buffers, PSNR / SSIM / LPIPS
python render.py -m <output_dir> --eval --skip_train

# Fly-through along a smooth path through the training cameras (--num_frames sets its length, default 300)
python render_video.py -m <output_dir>
```

`render.py` writes `<output_dir>/test/ours_<iteration>/` with one folder per buffer (`render`, `base_color`, `roughness`, `metallic`, `rend_normal`, `diffuse`, `specular`, `light_direct`, `light_indirect`, `visibility`). It writes aggregate metrics to `<output_dir>/test/nvs_results.json`. Use `--test_stride N` to render every N-th test view. Albedo evaluation reads the stride and view count from `test_stride.json` in the iteration folder. Scripts that load a trained model reuse the settings saved at training time unless a flag is given explicitly.

Further evaluation scripts are in [`eval/`](eval):

```bash
# Albedo against ground truth (per-channel aligned and raw)
python eval/eval_materials.py -m <output_dir> --gt_albedo <gt_albedo_dir>

# Depth and normals against ground truth
python eval/render_geometry.py -m <output_dir> --eval --geo_out <geo_root>/<scene_name>
# add --gt_depth_ray when the ground-truth depth is ray distance (FIPT-Synthetic), --replica for Replica depth maps
python eval/eval_geometry.py --geo_root <geo_root> --source_root <dataset_root> --out <geometry.json>

# Relighting: replace the emitters with a given set (JSON, format in the script header) and compare with relit renders
python eval/eval_relighting.py -m <output_dir> --lights <lights.json> --gt_dir <relit_renders_dir> --out_dir <out>
```

## Editing demos

```bash
# Interactive viewer: edit, add and move emitters or insert objects.
# Open http://localhost:8080. For a remote viewer, forward its port with ssh -L 8080:localhost:8080 <host>.
# The viewer listens on localhost by default. Use --host 0.0.0.0 to listen on all interfaces.
python demos/interactive_demo.py -m <output_dir>

# Relighting sweep and a tour through the recovered buffers, as videos
python demos/demo_reel.py -m <output_dir> --reels relight,montage

# Object insertion: a synthetic sphere, or any object given as a Gaussian checkpoint
python demos/insertion_reel.py -m <output_dir> --objects sphere --materials mirror,glossy,diffuse
python demos/insertion_reel.py -m <output_dir> --objects <object_checkpoint.pth> --size 0.9 --on_floor
```

Object checkpoints can be in AEGIR's own format or in the format of [IRGS](https://github.com/LogosIntelligenceLab/IRGS) / Ref-Gaussian object models.

## Repository layout

<details>
<summary>Show the folder overview</summary>

```
train.py              optimisation
render.py             held-out view rendering and image metrics
render_video.py       fly-through rendering
run.sh                train + evaluate (+ video) for one scene
arguments/            command-line options and their defaults
scene/                scene loading, Gaussian model, local area emitters (emitters.py)
gaussian_renderer/    rasterisation and the rendering-equation estimator
utils/                losses, mesh extraction, camera and image helpers
raytracing/           mesh and Gaussian ray tracers used for visibility
eval/                 material, geometry and relighting evaluation
demos/                interactive viewer, relighting and insertion demos
submodules/           2D Gaussian rasterizer, simple-knn, mesh ray tracer
```

</details>

## To do

- [x] Training code with the paper configuration as defaults.
- [x] Rendering of held-out views and fly-through videos.
- [x] Evaluation scripts for materials, geometry and relighting.
- [x] Interactive viewer for light editing and object insertion.
- [x] Relighting and object-insertion demo videos.
- [ ] Check the released configuration against the numbers reported in the paper for any discrepancies.
- [ ] Add the AEGIR-to-Mitsuba export and the Mitsuba-based evaluation.

## Citation

BibTeX for the [arXiv preprint](https://arxiv.org/abs/2606.28635).

```bibtex
@misc{sabae2026aegirmodelingareaemitters,
      title={AEGIR: Modeling Area Emitters for Indoor Inverse Rendering using Gaussian Splatting},
      author={Mohamed Shawky Sabae and Philipp Langsteiner and Jan-Niklas Dihlmann and Hendrik Lensch},
      year={2026},
      eprint={2606.28635},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.28635},
}
```

## Acknowledgements

This work has been supported by the Deutsche Forschungsgemeinschaft (DFG) – EXC number 2064/1 – Project number 390727645 and SFB 1233, TP 2, Project number 276693517, and by the International Max Planck Research School for Intelligent Systems (IMPRS-IS).

<p align="center">
  <a href="https://uni-tuebingen.de/en/"><img src="assets/readme/logo_uni_tuebingen.png" alt="University of Tübingen" height="56"></a>
      
  <a href="https://imprs.is.mpg.de/"><img src="assets/readme/logo_imprs_is.png" alt="International Max Planck Research School for Intelligent Systems (IMPRS-IS)" height="56"></a>
</p>

This code builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and [IRGS](https://github.com/LogosIntelligenceLab/IRGS), and uses [DN-Splatter](https://github.com/maturk/dn-splatter) for geometry initialisation and [DiffusionRenderer](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer/) for material priors.

## License

See [LICENSE.md](LICENSE.md). The code inherits the non-commercial research licence of 3D Gaussian Splatting.
