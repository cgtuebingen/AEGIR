#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>

#include <torch/extension.h>

#include <raytracing/raytracer.h>
#include <raytracing/disk_raytracer.h>


namespace py = pybind11;
using namespace raytracing;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

py::class_<RayTracer>(m, "RayTracer")
    .def("trace", &RayTracer::trace,
         py::arg("rays_o"),
         py::arg("rays_d"),
         py::arg("positions"),
         py::arg("normals"),
         py::arg("depth"),
         py::arg("prim_idx"),
         py::arg("double_sided") = false);

m.def("create_raytracer", &create_raytracer);

// Disk BVH ray tracer for shadow visibility over the trained 2DGS field.
// Parallel to RayTracer; the two coexist (mesh BVH for indirect-bounce
// colour, disk BVH for shadow transmittance).
py::class_<DiskRayTracer>(m, "DiskRayTracer")
    .def("transmittance", &DiskRayTracer::transmittance,
         py::arg("rays_o"),
         py::arg("rays_d"),
         py::arg("rays_n"),
         py::arg("t_max"),
         py::arg("transmittance_out"),
         py::arg("t_eps"));

m.def("create_disk_raytracer", &create_disk_raytracer);

}