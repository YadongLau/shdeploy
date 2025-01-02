#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <memory>
#include "SHDeploy/shdeploy_infer.h"

namespace py = pybind11;
namespace SHDeploy {

PYBIND11_MODULE(PySHDeploy, m) {
    // 版本信息
    m.doc() = "SHDeploy Python bindings";
    m.def("version", []() { return "0.0.0.4"; });

    // 枚举类型绑定
    py::enum_<HWDevice>(m, "HWDevice")
        .value("NVIDIA_GPU", HWDevice::NVIDIA_GPU)  
        .value("INTEL_CPU", HWDevice::INTEL_CPU)
        .value("AMD_CPU", HWDevice::AMD_CPU)
        .export_values();

    // 输入结构体绑定
    py::class_<PredictorInput>(m, "PredictorInput")
        .def(py::init<>())
        .def("set_image", [](PredictorInput& self, py::array_t<uint8_t>& img) {
            self.img = cv::Mat(img.shape(0), img.shape(1), CV_8UC3, (void*)img.data());
        })
        .def("set_threshold", [](PredictorInput& self, float threshold) {
            self.score_threshold = threshold;
        });

    py::class_<DetInstance>(m, "DetInstance")
        .def(py::init<>())
        .def_readwrite("id", &DetInstance::id)
        .def_readwrite("score", &DetInstance::score)
        .def_readwrite("x", &DetInstance::x)
        .def_readwrite("y", &DetInstance::y)
        .def_readwrite("w", &DetInstance::w)
        .def_readwrite("h", &DetInstance::h);

    // 输出结构体绑定
    py::class_<DetPredictorOutput>(m, "DetPredictorOutput")
        .def(py::init<>())
        .def_readwrite("instances", &DetPredictorOutput::instances);


    py::class_<ClsPredictorOutput>(m, "ClsPredictorOutput")
        .def(py::init<>())
        .def_readwrite("id", &ClsPredictorOutput::id)
        .def_readwrite("score", &ClsPredictorOutput::score);

    py::class_<SegPredictorOutput>(m, "SegPredictorOutput")
        .def(py::init<>())
        .def_readwrite("mask", &SegPredictorOutput::mask);

    py::class_<InsSegInstance>(m, "InsSegInstance")
        .def(py::init<>())
        .def_readwrite("id", &InsSegInstance::id)
        .def_readwrite("score", &InsSegInstance::score)
        .def_readwrite("x", &InsSegInstance::x)
        .def_readwrite("y", &InsSegInstance::y)
        .def_readwrite("w", &InsSegInstance::w)
        .def_readwrite("h", &InsSegInstance::h)
        .def_readwrite("mask", &InsSegInstance::mask);

    py::class_<InsSegPredictiorOutput>(m, "InsSegPredictiorOutput")
        .def(py::init<>())
        .def_readwrite("instances", &InsSegPredictiorOutput::instances);

    // 主类绑定
    py::class_<SHDeployInfer>(m, "SHDeployInfer")
        .def(py::init<>())
        .def("SetUp", &SHDeployInfer::SetUp)
        .def("Process", [](SHDeployInfer& self, const PredictorInput& input) {
            return self.Process(input);
        })
        .def("Process", [](SHDeployInfer& self, const BatchPredictorInput& input) {
            return self.Process(input);
        })
        .def("GetRes", [](SHDeployInfer& self, ClsPredictorOutput& res) {
            return self.GetRes(res);
        })
        .def("GetRes", [](SHDeployInfer& self, DetPredictorOutput& res) {
            return self.GetRes(res);
        })
        .def("GetRes", [](SHDeployInfer& self, SegPredictorOutput& res) {
            return self.GetRes(res);
        })
        .def("GetRes", [](SHDeployInfer& self, InsSegPredictiorOutput& res) {
            return self.GetRes(res);
        });

    // 工具函数
    m.def("CreateHandle", []() { 
        return std::make_unique<SHDeployInfer>(); 
    }, py::return_value_policy::take_ownership);
}
}  // namespace SHDeploy