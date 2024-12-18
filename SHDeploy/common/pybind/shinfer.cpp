#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>

#include "SHDeploy/shdeploy_infer.h"
namespace SHDeploy {

PYBIND11_MODULE(PySHDeployInfer, m) {
  m.def("version", []() { return "0.0.0.4"; });
  m.def("CreateHanle", []() { return std::make_unique<SHDeployInfer>(); });
  m.def("SetUp",
        [](SHDeployInfer& infer, const std::string& model_dir,
           HWDevice hw_device) { return infer.SetUp(model_dir, hw_device); });
  m.def("Process", [](SHDeployInfer& infer, const PredictorInput& input) {
    return infer.Process(input);
  });
  m.def("GetDetRes", [](SHDeployInfer& infer, DetPredictorOutput& res) {
    return infer.GetRes(res);
  });
  m.def("GetClsRes", [](SHDeployInfer& infer, ClsPredictorOutput& res) {
    return infer.GetRes(res);
  });
  m.def("GetSegRes", [](SHDeployInfer& infer, SegPredictorOutput& res) {
    return infer.GetRes(res);
  });
  m.def("GetInsSegRes", [](SHDeployInfer& infer, InsSegPredictiorOutput& res) {
    return infer.GetRes(res);
  });
}
}  // namespace SHDeploy