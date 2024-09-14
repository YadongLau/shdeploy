#include "ov_backend_impl.h"
#ifdef ENABLE_ENCRYPTION
#include "SHDeploy/common/encryption/include/decrypt.h"
#include "SHDeploy/common/encryption/include/encrypt.h"
#endif
namespace SHDeploy {

ov::Core OVBackendImpl::core_;

bool OVBackendImpl::LoadONNX(const std::string& model_path) {
#ifdef ENABLE_ENCRYPTION
  // serialize_model_->data() 转 std::string
  try {
    if (FILE_POSTFIX(model_path) == ".onnx" ) {
      std::cout << "raw_model" << std::endl;
      raw_model_ = core_.read_model(model_path);
    } else {
      std::cout << "raw_model2" << std::endl;

      std::string buf = encryption::DecryptFromFile(model_path);
      size_t kMdsize = buf.size();
      ov::Tensor tensor_temp;
      raw_model_ = core_.read_model(buf, tensor_temp);
    }

  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  }

#else
  raw_model_ = core_.read_model(model_path);

#endif
  return true;
}
bool OVBackendImpl::InitPreprocess(const std::vector<float>& means,
                                   const std::vector<float>& stds) {
  ov::preprocess::PrePostProcessor ppp(raw_model_);
  ov::preprocess::InputInfo& input = ppp.input(input_tensors_[0].GetName());
  input.tensor()
      .set_element_type(ov::element::u8)
      .set_shape(
          {input_tensors_[0].GetShape()[0], input_tensors_[0].GetShape()[2],
           input_tensors_[0].GetShape()[3], input_tensors_[0].GetShape()[1]})
      .set_layout("NHWC")
      .set_color_format(ov::preprocess::ColorFormat::BGR);
  input.model().set_layout("NCHW");
  input.preprocess()
      .convert_color(ov::preprocess::ColorFormat::RGB)
      .convert_element_type(ov::element::f32)
      .mean(means)
      .scale(stds);
  raw_model_ = ppp.build();
  return true;
}

bool OVBackendImpl::InitProperties() {
  if (ov_opt_.performode_mode == "UNDEFINED") {
    properties_["INFERENCE_NUM_THREADS"] = ov_opt_.num_threads;
    SHDINFO << "Set Inference Num Threads: " << ov_opt_.num_threads
            << std::endl;
    if (ov_opt_.num_streams == -1) {
      properties_["NUM_STREAMS"] = ov::streams::AUTO;
    } else if (ov_opt_.num_streams == -2) {
      properties_["NUM_STREAMS"] = ov::streams::NUMA;
    } else if (ov_opt_.num_streams > 0) {
      properties_["NUM_STREAMS"] = ov_opt_.num_streams;
    }
    SHDINFO << "Set Inference Num Streams: " << ov_opt_.num_streams
            << std::endl;
    if (ov_opt_.affinity == "Core") {
      properties_["AFFINITY"] = "CORE";
    } else if (ov_opt_.affinity == "NUMA") {
      properties_["AFFINITY"] = "NUMA";
    } else if (ov_opt_.affinity == "HYBRID_AWARE") {
      properties_["AFFINITY"] = "HYBRID_AWARE";
    }
    SHDINFO << "Set Inference Affinity: " << ov_opt_.affinity << std::endl;

  } else if (ov_opt_.performode_mode == "LATENCY") {
    properties_.emplace(
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
  } else if (ov_opt_.performode_mode == "THROUGHPUT") {
    properties_.emplace(
        ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
  } else if (ov_opt_.performode_mode == "CUMULATIVE_THROUGHPUT") {
    properties_.emplace(ov::hint::performance_mode(
        ov::hint::PerformanceMode::CUMULATIVE_THROUGHPUT));
  }
  SHDINFO << "Set Inference PerformanceMode " << ov_opt_.performode_mode
          << std::endl;
  return true;
}

bool OVBackendImpl::InitIO() {
  input_tensors_.clear();
  output_tensors_.clear();
  for (auto& model_input : raw_model_->inputs()) {
    std::string name = model_input.get_any_name();
    ov::element::Type t_dtype = model_input.get_element_type();
    auto t_shape = model_input.get_partial_shape();
    input_tensors_.emplace_back(std::move(OVTensor(name, t_shape, t_dtype)));
    SHDINFO << input_tensors_.back().String() << std::endl;
  }
  for (auto& model_output : raw_model_->outputs()) {
    std::string name = model_output.get_any_name();
    ov::element::Type t_dtype = model_output.get_element_type();
    auto t_shape = model_output.get_partial_shape();
    output_tensors_.emplace_back(std::move(OVTensor(name, t_shape, t_dtype)));
    SHDINFO << output_tensors_.back().String() << std::endl;
  }
  return true;
}

bool OVBackendImpl::SetUp(const PredictorParam& param) { return false; }

bool OVBackendImpl::Process(const PredictorInput input) { return false; }

bool OVBackendImpl::Process(const BatchPredictorInput batch_input) {
  return false;
}

bool OVBackendImpl::GetRes(ClsPredictorOutput& res) { return false; }

bool OVBackendImpl::GetRes(SegPredictorOutput& res) { return false; }

bool OVBackendImpl::GetRes(DetPredictorOutput& res) { return false; }

bool OVBackendImpl::GetRes(InsSegPredictiorOutput& res) { return false; }

bool OVBackendImpl::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return false;
}
bool OVBackendImpl::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return false;
}
bool OVBackendImpl::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return false;
}
bool OVBackendImpl::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return false;
}
OVBackendImpl::~OVBackendImpl() {}
}  // namespace SHDeploy