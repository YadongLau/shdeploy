#include "trt_backend_impl.h"
namespace SHDeploy {

Logger pxNvLogger = Logger();
bool TrtBackendImpl::LoadRaw(const std::string& model_path) {
  builder_.push_back(nvinfer1::createInferBuilder(pxNvLogger));
  network_.push_back(builder_.back()->createNetworkV2(1U));
  parser_.push_back(nvonnxparser::createParser(*network_.back(), pxNvLogger));
  parser_.back()->parseFromFile(model_path.c_str(), 2);
  return true;
}

bool TrtBackendImpl::LoadEff(const std::string& model_path) {
  std::ifstream ifile(model_path, std::ios::in | std::ios::binary);
  if (!ifile) {
    SHDASSERT(false, "read serialzed file failed : %s",
              predictor_param_.model_path[0].c_str());
    return false;
  }
  ifile.seekg(0, std::ios::end);
  const int kMdsize = ifile.tellg();
  ifile.clear();
  ifile.seekg(0, std::ios::beg);
  std::vector<char> buf(kMdsize);
  ifile.read(&buf[0], kMdsize);
  ifile.close();
  runtime_.push_back(nvinfer1::createInferRuntime(pxNvLogger));
  initLibNvInferPlugins(&pxNvLogger, "");
  engine_.push_back(
      runtime_.back()->deserializeCudaEngine((void*)&buf[0], kMdsize, nullptr));
  return true;
}

bool TrtBackendImpl::BuildEngine(const int workspace_size, bool fp16 = true) {
  config_.push_back(builder_.back()->createBuilderConfig());
  if (fp16 && !builder_.back()->platformHasFastFp16()) {
    SHDWARNING
        << "WARN: your platform has no fastFP16, will try to turn to TF32 Mode";
    fp16 = false;
  }
  if (fp16) {
    SHDINFO << "Build with FP16 Mode";
    config_.back()->setFlag(nvinfer1::BuilderFlag::kFP16);
  } else {
    if (!builder_.back()->platformHasTf32()) {
      SHDWARNING << "WARN: your platform has no TF32, will turn to Normal Mode";
    } else {
      SHDINFO << "Build with TF32 Mode";
      config_.back()->setFlag(nvinfer1::BuilderFlag::kTF32);
    }
  }
  config_.back()->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                     1U << workspace_size);
  engine_.push_back(builder_.back()->buildEngineWithConfig(*network_.back(),
                                                           *config_.back()));
  return true;
}

bool TrtBackendImpl::SaveTrtSerialized(const std::string& model_path) {
  const char* kPtext = strrchr(model_path.c_str(), '.');
  std::string postfix_text(kPtext);
  serialize_model_.push_back(engine_.back()->serialize());
  FILE* out_file;
  std::string save_path = model_path;
  fopen_s(&out_file,
          (save_path.replace(save_path.size() - postfix_text.size(),
                             postfix_text.size(), ".pxeff"))
              .c_str(),
          "wb");

  fwrite(serialize_model_.back()->data(), 1, serialize_model_.back()->size(),
         out_file);
  fclose(out_file);
  delete config_.back();
  delete builder_.back();
  delete network_.back();
  delete parser_.back();
  delete serialize_model_.back();
  return true;
}

bool TrtBackendImpl::SetUp(const PredictorParam& param) { return false; }

bool TrtBackendImpl::Process(const PredictorInput input) { return false; }

bool TrtBackendImpl::Process(const BatchPredictorInput batch_input) {
  return false;
}

bool TrtBackendImpl::GetRes(ClsPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(SegPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(DetPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(InsSegPredictiorOutput& res) { return false; }

bool TrtBackendImpl::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return false;
}
TrtBackendImpl::~TrtBackendImpl() {}
}  // namespace SHDeploy