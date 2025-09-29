#include "chopsticks.h"
namespace SHDeploy {
namespace Solution {
Chopsticks::~Chopsticks()=default;

bool Chopsticks::SetUp(const PredictorParam& param) {
      config_ = ChopsticksYamlParser(param.config_path[0]);
      SHDINFO << "config_: " << config_.String() << std::endl;
      option_ = config_.task_opt;
      // model map
      for(auto &[key, value] : option_.model_dir) {
    SHDINFO << "model: " << key << " path: " << value << std::endl;
    PredictorParam param;
    std::string config_path =
        value + "/config" + TO_STRING(SHDEPLOY_CONFIG_POSTFIX);
    if (std::filesystem::exists(config_path)) {
      param.config_path.emplace_back(config_path);
    } else {
      // version compatibility
      param.config_path.emplace_back(value + "/config.yaml");
    }
    param.model_path.emplace_back(value + "/model");
    if (std::filesystem::exists(param.model_path[0] +
                                    TO_STRING(SHDEPLOY_T_MODEL_POSTFIX))) {
            param.model_path[0] += TO_STRING(SHDEPLOY_T_MODEL_POSTFIX);
    } else if (std::filesystem::exists(param.model_path[0] + ".trt")) {
        // version compatibility
        param.model_path[0] += ".trt";
    } else {
        if (std::filesystem::exists(param.model_path[0] +
                                    TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
        param.model_path[0] += TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        } else {
        // version compatibility
        param.model_path[0] += ".onnx";
        }
    }
    if (key == "seg_chopsticks") {
      seg_chopsticks_config_ = TrtSegYamlParser(param.config_path[0]);
      SHDINFO << "seg_chopsticks_config_: \n" << seg_chopsticks_config_.String() << std::endl;
      seg_chopsticks_ = std::make_shared<TrtGeneralSeg>();
      seg_chopsticks_->LoadModel(param.model_path[0]);
      seg_chopsticks_->SetUp(param);
      seg_chopsticks_->InitIO();

      Op::OpFusedReorderBGR2RGBNormalizationResizeParam op_param;
      op_param.dst_height = seg_chopsticks_config_.opt.input_opt.height;
      op_param.dst_width = seg_chopsticks_config_.opt.input_opt.width;
      op_param.means = {0.f,0.f,0.f};
      op_param.stds = {255.f,255.f,255.f};
      seg_chopsticks_op_.SetParam(std::make_shared<SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationResizeParam>(op_param));
      size_t seg_res_c = seg_chopsticks_->GetOutputTensors()[0].GetDims().d[1];
      size_t seg_res_h = seg_chopsticks_->GetOutputTensors()[0].GetDims().d[2];
      size_t seg_res_w = seg_chopsticks_->GetOutputTensors()[0].GetDims().d[3];

      uint8_res.SetData({1,seg_res_h,seg_res_w,seg_res_c},SHDeploy::DataType::UINT8,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
      Op::OpTypeCastParam type_cast_param;
      type_cast_param.src_type = SHDeploy::DataType::INT32;
      type_cast_param.dst_type = SHDeploy::DataType::UINT8;
      int32_to_uint8_type_cast_op_.SetParam(std::make_shared<Op::OpTypeCastParam>(type_cast_param));
      Op::OpMaskToBBoxParam mask_to_bbox_param;
      mask_to_bbox_param.width = seg_res_w;
      mask_to_bbox_param.height = seg_res_h;
      mask_to_bbox_op_.SetParam(std::make_shared<Op::OpMaskToBBoxParam>(mask_to_bbox_param));
      bbox_res.SetData({50,4},SHDeploy::DataType::INT32,SHDeploy::LayoutType::BCHW,SHDeploy::Device::CUDA,true,-1);
    } else if (key == "head_tail_det") {
      head_tail_det_config_ = TrtDetYamlParser(param.config_path[0]);
      SHDINFO << "head_tail_det_config_: \n " << head_tail_det_config_.String() << std::endl;
      head_tail_det_ = std::make_shared<TrtYOLOV8Det>();
      head_tail_det_->LoadModel(param.model_path[0]);
      head_tail_det_->SetUp(param);
      head_tail_det_->InitIO();
      // head_tail_det_stream_ = head_tail_det_->GetStream();
      Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam head_tail_det_op_param;
      head_tail_det_op_param.dst_height = head_tail_det_config_.opt.input_opt.height;
      head_tail_det_op_param.dst_width = head_tail_det_config_.opt.input_opt.width;
      head_tail_det_op_param.pad_value = 114;
      head_tail_det_op_param.means = {0.f,0.f,0.f};
      head_tail_det_op_param.stds = {255.f,255.f,255.f};
      head_tail_det_op_.SetParam(std::make_shared<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(head_tail_det_op_param));
    } else if (key == "defect_det") {
      defect_det_config_ = TrtDetYamlParser(param.config_path[0]);
      SHDINFO << "defect_det_config_: \n" << defect_det_config_.String() << std::endl;
      defect_det_ = std::make_shared<TrtYOLOV8Det>();
      defect_det_->LoadModel(param.model_path[0]);
      defect_det_->SetUp(param);
      defect_det_->InitIO();
      Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam defect_det_op_param;
      defect_det_op_param.dst_height = defect_det_config_.opt.input_opt.height;
      defect_det_op_param.dst_width = defect_det_config_.opt.input_opt.width;
      defect_det_op_param.pad_value = 114;
      defect_det_op_param.means = {0.f,0.f,0.f};
      defect_det_op_param.stds = {255.f,255.f,255.f};
      defect_det_op_.SetParam(std::make_shared<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(defect_det_op_param));
    }
  }
  // init input tensor mat
  input_tensor_mat_.SetData({1,2048,2048,3},SHDeploy::DataType::INT8,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
  cudaStreamCreate(&stream_);
  
  return true;
}

bool Chopsticks::Process(const PredictorInput input) {
  input_shape_list_.clear();
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  // copy input to input tensor mat
  input_tensor_mat_.CopyFromMat(input.img, SHDeploy::Device::CUDA,true,stream_,-1);
  /*
  ############################################################
  model 1: seg_chopsticks
  */
  seg_chopsticks_op_.Run(input_tensor_mat_,seg_chopsticks_->GetInputTensors()[0].GetSHDTensor(),stream_);  
  seg_chopsticks_->GetContext()->enqueueV3(stream_);
  // cast int32 to uint8
  int32_to_uint8_type_cast_op_.Run(seg_chopsticks_->GetOutputTensors()[0].GetSHDTensor(),uint8_res,stream_);
  // maskToBBox
  mask_to_bbox_op_.Run(uint8_res,bbox_res,stream_);
  // bbox_res to CPU
  bbox_res.To(SHDeploy::Device::CPU,stream_);

  cudaStreamSynchronize(stream_);
  // shape: {1,num_labels,4}
  int32_t* h_outbb = reinterpret_cast<int32_t*>(bbox_res.HostData());
  int num_bboxs = bbox_res.Shape()[0];
  if(num_bboxs == 0) {
    return true;
  }
  // write min_x,max_x,min_y,max_y to rois
  rois_.clear();
  for(int i = 0; i < num_bboxs; i++) {
    int ori_w = input_shape_list_[0].second;
    int ori_h = input_shape_list_[0].first;
    // convert coordinates from det_w,det_h to ori_w,ori_h
    int det_w = seg_chopsticks_->GetOutputTensors()[0].GetDims().d[3];
    int det_h = seg_chopsticks_->GetOutputTensors()[0].GetDims().d[2];
    float scale_w = (float)ori_w / det_w;
    float scale_h = (float)ori_h / det_h;
    int x_offset = (det_w * scale_w - ori_w) / 2;
    int y_offset = (det_h * scale_h - ori_h) / 2;
    int min_x = h_outbb[i * 4] * scale_w + x_offset;
    int max_x = h_outbb[i * 4 + 1] * scale_w + x_offset;
    int min_y = h_outbb[i * 4 + 2] * scale_h + y_offset;
    int max_y = h_outbb[i * 4 + 3] * scale_h + y_offset;
    rois_.push_back(Op::ROI(min_x,min_y,max_x,max_y));
    
  }
  all_slide_rois_.clear();
  all_slide_rois_ = SildeWidowsRoiHorizontal(rois_, option_.slide_patch_num, option_.slide_overlap_pixel);
  /*
  ############################################################
  model 2: head_tail_det
  */
  head_tail_det_op_.Run(input_tensor_mat_,head_tail_det_->GetInputTensors()[0].GetSHDTensor(),stream_);
  head_tail_det_->GetContext()->enqueueV3(stream_);

  /*
  ############################################################
  model 3: defect_det
  */
  // set ROI vector
  // 1. get op_param
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(defect_det_op_.GetParam());
  // 2. set rois
  defect_det_res_.clear();
  for(auto &slide_rois_group : all_slide_rois_) {
    op_param->SetROIs(slide_rois_group);
    // 3. run
    defect_det_op_.Run(input_tensor_mat_,defect_det_->GetInputTensors()[0].GetSHDTensor(),stream_);
    defect_det_->GetContext()->enqueueV3(stream_);
    // 4. to cpu
    for(auto &out_tensor : defect_det_->GetOutputTensors()) {
      out_tensor.To(SHDeploy::Device::CPU,stream_);
    }
    cudaStreamSynchronize(stream_);
    // 5. get res
    DetPredictorOutput res;
    GetDefectDetResByROI(res, slide_rois_group);
    defect_det_res_.push_back(res);
  }
  return true;
}

bool Chopsticks::Process(
    const BatchPredictorInput batch_input) {
  return false;
}

bool Chopsticks::GetRes(CustomPredictorOutput& res) {
  // seg_res
  res.Reset();
  SegPredictorOutput seg_res;
  GetSegChopsticksRes(seg_res);
  // head_tail_det_res
  DetPredictorOutput head_tail_det_res;
  GetHeadTailDetRes(head_tail_det_res);
  // set seg_chopsticks to res
  res.seg_res["seg_chopsticks"].push_back(seg_res);
  // set head_tail_det to res
  res.det_res["head_tail_det"].push_back(head_tail_det_res);
  // set defect_det to res
  for(auto &defect_det_res : defect_det_res_) {
    res.det_res["defect_det"].push_back(defect_det_res);
  }
  // set slide_rois to res
  // 1. transform slide_rois to DetInstance{x,y,w,h,score,id}
  // 2. set to res
  std::vector<DetPredictorOutput> rois_det_res;
  for(auto &slide_rois_group : all_slide_rois_) {
    DetPredictorOutput slide_rois;
    for(auto &roi : slide_rois_group) {
      DetInstance ins;
      ins.x = roi.min_x;
      ins.y = roi.min_y;
      ins.w = roi.max_x - roi.min_x;
      ins.h = roi.max_y - roi.min_y;
      ins.score = 0.f;
      ins.id = 0;
      slide_rois.instances.push_back(ins);
    }
    rois_det_res.push_back(slide_rois);
  }
  res.det_res["slide_rois"] = rois_det_res;
  return true;
}

bool Chopsticks::GetBatchRes(
    std::vector<CustomPredictorOutput>& res) {
  return false;
}

bool Chopsticks::GetSegChopsticksRes(
    SegPredictorOutput& res) {
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  uint8_res.To(SHDeploy::Device::CPU,stream_);
  cv::Mat seg_res = cv::Mat(uint8_res.Height(),uint8_res.Width(),CV_8UC1,uint8_res.HostData());
  res.mask.resize(1);
  cv::resize(seg_res,res.mask[0],cv::Size(ori_w,ori_h));

  return true;
}

bool Chopsticks::GetHeadTailDetRes(
    DetPredictorOutput& res) {
  /*
   ouput_tensors:
                  num_det,
                  bboxes,
                  scores,
                  classes
  */
  for(auto &out_tensor : head_tail_det_->GetOutputTensors()) {
    out_tensor.To(SHDeploy::Device::CPU,stream_);
  }
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(head_tail_det_op_.GetParam());
  float scale = op_param->scale;
  res.instances.clear();
  int det_w = head_tail_det_->GetInputTensors()[0].GetDims().d[3];
  int det_h = head_tail_det_->GetInputTensors()[0].GetDims().d[2];
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  int x_offset = (det_w * scale - ori_w) / 2;
  int y_offset = (det_h * scale - ori_h) / 2;
  int* det_num = static_cast<int*>(head_tail_det_->GetOutputTensors()[0].HostData());
  float* bboxes = static_cast<float*>(head_tail_det_->GetOutputTensors()[1].HostData());
  float* scores = static_cast<float*>(head_tail_det_->GetOutputTensors()[2].HostData());
  int* classes = static_cast<int*>(head_tail_det_->GetOutputTensors()[3].HostData());
  for (int i = 0; i < det_num[0]; i++) {

    DetInstance ins;
    float score = scores[i];
    float x0 = bboxes[i * 4] * scale - x_offset;
    float y0 = bboxes[i * 4 + 1] * scale - y_offset;
    float x1 = bboxes[i * 4 + 2] * scale - x_offset;
    float y1 = bboxes[i * 4 + 3] * scale - y_offset;
    x0 = std::max(std::min(x0, (float)(ori_w - 1)), 0.f);
    y0 = std::max(std::min(y0, (float)(ori_h - 1)), 0.f);
    x1 = std::max(std::min(x1, (float)(ori_w - 1)), 0.f);
    y1 = std::max(std::min(y1, (float)(ori_h - 1)), 0.f);
    ins.score = score;
    ins.id = classes[i];
    ins.x = x0;
    ins.y = y0;
    ins.w = x1 - x0;
    ins.h = y1 - y0;
    res.instances.push_back(ins);
  }
  return true;
}

bool Chopsticks::GetDefectDetResByROI(
    DetPredictorOutput& res, const std::vector<Op::ROI>& rois) {
  /*
   ouput_tensors:
                  num_det,
                  bboxes,
                  scores,
                  classes
  */
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(defect_det_op_.GetParam());
  res.instances.clear();
  int det_w = defect_det_->GetInputTensors()[0].GetDims().d[3];
  int det_h = defect_det_->GetInputTensors()[0].GetDims().d[2];
  int max_out_bbox_num = defect_det_config_.opt.task_opt.max_bbox_num;
  int* det_num = static_cast<int*>(defect_det_->GetOutputTensors()[0].HostData());
  float* bboxes = static_cast<float*>(defect_det_->GetOutputTensors()[1].HostData());
  float* scores = static_cast<float*>(defect_det_->GetOutputTensors()[2].HostData());
  int* classes = static_cast<int*>(defect_det_->GetOutputTensors()[3].HostData());
  for(int roi_idx = 0; roi_idx < rois.size(); roi_idx++) {
    float scale = 1.f / op_param->scales[roi_idx];
    int ori_w = rois[roi_idx].max_x - rois[roi_idx].min_x;
    int ori_h = rois[roi_idx].max_y - rois[roi_idx].min_y;
    int x_offset = (det_w * scale - ori_w) / 2;
    int y_offset = (det_h * scale - ori_h) / 2;
    for (int i = 0; i < det_num[roi_idx]; i++) {
      DetInstance ins;
      float score = scores[i + roi_idx * max_out_bbox_num];
      float x0 = bboxes[i * 4 + roi_idx * 4 * max_out_bbox_num] * scale - x_offset + rois[roi_idx].min_x;
      float y0 = bboxes[i * 4 + 1 + roi_idx * 4 * max_out_bbox_num] * scale - y_offset + rois[roi_idx].min_y;
      float x1 = bboxes[i * 4 + 2 + roi_idx * 4 * max_out_bbox_num] * scale - x_offset + rois[roi_idx].min_x;
      float y1 = bboxes[i * 4 + 3 + roi_idx * 4 * max_out_bbox_num] * scale - y_offset + rois[roi_idx].min_y;
      x0 = std::max(std::min(x0, (float)(rois[roi_idx].max_x - 1)), 0.f);
      y0 = std::max(std::min(y0, (float)(rois[roi_idx].max_y - 1)), 0.f);
      x1 = std::max(std::min(x1, (float)(rois[roi_idx].max_x - 1)), 0.f);
      y1 = std::max(std::min(y1, (float)(rois[roi_idx].max_y - 1)), 0.f);
      ins.score = score;
      ins.id = classes[i + roi_idx * max_out_bbox_num];
      ins.x = x0;
      ins.y = y0;
      ins.w = x1 - x0;
      ins.h = y1 - y0;
      res.instances.push_back(ins);
      }
  }
  return true;
}

std::vector<std::vector<SHDeploy::Op::ROI>> Chopsticks::SildeWidowsRoiHorizontal(
    const std::vector<SHDeploy::Op::ROI>& rois, int slide_patch_num,
    int overlap_pixel) {
  std::vector<std::vector<SHDeploy::Op::ROI>> slide_rois;
  for(int j = 0; j < rois.size(); j++) {
    std::vector<SHDeploy::Op::ROI> slide_roi_group;
    int roi_w = rois[j].max_x - rois[j].min_x;
    int roi_h = rois[j].max_y - rois[j].min_y;
    int base_width = roi_w / slide_patch_num;
    int slide_width = base_width + overlap_pixel;
    int last_window_width = slide_width;
    
    int stride = base_width;
    
    for (int i = 0; i < slide_patch_num; ++i) {
      int start_x = rois[j].min_x + i * stride;
      
      if (i == slide_patch_num - 1) {
        int end_x = rois[j].max_x;
        start_x = std::max(rois[j].min_x, end_x - slide_width);
      }
      
      int end_x = start_x + slide_width;
      
      start_x = std::max(start_x, rois[j].min_x);
      end_x = std::min(end_x, rois[j].max_x);
      
      SHDeploy::Op::ROI slide_roi;
      slide_roi.min_x = start_x;
      slide_roi.min_y = rois[j].min_y;
      slide_roi.max_x = end_x;
      slide_roi.max_y = rois[j].max_y;
      slide_roi_group.push_back(slide_roi);
 
    }
    
    slide_rois.push_back(slide_roi_group);
  }
  return slide_rois;
}

REGISTER_SOLUTIONMODEL("Chopsticks", Chopsticks);
}// namespace Solution
}// namespace SHDeploy

