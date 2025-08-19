#include "SHDeploy/shdeploy_infer.h"
#include "Windows.h"
#define TIMERSTART(tag) \
  auto tag##_start = std::chrono::steady_clock::now(), tag##_end = tag##_start
#define TIMEREND(tag) tag##_end = std::chrono::steady_clock::now()
#define DURATION_s(tag)                                                \
  printf("%s costs %d s\n", #tag,                                      \
         std::chrono::duration_cast<std::chrono::seconds>(tag##_end -  \
                                                          tag##_start) \
             .count())
#define DURATION_ms(tag, num)                                               \
  printf("%s costs %d ms\n", #tag,                                          \
         std::chrono::duration_cast<std::chrono::milliseconds>(tag##_end -  \
                                                               tag##_start) \
                 .count() /                                                 \
             num);

#ifdef WIN32
#define FILE_SEPARATOR "\\"
#else
#define FILE_SEPARATOR "/"
#endif

const std::string MODEL_DIR = "D:\\workspace\\model";

void test_cls(const SHDeploy::HWDevice& deivce) {
  try {
    SHDeploy::SHDeployInfer infer = SHDeploy::SHDeployInfer();
    std::string model_dir = MODEL_DIR + "/" + "cls";
    std::string img_path = model_dir + "/" + "test.bmp";
    SHDeploy::PredictorInput input;
    SHDeploy::ClsPredictorOutput res;
    infer.SetUp(MODEL_DIR + "/" + "cls", deivce);
    cv::Mat in_mat = cv::imread(img_path);
    for (int i = 0; i < 10; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    int infer_num = 10000;
    TIMERSTART(infer);
    for (int i = 0; i < infer_num; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    TIMEREND(infer);
    DURATION_ms(infer, infer_num);
    std::cout << "res.id: " << res.id << " res.score: " << res.score
              << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error : " << e.what() << '\n';
  }
}

void test_det(const SHDeploy::HWDevice& deivce) {
  try {
    std::cout << "test_det" << std::endl;
    SHDeploy::SHDeployInfer infer = SHDeploy::SHDeployInfer();
    std::string model_dir = MODEL_DIR + FILE_SEPARATOR + "det";
    std::string img_path = model_dir + FILE_SEPARATOR + "test.bmp";
    SHDeploy::PredictorInput input;
    SHDeploy::DetPredictorOutput res;
    infer.SetUp(model_dir, deivce);
    input.img =  cv::imread(img_path);
    for (int i = 0; i < 10; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    int infer_num = 1;
    TIMERSTART(infer);
    for (int i = 0; i < infer_num; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    TIMEREND(infer);
    DURATION_ms(infer, infer_num);
    if(res.instances.size() == 0){
      std::cout << "no instance" << std::endl;
      return;
    }
    auto vis_img = input.img.clone();
    for (auto& bbox : res.instances) {
      // bbox
      cv::rectangle(vis_img, cv::Rect{bbox.x, bbox.y, bbox.w, bbox.h},
                    cv::Scalar(0, 255, 0), 1);
      // text
      cv::putText(vis_img,
                  std::to_string(bbox.id) + ":" + std::to_string(bbox.score),
                  cv::Point(bbox.x, bbox.y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                  cv::Scalar(0, 255, 0), 1);
      std::cout << std::to_string(bbox.id) + ":" + std::to_string(bbox.score)
                << std::endl;
    }
    cv::imwrite(model_dir + "/" + "det_vis.jpg", vis_img);
    std::cout<< "finish" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error : " << e.what() << '\n';
  }
}
void test_obb(const SHDeploy::HWDevice& deivce) {
  try {
    SHDeploy::SHDeployInfer infer = SHDeploy::SHDeployInfer();
    std::string model_dir = MODEL_DIR + "/" + "obb";
    std::string img_path = model_dir + "/" + "test.jpg";
    SHDeploy::PredictorInput input;
    SHDeploy::OBBPredictorOutput res;
    infer.SetUp(model_dir, deivce);
    cv::Mat in_mat = cv::imread(img_path);
    for (int i = 0; i < 1; ++i) {
      input.img = in_mat.clone();
      infer.Process(input);
      infer.GetRes(res);
    }
    int infer_num = 1;
    TIMERSTART(infer);
    for (int i = 0; i < infer_num; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    TIMEREND(infer);
    DURATION_ms(infer, infer_num);
    auto vis_img = input.img.clone();
    for (auto& bbox : res.instances) {
      // Create rotated rectangle
      cv::RotatedRect rotatedRect(cv::Point2f(bbox.x, bbox.y), cv::Size2f(bbox.w, bbox.h), bbox.angle);

      // Get the four vertices
      cv::Point2f vertices[4];
      rotatedRect.points(vertices);

      // Draw lines between the vertices
      for (int i = 0; i < 4; ++i) {
          cv::line(vis_img, vertices[i], vertices[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
      }

      // text
      cv::putText(vis_img,
                  std::to_string(bbox.id) + ":" + std::to_string(bbox.score),
                  cv::Point(bbox.x, bbox.y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                  cv::Scalar(0, 255, 0), 1);
      std::cout << std::to_string(bbox.id) + ":" + std::to_string(bbox.score) << ", angle :" << std::to_string(bbox.angle)
                << std::endl;
    }
    cv::imwrite(model_dir + "/" + "det_vis.jpg", vis_img);
  } catch (const std::exception& e) {
    std::cerr << "error : " << e.what() << '\n';
  }
}
void test_seg(const SHDeploy::HWDevice& deivce) {
  try {
    SHDeploy::SHDeployInfer infer = SHDeploy::SHDeployInfer();
    std::string model_dir = MODEL_DIR + FILE_SEPARATOR + "seg";
    std::string img_path = model_dir + FILE_SEPARATOR + "test.bmp";
    SHDeploy::PredictorInput input;
    SHDeploy::SegPredictorOutput res;
    infer.SetUp(model_dir, deivce);
    input.img = cv::imread(img_path);
    for (int i = 0; i < 10; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    int infer_num = 10;
    TIMERSTART(infer);

    for (int i = 0; i < infer_num; ++i) {
      infer.Process(input);
      infer.GetRes(res);
    }
    TIMEREND(infer);
    DURATION_ms(infer, infer_num);
    cv::Mat res_mask = cv::Mat::zeros(input.img.size(), CV_8UC1);
    for (int i = 0; i < res.mask.size(); ++i) {
      // 绘制结果到原图
      if (i > 0) {
        res_mask += res.mask[i] * 200;
      }
      cv::imwrite(model_dir + "/" + "seg_mask" + std::to_string(i) + ".jpg",
                  res.mask[i] * 100);
    }
    cv::Mat res_img = input.img.clone();
    cv::Mat res_mask_3c;
    cv::cvtColor(res_mask, res_mask_3c, cv::COLOR_GRAY2BGR);
    cv::addWeighted(res_img, 0.5, res_mask_3c, 0.5, 0, res_img);
    cv::imwrite(model_dir + "/" + "seg_res.jpg", res_img);

    std::cout << "label size: " << res.label.size() << std::endl;
    for(auto& label : res.label)
    {
      std::cout << "label: " << label << std::endl;
    }

    // 新增：输出分割实例的label和坐标
    std::cout << "mask size: " << res.mask.size() << ", label size: " << res.label.size() << std::endl;

    

    std::vector<SHDeploy::SegInstance> instances;
    res.GetInstance(instances);
    std::cout << "Seg instances found: " << instances.size() << std::endl;
    for (const auto& inst : instances) {
        std::cout << "Label: " << inst.label << "  Rect: ";
        for (int i = 0; i < 4; ++i) {
            std::cout << "(" << inst.bbrect[i].x << ", " << inst.bbrect[i].y << ") ";
        }
        std::cout << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "error : " << e.what() << '\n';
  }
}

void test_seg_dir(const SHDeploy::HWDevice& deivce) {
  try {
    SHDeploy::SHDeployInfer infer = SHDeploy::SHDeployInfer();
    std::string model_dir = MODEL_DIR + FILE_SEPARATOR + "seg";
    std::string dir_path = model_dir + FILE_SEPARATOR + "test_img";
    std::string res_path = model_dir + FILE_SEPARATOR + "res_img";
    SHDeploy::PredictorInput input;
    SHDeploy::SegPredictorOutput res;
    infer.SetUp(model_dir, deivce);
    std::vector<cv::String> img_paths;
    cv::glob(dir_path + "/*", img_paths);
    for (auto& img_path : img_paths) {
      std::cout << img_path << std::endl;
      cv::Mat in_mat = cv::imread(img_path);
      for (int i = 0; i < 1; ++i) {
        input.img = in_mat.clone();
        infer.Process(input);
        infer.GetRes(res);
      }
      int infer_num = 10;
      // TIMERSTART(infer);
      for (int i = 0; i < infer_num; ++i) {
        input.img = in_mat.clone();
        infer.Process(input);
        infer.GetRes(res);
      }
      // TIMEREND(infer);
      // DURATION_ms(infer, infer_num);
      cv::Mat res_mask = cv::Mat::zeros(in_mat.size(), CV_8UC1);
      for (int i = 0; i < res.mask.size(); ++i) {
        // 绘制结果到原图
        if (i > 0) {
          res_mask += res.mask[i] * 200;
        }
        cv::imwrite(model_dir + FILE_SEPARATOR + "seg_mask" +
                        std::to_string(i) + ".jpg",
                    res.mask[i] * 100);
      }
      cv::Mat res_img = in_mat.clone();
      cv::Mat res_mask_3c;
      cv::cvtColor(res_mask, res_mask_3c, cv::COLOR_GRAY2BGR);
      cv::addWeighted(res_img, 0.5, res_mask_3c, 0.5, 0, res_img);
      std::string res_img_path =
          res_path + "/" + img_path.substr(img_path.find_last_of("\\") + 1);
      std::cout << res_img_path << std::endl;
      cv::imwrite(res_img_path, res_img);
    }
  } catch (const std::exception& e) {
    std::cerr << "error : " << e.what() << '\n';
  }
}

int main() {
  std::vector<SHDeploy::HWDevice> devices_list;
  // devices_list.push_back(SHDeploy::HWDevice::INTEL_CPU);
  devices_list.push_back(SHDeploy::HWDevice::NVIDIA_GPU);
  for (auto device : devices_list) {
    if (device == SHDeploy::HWDevice::INTEL_CPU) {
      std::cout << "#############intel cpu###########" << std::endl;
    } else if (device == SHDeploy::HWDevice::NVIDIA_GPU) {
      std::cout << "#############nvidia gpu#############" << std::endl;
    }
    // test_cls(device);
    test_det(device);
    // test_seg(device);
    // test_seg_dir(device);
    // test_obb(device);
    // getchar();
  }
}