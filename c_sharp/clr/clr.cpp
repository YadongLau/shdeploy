#include "clr.h"

#include <msclr/marshal_cppstd.h>

#include <iostream>
#include <string>

#include "Windows.h"
// #include "common/Log/Appenders/ColorConsoleAppender.h"
// #include "common/Log/Log.h"
using namespace msclr::interop;
using namespace System;
namespace SHDeployCS {

// ref struct Glocker
// {
//   static Object ^ g_locker = gcnew Object(); // 定义全局锁对象
// };
// static bool g_bIsLogInit = false;
// bool LogInit()
// {
//   if (g_bIsLogInit)
//     return true;
//   std::string logPath = "logs/c_sharp_execute_log.txt";
//   static plog::RollingFileAppender<plog::TxtFormatter> fileAppender(
//       logPath.c_str(), 10000000, 1000);
//   plog::init(plog::info, &fileAppender);
//   g_bIsLogInit = true;
//   return true;
// }
void _regular_bbox(int h, int w, SHDeploy::DetPredictorOutput &res) {
  for (auto &res_item : res.instances) {
    res_item.x = std::max(0, std::min(res_item.x, w - 1));
    res_item.y = std::max(0, std::min(res_item.y, h - 1));
    res_item.w = std::max(0, std::min(res_item.x + res_item.w, w - 1)) - res_item.x;
    res_item.h = std::max(0, std::min(res_item.y + res_item.h, h - 1)) - res_item.y;
  }
}

void _regular_rbbox(int h, int w, SHDeploy::OBBPredictorOutput &res) {
  for (auto &res_item : res.instances) {
    res_item.x = std::max(0, std::min(res_item.x, w - 1));
    res_item.y = std::max(0, std::min(res_item.y, h - 1));
    res_item.w = std::max(0, std::min(res_item.x + res_item.w, w - 1)) - res_item.x;
    res_item.h = std::max(0, std::min(res_item.y + res_item.h, h - 1)) - res_item.y;
  }
}

void _regular_mask(int h, int w, SHDeploy::SegPredictorOutput &res) {
  for (auto &res_item : res.mask) {
    if (res_item.rows != h || res_item.cols != w) {
      res_item = res_item(cv::Rect(0, 0, w, h));
    }
  }
}

// ErrorInfo BitMap2Mat(System::Drawing::Bitmap ^ image,
//                      System::Drawing::Imaging::BitmapData ^ % bitmapData,
//                      cv::Mat &output) {
//   try {
//     if (image == nullptr) {
//       return ErrorInfo::FAILED_DATA_NULL;
//     }

//     int imgH = image->Height;
//     int imgW = image->Width;

//     int channel = 3;
//     int imgtype = 0;
//     // LOGI << "imgH: " << imgH << " imgW: " << imgW << " channel: " << channel
//     // << std::endl;
//     if (image->PixelFormat ==
//         System::Drawing::Imaging::PixelFormat::Format8bppIndexed) {
//       channel = 1;
//       imgtype = CV_8UC1;
//     } else if (image->PixelFormat ==
//                System::Drawing::Imaging::PixelFormat::Format24bppRgb) {
//       channel = 3;
//       imgtype = CV_8UC3;
//     } else if (image->PixelFormat ==
//                System::Drawing::Imaging::PixelFormat::Format32bppArgb) {
//       channel = 4;
//       imgtype = CV_8UC4;
//     } else if (image->PixelFormat ==
//                System::Drawing::Imaging::PixelFormat::Format32bppRgb) {
//       channel = 3;
//       imgtype = CV_8UC3;
//     } else {
//       return ErrorInfo::FAILED_DATA_FORMAT;
//     }

//     bitmapData = image->LockBits(
//         System::Drawing::Rectangle(0, 0, imgW, imgH),
//         System::Drawing::Imaging::ImageLockMode::ReadWrite, image->PixelFormat);
//     int actualwidth = imgW * channel;
//     int offset = bitmapData->Stride - actualwidth;

//     int posScan = 0, posReal = 0;

//     if (0 != offset) {
//       int step = ((imgW * channel * 8 + 31) / 32) * 4;
//       output = cv::Mat(imgH, imgW, imgtype, (void *)(bitmapData->Scan0), step);
//     } else {
//       output = cv::Mat(imgH, imgW, imgtype, (void *)(bitmapData->Scan0));
//     }
//     return ErrorInfo::SUCCESS;

//   } catch (const std::exception &e) {
//     return ErrorInfo::FAILED_DATA_FORMAT;
//   }
// }

// ErrorInfo Byte2Mat(byte *input, int w, int h, int ch, cv::Mat &output) {
//   int n_bytes = w * h * ch;
//   if (input == nullptr) {
//     return ErrorInfo::FAILED_DATA_NULL;
//   }
//   switch (ch) {
//     case 1: {
//       output = cv::Mat(h, w, CV_8UC1, input);
//       break;
//     }
//     case 3: {
//       output = cv::Mat(h, w, CV_8UC3, input);
//       break;
//     }
//     case 4: {
//       output = cv::Mat(h, w, CV_8UC4, input);
//       break;
//     }
//     default: {
//       return ErrorInfo::FAILED_DATA_FORMAT;
//     }
//   }
//   return ErrorInfo::SUCCESS;
// }

// ErrorInfo Mat2Bitmap(cv::Mat image, System::Drawing::Bitmap ^ % output) {
//   if (image.empty()) {
//     return ErrorInfo::FAILED_GET_RESULT;
//   }
//   cv::Mat temp;
//   int height = image.rows;
//   int width = image.cols;
//   if ((width % 4) != 0) {
//     width = (width / 4 + 1) * 4;
//     temp = cv::Mat::zeros(image.rows, width, image.type());
//     cv::Rect roi = cv::Rect(0, 0, image.cols, image.rows);
//     image.copyTo(temp(roi));
//   } else {
//     temp = image.clone();
//   }

//   if (image.type() == CV_8UC1) {
//     // cv::cvtColor(temp, temp, cv::COLOR_GRAY2BGR);
//     output = gcnew System::Drawing::Bitmap(
//         temp.cols, temp.rows,
//         System::Drawing::Imaging::PixelFormat::Format8bppIndexed);
//   } else if (image.type() == CV_8UC3) {
//     // cv::cvtColor(temp, temp, cv::COLOR_BGR2RGB);
//     output = gcnew System::Drawing::Bitmap(
//         temp.cols, temp.rows,
//         System::Drawing::Imaging::PixelFormat::Format24bppRgb);
//   }

//   System::Drawing::Imaging::BitmapData ^ bmpData = output->LockBits(
//       System::Drawing::Rectangle(0, 0, width, height),
//       System::Drawing::Imaging::ImageLockMode::ReadWrite, output->PixelFormat);

//   memcpy((char *)bmpData->Scan0.ToPointer(), temp.data,
//          temp.rows * temp.cols * temp.channels());
//   temp.release();
//   temp.deallocate();

//   output->UnlockBits(bmpData);
//   return ErrorInfo::SUCCESS;
// }

// ErrorInfo SHBasePredictor::SetLogPath(System::String ^ log_path) {
//   return ErrorInfo();
// }

// ErrorInfo SHBasePredictor::SetVerbose(bool value) { return ErrorInfo(); }

// ErrorInfo SHBasePredictor::GetVerbose() { return ErrorInfo(); }

ErrorInfo SHCLSPredictor::Process(System::Drawing::Bitmap ^ input,
                                  ClsPredictorOutput ^ % res) {
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::ClsPredictorOutput pre_res;
  pre_input.img = dst;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  res->id = pre_res.id;
  res->score = pre_res.score;
  input->UnlockBits(bitmapData);
  return ErrorInfo::SUCCESS;
}

ErrorInfo SHCLSPredictor::Process(array<System::Byte> ^ input, int width,
                                  int height, int channels,
                                  ClsPredictorOutput ^ % res) {
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::ClsPredictorOutput pre_res;
  pre_input.img = dst;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  res->id = pre_res.id;
  res->score = pre_res.score;
  return ErrorInfo::SUCCESS;
}

ErrorInfo SHDetPredictor::Process(System::Drawing::Bitmap ^ input,
                                  DetPredictorOutput ^ % res) {
  System::Threading::Monitor::Enter(locker_);  // 进入锁定状态
  // 拷贝一份新的input
  // LogInit();
  // LOGI << "start SHDetPredictor::Process " << std::endl;
  // LOGI << "start input_shape_list_->clear() " << std::endl;
  input_shape_list_->clear();
  // LOGI << "end input_shape_list_->clear() " << std::endl;
  // LOGI << "start input_shape_list_->emplace_back :" << "h : "
  // <<input->Height<< "," << "w:" << input->Width<<std::endl;
  input_shape_list_->emplace_back(
      std::pair<int, int>(input->Height, input->Width));
  // LOGI << "end input_shape_list_->emplace_back " << std::endl;
  // LOGI << "start res->instances->Clear " << std::endl;
  res->instances->Clear();
  // LOGI << "end res->instances->Clear " << std::endl;
  // LOGI << "start BitMap2Mat " << std::endl;
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  // LOGI << "end BitMap2Mat " << std::endl;

  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::DetPredictorOutput pre_res;

  pre_input.img = dst.clone();
  // LOGI << "start Process " << std::endl;
  try {
    if (!predictor_ptr_->Process(pre_input)) {
      return ErrorInfo::FAILED_MODEL_INFER;
    }
  } catch (const std::exception &e) {
    // LOGE << e.what() << std::endl;
    std::cout << e.what() << std::endl;
    return ErrorInfo::FAILED_MODEL_INFER;
  }

  // LOGI << "end Process " << std::endl;
  // LOGI << "start GetRes " << std::endl;
  try {
    if (!predictor_ptr_->GetRes(pre_res)) {
      return ErrorInfo::FAILED_GET_RESULT;
    }
  } catch (const std::exception &e) {
    std::cout << e.what() << std::endl;
    return ErrorInfo::FAILED_MODEL_INFER;
  }

  // LOGI << "end GetRes " << std::endl;
  // LOGI << "start _regular_bbox " << std::endl;
  _regular_bbox(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  // LOGI << "end _regular_bbox " << std::endl;

  // LOGI << "start loop res " << std::endl;
  for (auto &dInstance : pre_res.instances) {
    DetInstance ^ det_instance = gcnew DetInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    res->instances->Add(det_instance);
  }
  // LOGI << "end loop res " << std::endl;
  input->UnlockBits(bitmapData);
  // LOGI << "end SHDetPredictor::Process " << std::endl;

  System::Threading::Monitor::Exit(locker_);  // 退出锁定状态

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHDetPredictor::Process(array<System::Byte> ^ input, int width,
                                  int height, int channels,
                                  DetPredictorOutput ^ % res) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(std::pair<int, int>(height, width));
  res->instances->Clear();
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::DetPredictorOutput pre_res;
  pre_input.img = dst;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_bbox(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  for (auto &dInstance : pre_res.instances) {
    DetInstance ^ det_instance = gcnew DetInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    res->instances->Add(det_instance);
  }

  return ErrorInfo::SUCCESS;
}


ErrorInfo SHOBBPredictor::Process(System::Drawing::Bitmap ^ input,
                                  OBBPredictorOutput ^ % res) {
  System::Threading::Monitor::Enter(locker_);  // 进入锁定状态
  // 拷贝一份新的input
  // LogInit();
  // LOGI << "start SHDetPredictor::Process " << std::endl;
  // LOGI << "start input_shape_list_->clear() " << std::endl;
  input_shape_list_->clear();
  // LOGI << "end input_shape_list_->clear() " << std::endl;
  // LOGI << "start input_shape_list_->emplace_back :" << "h : "
  // <<input->Height<< "," << "w:" << input->Width<<std::endl;
  input_shape_list_->emplace_back(
      std::pair<int, int>(input->Height, input->Width));
  // LOGI << "end input_shape_list_->emplace_back " << std::endl;
  // LOGI << "start res->instances->Clear " << std::endl;
  res->instances->Clear();
  // LOGI << "end res->instances->Clear " << std::endl;
  // LOGI << "start BitMap2Mat " << std::endl;
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  // LOGI << "end BitMap2Mat " << std::endl;

  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::OBBPredictorOutput pre_res;

  pre_input.img = dst.clone();
  // LOGI << "start Process " << std::endl;
  try {
    if (!predictor_ptr_->Process(pre_input)) {
      return ErrorInfo::FAILED_MODEL_INFER;
    }
  } catch (const std::exception &e) {
    // LOGE << e.what() << std::endl;
    std::cout << e.what() << std::endl;
    return ErrorInfo::FAILED_MODEL_INFER;
  }

  // LOGI << "end Process " << std::endl;
  // LOGI << "start GetRes " << std::endl;
  try {
    if (!predictor_ptr_->GetRes(pre_res)) {
      return ErrorInfo::FAILED_GET_RESULT;
    }
  } catch (const std::exception &e) {
    std::cout << e.what() << std::endl;
    return ErrorInfo::FAILED_MODEL_INFER;
  }

  // LOGI << "end GetRes " << std::endl;
  // LOGI << "start _regular_bbox " << std::endl;
  _regular_rbbox(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  // LOGI << "end _regular_bbox " << std::endl;

  // LOGI << "start loop res " << std::endl;
  for (auto &dInstance : pre_res.instances) {
    OBBInstance ^ det_instance = gcnew OBBInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    det_instance->angle = dInstance.angle;
    res->instances->Add(det_instance);
  }
  // LOGI << "end loop res " << std::endl;
  input->UnlockBits(bitmapData);
  // LOGI << "end SHDetPredictor::Process " << std::endl;

  System::Threading::Monitor::Exit(locker_);  // 退出锁定状态

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHOBBPredictor::Process(array<System::Byte> ^ input, int width,
                                  int height, int channels,
                                  OBBPredictorOutput ^ % res) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(std::pair<int, int>(height, width));
  res->instances->Clear();
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::OBBPredictorOutput pre_res;
  pre_input.img = dst;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_rbbox(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  for (auto &dInstance : pre_res.instances) {
    OBBInstance ^ det_instance = gcnew OBBInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    det_instance->angle = dInstance.angle;
    res->instances->Add(det_instance);
  }

  return ErrorInfo::SUCCESS;
}



ErrorInfo SHSegPredictor::Process(System::Drawing::Bitmap ^ input,
                                  SegPredictorOutput ^ % res, float threshold) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(
      std::pair<int, int>(input->Height, input->Width));
  res->mask->Clear();
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::SegPredictorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_mask(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  
  res->labels->Clear();
  for(const auto& l : pre_res.label)
  {
<<<<<<< HEAD
    // 1. 将 std::string (UTF-8) 转为 byte[]
    array<System::Byte>^ bytes = gcnew array<System::Byte>(l.length());
    System::Runtime::InteropServices::Marshal::Copy(
        IntPtr((void*)l.c_str()), bytes, 0, l.length());

    // 2. 用 UTF8Encoding 解码 byte[]
    System::Text::Encoding^ utf8 = System::Text::Encoding::UTF8;
    res->labels->Add(utf8->GetString(bytes));
=======
    res->labels->Add(gcnew String(l.c_str()));
>>>>>>> acf25538c37aa835406a4d54cb2e40323cb93863
  }

  for (int i = 0; i < pre_res.mask.size(); i++) {
    System::Drawing::Bitmap ^ temp_mask;
    Mat2Bitmap(pre_res.mask[i], temp_mask);
    res->mask->Add(temp_mask);
  }
  input->UnlockBits(bitmapData);

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHSegPredictor::Process(array<System::Byte> ^ input, int width,
                                  int height, int channels,
                                  SegPredictorOutput ^ % res, float threshold) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(std::pair<int, int>(height, width));
  res->mask->Clear();
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);

  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::SegPredictorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_mask(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  // === add output label ===
  res->labels->Clear();
  for(const auto& l : pre_res.label)
  {
    // std::string (UTF-8) to byte[]
    array<System::Byte>^ bytes = gcnew array<System::Byte>(l.length());
    System::Runtime::InteropServices::Marshal::Copy(
        IntPtr((void*)l.c_str()), bytes, 0, l.length());

    // UTF8Encoding decode byte[]
    System::Text::Encoding^ utf8 = System::Text::Encoding::UTF8;
    res->labels->Add(utf8->GetString(bytes));
  }
  // =======================
  for (int i = 0; i < pre_res.mask.size(); i++) {
    System::Drawing::Bitmap ^ temp_mask;
    Mat2Bitmap(pre_res.mask[i], temp_mask);
    res->mask->Add(temp_mask);
  }

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHUnsupervisedPredictor::Process(System::Drawing::Bitmap ^ input,
                                           SegPredictorOutput ^ % res,
                                           float threshold) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(
      std::pair<int, int>(input->Height, input->Width));
  res->mask->Clear();
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::SegPredictorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }

  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_mask(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  for (int i = 0; i < pre_res.mask.size(); i++) {
    System::Drawing::Bitmap ^ temp_mask;
    Mat2Bitmap(pre_res.mask[i], temp_mask);
    res->mask->Add(temp_mask);
  }
  input->UnlockBits(bitmapData);

  return ErrorInfo::SUCCESS;
}
ErrorInfo SHUnsupervisedPredictor::Process(array<System::Byte> ^ input,
                                           int width, int height, int channels,
                                           SegPredictorOutput ^ % res,
                                           float threshold) {
  input_shape_list_->clear();
  input_shape_list_->emplace_back(std::pair<int, int>(height, width));
  res->mask->Clear();
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);

  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::SegPredictorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  _regular_mask(input_shape_list_->at(0).first, input_shape_list_->at(0).second,
                pre_res);
  for (int i = 0; i < pre_res.mask.size(); i++) {
    System::Drawing::Bitmap ^ temp_mask;
    Mat2Bitmap(pre_res.mask[i], temp_mask);
    res->mask->Add(temp_mask);
  }

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHInsSegPredictor::Process(System::Drawing::Bitmap ^ input,
                                     InsSegPredictorOutput ^ % res,
                                     float threshold) {
  res->instances->Clear();
  cv::Mat dst;
  System::Drawing::Imaging::BitmapData ^ bitmapData;
  auto convert_status = BitMap2Mat(input, bitmapData, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::InsSegPredictiorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  for (auto &dInstance : pre_res.instances) {
    InsSegInstance ^ det_instance = gcnew InsSegInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    Mat2Bitmap(dInstance.mask, det_instance->mask);
    res->instances->Add(det_instance);
  }
  input->UnlockBits(bitmapData);

  return ErrorInfo::SUCCESS;
}

ErrorInfo SHInsSegPredictor::Process(array<System::Byte> ^ input, int width,
                                     int height, int channels,
                                     InsSegPredictorOutput ^ % res,
                                     float threshold) {
  res->instances->Clear();
  cv::Mat dst;
  pin_ptr<Byte> pinned = &input[0];
  Byte *input_ptr = pinned;
  auto convert_status = Byte2Mat(input_ptr, width, height, channels, dst);
  if (convert_status != ErrorInfo::SUCCESS) {
    return convert_status;
  }
  SHDeploy::PredictorInput pre_input;
  SHDeploy::InsSegPredictiorOutput pre_res;
  pre_input.img = dst;
  pre_input.score_threshold = threshold;
  if (!predictor_ptr_->Process(pre_input)) {
    return ErrorInfo::FAILED_MODEL_INFER;
  }
  if (!predictor_ptr_->GetRes(pre_res)) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  for (auto &dInstance : pre_res.instances) {
    InsSegInstance ^ det_instance = gcnew InsSegInstance();
    det_instance->id = dInstance.id;
    det_instance->score = dInstance.score;
    det_instance->x = dInstance.x;
    det_instance->y = dInstance.y;
    det_instance->w = dInstance.w;
    det_instance->h = dInstance.h;
    Mat2Bitmap(dInstance.mask, det_instance->mask);
    res->instances->Add(det_instance);
  }

  return ErrorInfo::SUCCESS;
}

SHBasePredictor::SHBasePredictor() {
  predictor_ptr_ = nullptr;
  input_shape_list_ = new std::vector<std::pair<int, int>>();
  // System::Threading::Monitor::Enter(Glocker::g_locker);  // 进入锁定状态
  // LogInit();
  // System::Threading::Monitor::Exit(Glocker::g_locker);  // 退出锁定状态
}

ErrorInfo SHBasePredictor::Setup(PredictorConfig ^ config) {
  predictor_ptr_ = new SHDeploy::SHDeployInfer();
  String ^ model_dir_const = config->model_dir;
  auto model_dir = marshal_as<std::string>(model_dir_const);
  SHDeploy::HWDevice device = (SHDeploy::HWDevice)config->hw_device;
  // predictor_param.model_path = model_name;
  // for (int i = 0; i < config->model_paths->Count; ++i) {
  //   predictor_param.model_path.emplace_back(
  //       marshal_as<std::string>(config->model_paths[i]));
  // }
  // for (int i = 0; i < config->model_paths->Count; ++i) {
  //   predictor_param.config_path.emplace_back(
  //       marshal_as<std::string>(config->config_paths[i]));
  // }
  if (!predictor_ptr_->SetUp(model_dir, device)) {
    return ErrorInfo::FAILED_LOAD_MODEL;
  }
  return ErrorInfo::SUCCESS;
}

ErrorInfo SHDecryptor::DecryptFromFile(System::String ^ input,
                               array<System::Byte> ^% output) {
  std::string input_str = marshal_as<std::string>(input);
  std::string decrypted_str = SHDeploy::encryption::DecryptFromFile(input_str);
  
  // 创建托管字节数组并复制解密后的数据
  output = gcnew array<System::Byte>(decrypted_str.size());
  if (decrypted_str.size() > 0) {
    pin_ptr<System::Byte> pin = &output[0];
    memcpy(pin, decrypted_str.c_str(), decrypted_str.size());
  }
  
  return ErrorInfo::SUCCESS;
}

}  // namespace SHDeployCS
