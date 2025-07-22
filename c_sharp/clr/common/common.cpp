#include "common.h"
namespace SHDeployCS {


ErrorInfo BitMap2Mat(System::Drawing::Bitmap ^ image,
                     System::Drawing::Imaging::BitmapData ^ % bitmapData,
                     cv::Mat &output) {
  try {
    if (image == nullptr) {
      return ErrorInfo::FAILED_DATA_NULL;
    }

    int imgH = image->Height;
    int imgW = image->Width;

    int channel = 3;
    int imgtype = 0;
    // LOGI << "imgH: " << imgH << " imgW: " << imgW << " channel: " << channel
    // << std::endl;
    if (image->PixelFormat ==
        System::Drawing::Imaging::PixelFormat::Format8bppIndexed) {
      channel = 1;
      imgtype = CV_8UC1;
    } else if (image->PixelFormat ==
               System::Drawing::Imaging::PixelFormat::Format24bppRgb) {
      channel = 3;
      imgtype = CV_8UC3;
    } else if (image->PixelFormat ==
               System::Drawing::Imaging::PixelFormat::Format32bppArgb) {
      channel = 4;
      imgtype = CV_8UC4;
    } else if (image->PixelFormat ==
               System::Drawing::Imaging::PixelFormat::Format32bppRgb) {
      channel = 3;
      imgtype = CV_8UC3;
    } else {
      return ErrorInfo::FAILED_DATA_FORMAT;
    }

    bitmapData = image->LockBits(
        System::Drawing::Rectangle(0, 0, imgW, imgH),
        System::Drawing::Imaging::ImageLockMode::ReadWrite, image->PixelFormat);
    int actualwidth = imgW * channel;
    int offset = bitmapData->Stride - actualwidth;

    int posScan = 0, posReal = 0;

    if (0 != offset) {
      int step = ((imgW * channel * 8 + 31) / 32) * 4;
      output = cv::Mat(imgH, imgW, imgtype, (void *)(bitmapData->Scan0), step);
    } else {
      output = cv::Mat(imgH, imgW, imgtype, (void *)(bitmapData->Scan0));
    }
    return ErrorInfo::SUCCESS;

  } catch (const std::exception &e) {
    return ErrorInfo::FAILED_DATA_FORMAT;
  }
}

ErrorInfo Byte2Mat(byte *input, int w, int h, int ch, cv::Mat &output) {
  int n_bytes = w * h * ch;
  if (input == nullptr) {
    return ErrorInfo::FAILED_DATA_NULL;
  }
  switch (ch) {
    case 1: {
      output = cv::Mat(h, w, CV_8UC1, input);
      break;
    }
    case 3: {
      output = cv::Mat(h, w, CV_8UC3, input);
      break;
    }
    case 4: {
      output = cv::Mat(h, w, CV_8UC4, input);
      break;
    }
    default: {
      return ErrorInfo::FAILED_DATA_FORMAT;
    }
  }
  return ErrorInfo::SUCCESS;
}

ErrorInfo Mat2Bitmap(cv::Mat image, System::Drawing::Bitmap ^ % output) {
  if (image.empty()) {
    return ErrorInfo::FAILED_GET_RESULT;
  }
  cv::Mat temp;
  int height = image.rows;
  int width = image.cols;
  if ((width % 4) != 0) {
    width = (width / 4 + 1) * 4;
    temp = cv::Mat::zeros(image.rows, width, image.type());
    cv::Rect roi = cv::Rect(0, 0, image.cols, image.rows);
    image.copyTo(temp(roi));
  } else {
    temp = image.clone();
  }

  if (image.type() == CV_8UC1) {
    // cv::cvtColor(temp, temp, cv::COLOR_GRAY2BGR);
    output = gcnew System::Drawing::Bitmap(
        temp.cols, temp.rows,
        System::Drawing::Imaging::PixelFormat::Format8bppIndexed);
  } else if (image.type() == CV_8UC3) {
    // cv::cvtColor(temp, temp, cv::COLOR_BGR2RGB);
    output = gcnew System::Drawing::Bitmap(
        temp.cols, temp.rows,
        System::Drawing::Imaging::PixelFormat::Format24bppRgb);
  }

  System::Drawing::Imaging::BitmapData ^ bmpData = output->LockBits(
      System::Drawing::Rectangle(0, 0, width, height),
      System::Drawing::Imaging::ImageLockMode::ReadWrite, output->PixelFormat);

  memcpy((char *)bmpData->Scan0.ToPointer(), temp.data,
         temp.rows * temp.cols * temp.channels());
  temp.release();
  temp.deallocate();

  output->UnlockBits(bmpData);
  return ErrorInfo::SUCCESS;
}

ErrorInfo SegPredictorOutput::GetInstance(
    System::Collections::Generic::List<System::Collections::Generic::List<SegInstance^> ^> ^% instances) {
    instances = gcnew System::Collections::Generic::List<System::Collections::Generic::List<SegInstance^> ^>;
    for(int i = 0; i < mask->Count; i++) {
        instances->Add(gcnew System::Collections::Generic::List<SegInstance^>);
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::Mat dst_mat;
        System::Drawing::Imaging::BitmapData ^ bitmapData;
        auto convert_status = BitMap2Mat(mask[i], bitmapData, dst_mat);
        if (convert_status != ErrorInfo::SUCCESS) {
        return convert_status;
        }
        cv::findContours(dst_mat, contours, hierarchy, cv::RETR_EXTERNAL,
                        cv::CHAIN_APPROX_SIMPLE, cv::Point());
        for (int v = 0; v < contours.size(); v++){
            SegInstance ^ seg_instance = gcnew SegInstance();
            std::vector<cv::Point2f> pts;
            seg_instance->id = i;
            if (labels != nullptr && labels->Count == mask->Count-1) {
              if (i == 0) {
                seg_instance->label = "background";
              } else {
                seg_instance->label = labels[i-1];
              }
            }
            else{
              seg_instance->label = "";
            }
            cv::RotatedRect rect = cv::minAreaRect(contours[v]);
            rect.points(pts);
            for(auto const &pts_item : pts){
                seg_instance->bbrect->Add(System::Drawing::Point(int(pts_item.x), int(pts_item.y)));
            }
            for(auto const &contour_item : contours[v]){
                seg_instance->points->Add(System::Drawing::Point(int(contour_item.x), int(contour_item.y)));
            }
            seg_instance->area = cv::contourArea(contours[v]);
            instances[i]->Add(seg_instance);
        }
        mask[i]->UnlockBits(bitmapData);

    }
    return ErrorInfo::SUCCESS;
}

}  // namespace SHDeployCS