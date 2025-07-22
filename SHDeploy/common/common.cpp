#include "common.h"
namespace SHDeploy {
void SegPredictorOutput::GetInstance(std::vector<SegInstance>& instances) {
    instances.clear();
    for(int i = 0; i < mask.size(); i++) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(mask[i], contours, hierarchy, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE, cv::Point());
    for (int v = 0; v < contours.size(); v++){
          SegInstance instance;
          cv::RotatedRect rect = cv::minAreaRect(contours[v]);
          rect.points(instance.bbrect);
          instance.id = i;
          if(i == 0)
          {
            instance.label = "background";
          }
          else
          {
            instance.label = label[i-1];
          }
          instances.push_back(instance);
          for(int c_idx = 0; c_idx < contours[v].size(); c_idx++) {
            instance.points.push_back(contours[v][c_idx]);
          }
      }
    }
  }

}  // namespace SHDeploy    