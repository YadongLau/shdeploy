#include "common.h"
namespace SHDeploy {

// 检查矩形坐标是否有效（避免重复坐标点）
bool IsValidRect(const cv::Point2f* points) {
    const float min_distance = 1.0f; // 最小距离阈值（像素）
    
    // 检查是否有重复的点
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            float dx = points[i].x - points[j].x;
            float dy = points[i].y - points[j].y;
            float distance = std::sqrt(dx * dx + dy * dy);
            if (distance < min_distance) {
                return false; // 发现重复点
            }
        }
    }
    
    // 检查矩形面积是否足够大
    float area = 0.0f;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        area += points[i].x * points[j].y - points[j].x * points[i].y;
    }
    area = std::abs(area) / 2.0f;
    
    return area >= 1.0f; // 最小面积阈值
}

void SegPredictorOutput::GetInstance(std::vector<SegInstance>& instances) {
    instances.clear();
    for(int i = 0; i < mask.size(); i++) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(mask[i], contours, hierarchy, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE, cv::Point());
    for (int v = 0; v < contours.size(); v++){
          // 检查轮廓是否足够大
          if (contours[v].size() < 3) {
              continue; // 跳过点数太少的轮廓
          }
          
          SegInstance instance;
          cv::RotatedRect rect = cv::minAreaRect(contours[v]);
          rect.points(instance.bbrect);
          
          // 验证矩形坐标是否有效
          if (!IsValidRect(instance.bbrect)) {
              continue; // 跳过无效的矩形
          }
          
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