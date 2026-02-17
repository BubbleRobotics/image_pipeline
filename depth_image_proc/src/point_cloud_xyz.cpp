// Copyright (c) 2008, Willow Garage, Inc.
// All rights reserved.
//
// Software License Agreement (BSD License 2.0)
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//  * Neither the name of the Willow Garage nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

#include "depth_image_proc/visibility.h"
#include "image_geometry/pinhole_camera_model.hpp"

#include <depth_image_proc/point_cloud_xyz.hpp>
#include <rclcpp/rclcpp.hpp>
#include <image_proc/utils.hpp>
#include <image_transport/image_transport.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <depth_image_proc/conversions.hpp>

#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace depth_image_proc
{

template<typename T>
bool computeDepthPercentile(
  const sensor_msgs::msg::Image::ConstSharedPtr & depth_msg,
  float percentile,
  float min_range_m,
  float max_range_m,
  float & percentile_depth)
{
  std::vector<float> valid_depths;
  valid_depths.reserve(static_cast<size_t>(depth_msg->height) * depth_msg->width / 4);

  const T * depth_row = reinterpret_cast<const T *>(&depth_msg->data[0]);
  const uint32_t row_step = depth_msg->step / sizeof(T);
  for (uint32_t v = 0; v < depth_msg->height; ++v, depth_row += row_step) {
    for (uint32_t u = 0; u < depth_msg->width; ++u) {
      const T depth = depth_row[u];
      if (!DepthTraits<T>::valid(depth)) {
        continue;
      }
      const float depth_m = DepthTraits<T>::toMeters(depth);
      if (!std::isfinite(depth_m) || depth_m < min_range_m || depth_m > max_range_m) {
        continue;
      }
      valid_depths.push_back(depth_m);
    }
  }

  if (valid_depths.empty()) {
    return false;
  }

  float clamped_percentile = percentile;
  if (clamped_percentile < 0.0f) {
    clamped_percentile = 0.0f;
  } else if (clamped_percentile > 100.0f) {
    clamped_percentile = 100.0f;
  }

  const size_t idx = static_cast<size_t>(
    std::round((clamped_percentile / 100.0f) * static_cast<float>(valid_depths.size() - 1)));
  std::nth_element(valid_depths.begin(), valid_depths.begin() + idx, valid_depths.end());
  percentile_depth = valid_depths[idx];
  return true;
}

PointCloudXyzNode::PointCloudXyzNode(const rclcpp::NodeOptions & options)
: Node("PointCloudXyzNode", options)
{
  // TransportHints does not actually declare the parameter
  this->declare_parameter<std::string>("depth_image_transport", "raw");

  // Read parameters
  queue_size_ = this->declare_parameter<int>("queue_size", 5);

  // values used for invalid points for pcd conversion
  invalid_depth_ = this->declare_parameter<double>("invalid_depth", 0.0);
  min_z_percentile_ = this->declare_parameter<double>("min_z_percentile", 5.0);
  min_z_min_range_m_ = this->declare_parameter<double>("min_z_min_range_m", 0.0);
  min_z_max_range_m_ = this->declare_parameter<double>("min_z_max_range_m", 20.0);

  // Create publisher with connect callback
  rclcpp::PublisherOptions pub_options;
  const auto connect_cb =
    [this](rclcpp::MatchedInfo & s)
    {
      std::lock_guard<std::mutex> lock(connect_mutex_);
      (void)s;
      const bool has_cloud_subscribers =
        pub_point_cloud_ && pub_point_cloud_->get_subscription_count() > 0;
      const bool has_min_z_subscribers = pub_min_z_ && pub_min_z_->get_subscription_count() > 0;
      if (!has_cloud_subscribers && !has_min_z_subscribers) {
        sub_depth_.shutdown();
      } else if (!sub_depth_) {
        // For compressed topics to remap appropriately, we need to pass a
        // fully expanded and remapped topic name to image_transport
        auto node_base = this->get_node_base_interface();
        std::string topic = node_base->resolve_topic_or_service_name("image_rect", false);

        // Get transport hints
        image_transport::TransportHints depth_hints(this, "raw", "depth_image_transport");

        // Create subscriber with QoS matched to subscribed topic publisher
        auto qos_profile = image_proc::getTopicQosProfile(this, topic);
        qos_profile.depth = queue_size_;

        sub_depth_ = image_transport::create_camera_subscription(
          this,
          topic,
          std::bind(
            &PointCloudXyzNode::depthCb, this, std::placeholders::_1,
            std::placeholders::_2),
          depth_hints.getTransport(),
          qos_profile);
      }
    };
  pub_options.event_callbacks.matched_callback = connect_cb;

  // Allow overriding QoS settings (history, depth, reliability)
  pub_options.qos_overriding_options = rclcpp::QosOverridingOptions::with_default_policies();
  pub_min_z_ =
    create_publisher<std_msgs::msg::Float32>("min_distance", rclcpp::SystemDefaultsQoS(), pub_options);
  pub_point_cloud_ =
    create_publisher<PointCloud2>("points", rclcpp::SystemDefaultsQoS(), pub_options);
}

void PointCloudXyzNode::depthCb(
  const Image::ConstSharedPtr & depth_msg,
  const CameraInfo::ConstSharedPtr & info_msg)
{
  float min_z_m = std::numeric_limits<float>::quiet_NaN();
  bool has_min_z = false;
  if (depth_msg->encoding == enc::TYPE_16UC1 || depth_msg->encoding == enc::MONO16) {
    has_min_z = computeDepthPercentile<uint16_t>(
      depth_msg, min_z_percentile_, min_z_min_range_m_, min_z_max_range_m_, min_z_m);
  } else if (depth_msg->encoding == enc::TYPE_32FC1) {
    has_min_z = computeDepthPercentile<float>(
      depth_msg, min_z_percentile_, min_z_min_range_m_, min_z_max_range_m_, min_z_m);
  }
  if (has_min_z) {
    std_msgs::msg::Float32 min_z_msg;
    min_z_msg.data = min_z_m;
    pub_min_z_->publish(min_z_msg);
  }

  const PointCloud2::SharedPtr cloud_msg = std::make_shared<PointCloud2>();
  cloud_msg->header = depth_msg->header;
  cloud_msg->height = depth_msg->height;
  cloud_msg->width = depth_msg->width;
  cloud_msg->is_dense = false;
  cloud_msg->is_bigendian = false;

  sensor_msgs::PointCloud2Modifier pcd_modifier(*cloud_msg);
  pcd_modifier.setPointCloud2FieldsByString(1, "xyz");

  // Update camera model
  model_.fromCameraInfo(info_msg);

  // Convert Depth Image to Pointcloud
  if (depth_msg->encoding == enc::TYPE_16UC1 || depth_msg->encoding == enc::MONO16) {
    convertDepth<uint16_t>(depth_msg, cloud_msg, model_, invalid_depth_);
  } else if (depth_msg->encoding == enc::TYPE_32FC1) {
    convertDepth<float>(depth_msg, cloud_msg, model_, invalid_depth_);
  } else {
    RCLCPP_ERROR(
      get_logger(), "Depth image has unsupported encoding [%s]", depth_msg->encoding.c_str());
    return;
  }

  pub_point_cloud_->publish(*cloud_msg);
}

}  // namespace depth_image_proc

#include "rclcpp_components/register_node_macro.hpp"

// Register the component with class_loader.
RCLCPP_COMPONENTS_REGISTER_NODE(depth_image_proc::PointCloudXyzNode)
