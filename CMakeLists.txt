cmake_minimum_required(VERSION 3.0.2)
project(multi_camera_extrinsic_calib)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  message_filters
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/capture_stereo_pair_images.py
  scripts/process_charuco_cube_pose.py
  scripts/optimize_camera_relative_pose.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
