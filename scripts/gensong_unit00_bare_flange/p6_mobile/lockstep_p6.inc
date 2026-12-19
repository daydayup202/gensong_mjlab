// Inserted into a scratch copy of the ROS component, outside the control library.
// Mobile-base P6 lockstep harness: keeps wbc_watch_odom_ == true and logs base + 19-joint MRT state.
struct SimLoop : humanoidController_wheel_wbc::humanoidControllerWheelWbc {
  void runSteps(std::atomic<bool>& running) {
    if (is_real_ || !enable_mpc_ || !wbc_watch_odom_) throw std::runtime_error("bad mobile bench mode");
    std::ofstream log("/out/mrt.csv");
    log << std::setprecision(17);
    std::ofstream("/tmp/ready") << "ready";
    for (int64_t k = 0; running && rclcpp::ok(); ++k) {
      const int64_t ns = 1000000000LL + k * 2000000LL;
      humanoidController_wheel_wbc::SensorData sample;
      while (running && rclcpp::ok()) {
        if (control_data_manager_->getRealtimeSensorData(sample, 1.0)) {
          if (sample.timeStamp_.nanoseconds() == ns) break;
          if (sample.timeStamp_.nanoseconds() > ns) throw std::runtime_error("skipped feedback");
        }
        usleep(100);
      }
      if (!running || !rclcpp::ok()) break;
      update(rclcpp::Time(ns, RCL_ROS_TIME), rclcpp::Duration::from_seconds(0.002));
      log << k << ',' << int(control_data_manager_->getLbMpcControlMode())
          << ',' << int(quickMode_) << ',' << int(use_arm_trajectory_control_)
          << ',' << int(enable_mpc_) << ',' << mrtRosInterface_->getPolicy().timeTrajectory_.front();
      for (int i = 0; i < 3; ++i) log << ',' << optimizedState_mrt_.head(3)[i];
      for (int i = 0; i < 19; ++i) log << ',' << optimizedState_mrt_.tail(19)[i];
      log << ',' << hugMpcClockAlignment_.isValid() << ',' << hugMpcClockAlignment_.offsetSec();
      log << std::endl;
    }
  }
};
auto controller_ = std::make_unique<SimLoop>();
