// Copyright (c) 2020 Sarthak Mittal
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef TEST_ACTION_SERVER_HPP_
#define TEST_ACTION_SERVER_HPP_

#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"

/**
 * @brief Generic test action server for BehaviorTree action nodes.
 *
 * @tparam ActionT ROS 2 action type served by this node.
 */
template <class ActionT> class TestActionServer : public rclcpp::Node {
public:
  /**
   * @brief Creates the test action server.
   *
   * @param action_name Name of the action to serve.
   * @param options Node options.
   */
  explicit TestActionServer(
      std::string action_name,
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : Node("test_action_server", options) {
    using namespace std::placeholders; // NOLINT

    this->action_server_ = rclcpp_action::create_server<ActionT>(
        this->get_node_base_interface(), this->get_node_clock_interface(),
        this->get_node_logging_interface(),
        this->get_node_waitables_interface(), action_name,
        std::bind(&TestActionServer::handle_goal, this, _1, _2),
        std::bind(&TestActionServer::handle_cancel, this, _1),
        std::bind(&TestActionServer::handle_accepted, this, _1));
  }

  /**
   * @brief Destroys the test action server and joins worker threads.
   */
  ~TestActionServer() override {
    for (auto &thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  /// @brief Returns the goal currently handled by the server.
  std::shared_ptr<const typename ActionT::Goal> getCurrentGoal() const {
    return current_goal_;
  }

  /// @brief Sets whether executed goals report success.
  void setReturnSuccess(bool return_success) {
    return_success_ = return_success;
  }

  /// @brief Returns whether executed goals report success.
  bool getReturnSuccess(void) { return return_success_; }

  /// @brief Returns whether the current goal was cancelled.
  bool isGoalCancelled() { return goal_cancelled_; }

protected:
  /**
   * @brief Handles a new goal request.
   *
   * @param uuid Goal UUID.
   * @param goal Incoming goal.
   * @return Goal response.
   */
  virtual rclcpp_action::GoalResponse
  handle_goal(const rclcpp_action::GoalUUID &,
              std::shared_ptr<const typename ActionT::Goal> goal) {
    current_goal_ = goal;
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  /**
   * @brief Handles a cancel request.
   *
   * @param goal_handle Goal handle to cancel.
   * @return Cancel response.
   */
  virtual rclcpp_action::CancelResponse
  handle_cancel(const typename std::shared_ptr<
                rclcpp_action::ServerGoalHandle<ActionT>>) {
    goal_cancelled_ = true;
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  /**
   * @brief Executes an accepted goal.
   *
   * @param goal_handle Handle of the accepted goal.
   */
  virtual void execute(
      const typename std::shared_ptr<rclcpp_action::ServerGoalHandle<ActionT>>
          goal_handle) = 0;

  /**
   * @brief Starts execution of an accepted goal in a worker thread.
   *
   * @param goal_handle Handle of the accepted goal.
   */
  void handle_accepted(
      const std::shared_ptr<rclcpp_action::ServerGoalHandle<ActionT>>
          goal_handle) {
    using namespace std::placeholders; // NOLINT
    // this needs to return quickly to avoid blocking the executor, so spin up a
    // new thread
    threads_.emplace_back(std::bind(&TestActionServer::execute, this, _1),
                          goal_handle);
  }

private:
  /// @brief ROS action server.
  typename rclcpp_action::Server<ActionT>::SharedPtr action_server_;

  /// @brief Most recently received goal.
  std::shared_ptr<const typename ActionT::Goal> current_goal_;

  /// @brief Worker threads executing accepted goals.
  std::vector<std::thread> threads_;

  /// @brief Whether executed goals report success.
  bool return_success_ = true;

  /// @brief Whether the current goal was cancelled.
  bool goal_cancelled_ = false;
};

#endif // TEST_ACTION_SERVER_HPP_