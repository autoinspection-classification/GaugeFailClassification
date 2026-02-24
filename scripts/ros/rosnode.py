def image_callback(self, msg):
        """Process incoming image messages and perform detection with optimized GPU usage"""
        
        if not self._should_perform_detection():
            self._publish_empty_results(msg.header)
            return
        
        try:
            # Convert ROS image to OpenCV format
            numpy_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.image_dims = {'height': msg.height, 'width': msg.width}           
           
            # Run detection - this keeps tensors on GPU until needed
            results = self._run_detection(numpy_image)
            
            # Check if we have valid results with detections
            if results is None or not results:
                rospy.logwarn_throttle(5, "Detection produced no results")
                self.overlay_pub_ui.publish(msg)  # Pass through original image
                return
                
            # Check if we have any detections 
            has_detections = hasattr(results[0], 'boxes') and results[0].boxes is not None and len(results[0].boxes) > 0
                
            if has_detections:
                # Process results once we know we have detections
                # This method will handle the GPU->CPU transfer
                self._process_and_publish_results(results, msg.header)
            else:
                rospy.loginfo_throttle(10, "No detections found")
                self.overlay_pub_ui.publish(msg)  # Pass through original image
            
        except cv_bridge.CvBridgeError as e:
            rospy.logerr(f"Error converting ROS image to OpenCV: {str(e)}")
        except Exception as e:
            rospy.logerr(f"Error processing image: {str(e)}")


def _setup_subscribers(self):
        self.enable_sub = rospy.Subscriber(
            f"/{self.params['robot_namespace']}/user_request/semantic_detection/toggle",
            Bool,
            self.enable_callback,
        )

        self.sub = rospy.Subscriber(
            self.params['image_topic'], 
            Image, 
            self.image_callback, 
            queue_size=1, 
            buff_size=2**24
        )

        self.world_model_sub_ = rospy.Subscriber(
            f"/{self.params['robot_namespace']}/ui_mission/params",
            String,
            self.world_model_callback,
        )

        self.world_model_reset_sub_ = rospy.Subscriber(
            f"/{self.params['robot_namespace']}/ui_mission/params/reset",
            String,
            self.world_model_reset_callback,
        )

        self.mission_name_sub = rospy.Subscriber(
            f"/{self.params['robot_namespace']}/mission/active_mission", ActiveMission, self.mission_name_cb, queue_size=1
        )

