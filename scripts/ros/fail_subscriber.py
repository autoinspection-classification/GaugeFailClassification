import rospy, subprocess, json, time, os
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
from threading import Lock

class FailSubscriber:
    """
    ROS1 node that subscribes to camera images and auxiliary robot topics,
    creates frame-pairs, and forwards them (with metadata) to an off-board
    inference server on EC2 via SCP. Checks for returned command JSON and
    publishes it on /fa/cmd.
    """
    
    def __init__(self):
        
        # Parameters
        self.image_topic = rospy.get_param("~image_topic", "falcon21/camera_ptz/image_raw/compressed")
        # self.ptz_topic = rospy.get_param("~ptz_topic", "falcon21/ptz/state")
        self.ptz_topic = rospy.get_param("~ptz_topic", "falcon21/ptz/command")
        self.robot_state_topic = rospy.get_param("~robot_state_topic", "/falcon21/robot_state")
        self.ec2_host = rospy.get_param("~ec2_host", "10.8.108.213")
        self.ec2_user = rospy.get_param("~ec2_user", "ubuntu")
        
        self.ec2_frames_dir = rospy.get_param("~ec2_frames_dir", "~/GaugeFailDetect/received_frames")
        self.ec2_results_dir = rospy.get_param("~ec2_results_dir", "~/GaugeFailDetect/robot_commands")
        self.local_frames_dir = rospy.get_param("~local_frames_dir", "/tmp/robot_frames")
        self.local_results_dir = rospy.get_param("~local_results_dir", "/tmp/robot_commands")
        self.send_hz = float(rospy.get_param("~send_hz", 8.0))
        
        # State
        self.bridge = CvBridge()
        self.prev_bgr = None
        self.last_send_time = 0.0
        self._ptz_lock = Lock()
        self._robot_lock = Lock()
        self._ptz_state = None
        self._robot_state = None
        
        # Create local directories
        os.makedirs(self.local_frames_dir, exist_ok=True)
        os.makedirs(self.local_results_dir, exist_ok=True)
        
        # Subscribers
        self.sub_img = rospy.Subscriber(self.image_topic, Image, self.image_callback,
                                        queue_size=1, buff_size=2**24)
        self.sub_ptz = rospy.Subscriber(self.ptz_topic, String, self._ptz_cb, queue_size=1)
        self.sub_robot = rospy.Subscriber(self.robot_state_topic, String, self._robot_cb, queue_size=1)
        
        # Publisher
        self.cmd_pub = rospy.Publisher("/fa/cmd", String, queue_size=10)
        rospy.loginfo("FailSubscriber ready. Subscribed to %s, %s, %s",
                      self.image_topic, self.ptz_topic, self.robot_state_topic)
        rospy.loginfo("Sending frames to %s@%s:%s", self.ec2_user, self.ec2_host, self.ec2_frames_dir)
    
    # PTZ callback (accepts JSON or raw string)
    def _ptz_cb(self, msg: String):
        try:
            self._ptz_state = json.loads(msg.data)
        except Exception:
            self._ptz_state = {"raw": msg.data}
    
    # Robot state callback (accepts JSON or raw string)
    def _robot_cb(self, msg: String):
        try:
            self._robot_state = json.loads(msg.data)
        except Exception:
            self._robot_state = {"raw": msg.data}
    
    def image_callback(self, msg: Image):
        
        # Throttle outgoing requests
        now = time.time()
        
        if now - self.last_send_time < (1.0 / max(self.send_hz, 0.1)):
            return
        self.last_send_time = now
        
        # Convert ROS image to BGR
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn("cv_bridge error: %s", e)
            return
        
        # Need previous frame for frame-pair
        if self.prev_bgr is None:
            self.prev_bgr = bgr
            return
        
        # PNG encode both frames
        try:
            ok1, prev_png = cv2.imencode(".png", self.prev_bgr)
            ok2, curr_png = cv2.imencode(".png", bgr)
            if not (ok1 and ok2):
                rospy.logwarn("PNG encode failed")
                self.prev_bgr = bgr
                return
        
        except Exception as e:
            rospy.logwarn("PNG encode error: %s", e)
            self.prev_bgr = bgr
            return
        
        # Build metadata payload
        with self._ptz_lock:
            ptz_copy = self._ptz_state if self._ptz_state is not None else {}
        
        with self._robot_lock:
            robot_copy = self._robot_state if self._robot_state is not None else {}
        
        payload = {
            "header": {
                "seq": int(msg.header.seq),
                "stamp": float(msg.header.stamp.to_sec()) if msg.header.stamp else time.time(),
                "frame_id": msg.header.frame_id,
            },
            "ptz": ptz_copy,
            "robot_state": robot_copy,
        }
        
        # Save frames and metadata locally
        timestamp = int(time.time() * 1000)  # millisecond timestamp
        prev_frame_path = os.path.join(self.local_frames_dir, f"prev_{timestamp}.png")
        curr_frame_path = os.path.join(self.local_frames_dir, f"curr_{timestamp}.png")
        metadata_path = os.path.join(self.local_frames_dir, f"metadata_{timestamp}.json")
        
        # Save PNG frames
        cv2.imwrite(prev_frame_path, self.prev_bgr)
        cv2.imwrite(curr_frame_path, bgr)
        
        # Save metadata JSON
        with open(metadata_path, 'w') as f:
            json.dump(payload, f)
        
        # Send frames to EC2 via SCP
        try:
            self._send_frames_to_ec2(prev_frame_path, curr_frame_path, metadata_path, timestamp)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "SCP send failed: %s", e)
            self.prev_bgr = bgr
            return
        
        # Update previous frame
        self.prev_bgr = bgr
    
    def _send_frames_to_ec2(self, prev_frame_path: str, curr_frame_path: str, metadata_path: str, timestamp: int):
        """Send frames and metadata to EC2 via SCP, then check for results"""
        
        # SCP the files to EC2
        try:
            # Create remote directory if it doesn't exist
            ssh_cmd = [
                'ssh', f'{self.ec2_user}@{self.ec2_host}',
                f'mkdir -p {self.ec2_frames_dir}'
            ]
            subprocess.run(ssh_cmd, check=True, capture_output=True)
            
            # SCP the three files
            scp_cmd = [
                'scp', prev_frame_path, curr_frame_path, metadata_path,
                f'{self.ec2_user}@{self.ec2_host}:{self.ec2_frames_dir}/'
            ]
            subprocess.run(scp_cmd, check=True, capture_output=True)
            
            rospy.loginfo("Successfully sent frames to EC2")
            
            # # Wait a bit for processing, then check for results
            # time.sleep(2.0)
            # self._check_for_results(timestamp)
            
        except subprocess.CalledProcessError as e:
            rospy.logwarn(f"SCP failed: {e}")
            raise
    
    def _check_for_results(self, timestamp: int):
        """Check if EC2 has processed the frames and returned results"""
        
        result_filename = f"result_{timestamp}.json"
        remote_result_path = f"{self.ec2_results_dir}/{result_filename}"
        local_result_path = os.path.join(self.local_results_dir, result_filename)
        
        try:
            # Try to SCP the result file back
            scp_cmd = [
                'scp', f'{self.ec2_user}@{self.ec2_host}:{remote_result_path}',
                local_result_path
            ]
            result = subprocess.run(scp_cmd, capture_output=True)
            
            if result.returncode == 0:
                # Successfully got results
                with open(local_result_path, 'r') as f:
                    result_data = json.load(f)
                
                rospy.loginfo(f"Got results from EC2: {result_data}")
                
                # Clean up local files
                os.remove(local_result_path)
                
            else:
                # No results yet, that's okay
                rospy.logdebug("No results from EC2 yet")
                
        except Exception as e:
            rospy.logdebug(f"Error checking for results: {e}")
            # This is expected if results aren't ready yet

if __name__ == "__main__":
    rospy.init_node("fail_subscriber")
    FailSubscriber()
    rospy.spin() 