#!/usr/bin/env python3
"""
Real-time OOD detection server for gauge reading detection - DEBUGGING VERSION.

This server:
1. Receives images from ROS (1200x700 resolution)
2. Runs both success and failure models on the same image
3. Computes OOD metrics for both models
4. Makes decisions based on thresholds:
   - OOD on both: Move robot/PTZ camera
   - In threshold on success: "Successfully detecting gauge"
   - In threshold on failure: "Cannot see gauge reading accurately"

DEBUGGING FEATURES:
- Interactive terminal commands:
  - 's': Test success command
  - 'o': Test OOD command  
  - 'f': Test failure command
  - 'q': Quit
"""

import json
import cv2
import numpy as np
import torch
import sys
import threading
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import src.utils.config as config
import src.utils.data as data
from src.models.cosmos_world import CosmosWorld

class FailServerDebug:
    """
    OOD detection system that runs both success and failure models on image pairs,
    computes Mahalanobis distances, and categorizes gauge reading detection.
    
    Includes debugging features for testing different command scenarios.
    """
    
    def __init__(self, 
                 success_model_path="assets/models/CosmosWorld/005_success_8-11.ckpt",
                 failure_model_path="assets/models/CosmosWorld/006_failure_8-13.ckpt",
                 success_calibration_dir="robot_commands/mahalanobis_success",
                 failure_calibration_dir="robot_commands/mahalanobis_failure"):
        self.success_calibration_dir = Path(success_calibration_dir)
        self.failure_calibration_dir = Path(failure_calibration_dir)
        
        # Load models
        print("Loading success model (005)...")
        self.success_model = self._load_model(success_model_path)
        print("Loading failure model (006)...")
        self.failure_model = self._load_model(failure_model_path)
        
        # Load calibration data for both models
        print("Loading calibration data...")
        self.success_calibration = self._load_calibration("success")
        self.failure_calibration = self._load_calibration("failure")
        
        print("FailServer initialized successfully!")
        # print("\n=== DEBUGGING COMMANDS ===")
        # print("s - Test SUCCESS command")
        # print("o - Test OOD command") 
        # print("f - Test FAILURE command")
        # print("q - Quit")
        # print("========================\n")
    
    def _load_model(self, model_path):
        """Load a CosmosWorld model from checkpoint."""
        if model_path is None:
            print("Warning: No model path provided, using stub model")
            return self._create_stub_model()
        
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = CosmosWorld(use_unet=False, use_svd=False)
            
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint, strict=False)
            model.to(device)
            model.eval()
            
            print(f"Model loaded from {model_path} on {device}")
            return model
        except Exception as e:
            print(f"Error loading model from {model_path}: {e}")
            print("Falling back to stub model")
            return self._create_stub_model()
    
    def _create_stub_model(self):
        """Create a stub model for testing when no real model is available."""
        class StubModel:
            def __init__(self):
                self.device = torch.device('cpu')
            
            def to(self, device):
                self.device = device
                return self
            
            def eval(self):
                pass
            
            def __call__(self, s_images, s_obs, a):
                # Return random latent representation
                batch_size = s_images[list(s_images.keys())[0]].shape[0]
                latent_dim = 128  # Stub dimension
                return torch.randn(batch_size, latent_dim, device=self.device)
        
        return StubModel()
    
    def _load_calibration(self, model_type):
        """Load calibration data for a specific model type."""
        if model_type == "success":
            cal_dir = self.success_calibration_dir
        else:
            cal_dir = self.failure_calibration_dir
        
        try:
            # Load mean and covariance for Mahalanobis distance
            mean_file = cal_dir / "calibration_mean.npy"
            cov_file = cal_dir / "calibration_cov.npy"
            threshold_file = cal_dir / "calibration_threshold.npy"
            cov_inv_file = cal_dir / "calibration_cov_inv.npy"
            
            if not all([mean_file.exists(), cov_file.exists(), threshold_file.exists()]):
                print(f"Warning: Missing calibration files for {model_type} model")
                return {"threshold": 0.1, "path": "default", "mean": None, "cov": None, "cov_inv": None}
            
            # Load the calibration data
            mean = np.load(mean_file)
            cov = np.load(cov_file)
            threshold = float(np.load(threshold_file))
            
            # Try to load pre-computed inverse, fall back to None if not available
            cov_inv = None
            if cov_inv_file.exists():
                print(f"Loading pre-computed inverse for {model_type} model...")
                cov_inv = np.load(cov_inv_file)
                print(f"Loaded {model_type} inverse: shape {cov_inv.shape}")
            else:
                print(f"No pre-computed inverse found for {model_type} model, will compute on-the-fly")
            
            print(f"Loaded {model_type} calibration: mean shape {mean.shape}, cov shape {cov.shape}, threshold {threshold:.6f}")
            return {
                "threshold": threshold,
                "path": str(cal_dir),
                "mean": mean,
                "cov": cov,
                "cov_inv": cov_inv
            }
            
        except Exception as e:
            print(f"Error loading {model_type} calibration: {e}")
            return {"threshold": 0.1, "path": "default", "mean": None, "cov": None, "cov_inv": None}
    
    def _compute_threshold(self, calibration_scores, alpha):
        """Compute conformal threshold at (1 - alpha) quantile."""
        if calibration_scores.size == 0:
            return float("inf")
        q = 100.0 * (1.0 - alpha)
        try:
            return float(np.percentile(calibration_scores, q, method="higher"))
        except TypeError:
            return float(np.percentile(calibration_scores, q, interpolation="higher"))
    
    def _process_image_pair(self, prev_bgr, curr_bgr):
        """Process a pair of images through both models and compute OOD scores."""
        try:
            # Resize images to model input size
            prev_resized = cv2.resize(prev_bgr, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
            curr_resized = cv2.resize(curr_bgr, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
            
            # Convert to RGB and normalize
            prev_rgb = cv2.cvtColor(prev_resized, cv2.COLOR_BGR2RGB)
            curr_rgb = cv2.cvtColor(curr_resized, cv2.COLOR_BGR2RGB)
            
            # Process through success model
            success_score = self._compute_ood_score(self.success_model, prev_rgb, curr_rgb, "success")
            
            # Process through failure model  
            failure_score = self._compute_ood_score(self.failure_model, prev_rgb, curr_rgb, "failure")
            
            return {
                "success_score": success_score,
                "failure_score": failure_score,
                "success_threshold": self.success_calibration["threshold"],
                "failure_threshold": self.failure_calibration["threshold"]
            }
            
        except Exception as e:
            print(f"Error processing image pair: {e}")
            return None
    
    def _compute_ood_score(self, model, prev_rgb, curr_rgb, model_type):
        """Compute OOD score for a single model using Mahalanobis distance."""
        try:
            device = next(model.parameters()).device if hasattr(model, 'parameters') else torch.device('cpu')
            feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]
            
            # Prepare inputs
            f0 = data.normalize_image(prev_rgb).unsqueeze(0).to(device)
            f1 = data.normalize_image(curr_rgb).unsqueeze(0).to(device)
            s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32, device=device)
            a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32, device=device)
            s_images = {feed_label: f0}
            s_images_next = {feed_label: f1}
            
            with torch.no_grad():
                # Get model outputs (latent representations)
                z_images, z_images_delta, z_images_next, x_images_next_hat = model(s_images, s_obs, a)
                
                # Use the latent representation for Mahalanobis distance
                # Handle the 4D tensor shape [1, 16, 18, 32] the same way as compute_mahalanobis
                if isinstance(z_images, dict):
                    # If z_images is a dict with feed labels
                    z_flat = z_images[feed_label].view(z_images[feed_label].shape[0], -1)  # (1, C*H*W)
                else:
                    # If z_images is a direct tensor, flatten it the same way
                    z_flat = z_images.view(z_images.shape[0], -1)  # (1, C*H*W)
                
                latent = z_flat.cpu().numpy().flatten()  # Flatten to 1D vector
                
                # Get calibration data
                if model_type == "success":
                    cal_data = self.success_calibration
                else:
                    cal_data = self.failure_calibration
                
                if cal_data["mean"] is None or cal_data["cov"] is None:
                    print(f"Warning: No calibration data for {model_type} model")
                    return float("inf")
                
                # Compute Mahalanobis distance
                mean = cal_data["mean"]
                cov = cal_data["cov"]
                
                # Ensure dimensions match
                if latent.shape != mean.shape:
                    print(f"Dimension mismatch: latent {latent.shape}, mean {mean.shape}")
                    return float("inf")
                
                # Compute Mahalanobis distance: sqrt((x-μ)ᵀ Σ⁻¹ (x-μ))
                diff = latent - mean
                try:
                    # Use pre-computed inverse if available, otherwise compute on-the-fly
                    if cal_data["cov_inv"] is not None:
                        cov_inv = cal_data["cov_inv"]
                    else:
                        # Use pseudo-inverse for numerical stability
                        cov_inv = np.linalg.pinv(cov)
                    
                    mahal_dist = np.sqrt(diff.T @ cov_inv @ diff)
                    return float(mahal_dist)
                except np.linalg.LinAlgError as e:
                    print(f"Error computing Mahalanobis distance for {model_type}: {e}")
                    return float("inf")
                except Exception as e:
                    print(f"Unexpected error computing Mahalanobis distance for {model_type}: {e}")
                    return float("inf")
                
        except Exception as e:
            print(f"Error computing {model_type} OOD score: {e}")
            return float("inf")
    
    def _make_decision(self, scores):
        """Make decision based on Mahalanobis distances from both models."""
        if scores is None:
            return {"mode": "error", "message": "Failed to process images"}
        
        success_score = scores["success_score"]
        failure_score = scores["failure_score"]
        success_threshold = scores["success_threshold"]
        failure_threshold = scores["failure_threshold"]
        
        # Check if scores are under thresholds (lower = more confident)
        success_confident = success_score < success_threshold
        failure_confident = failure_score < failure_threshold
        
        print(f"=== OOD DETECTION RESULTS ===")
        print(f"Success model: distance {success_score:.6f}, threshold {success_threshold:.6f} -> {'CONFIDENT' if success_confident else 'OOD'}")
        print(f"Failure model: distance {failure_score:.6f}, threshold {failure_threshold:.6f} -> {'CONFIDENT' if failure_confident else 'OOD'}")
        
        if success_confident and not failure_confident:
            # Success model confident, failure model OOD
            print("CATEGORIZATION: SUCCESS - Gauge reading detected accurately")
            return {
                "mode": "success",
                "message": "Successfully detecting gauge reading",
                "success_score": success_score,
                "failure_score": failure_score,
                "success_threshold": success_threshold,
                "failure_threshold": failure_threshold,
                "action": "continue_monitoring"
            }
        
        elif failure_confident and not success_confident:
            # Failure model confident, success model OOD
            print("CATEGORIZATION: FAILURE - Cannot see gauge reading accurately")
            return {
                "mode": "failure",
                "message": "Cannot see gauge reading accurately",
                "success_score": success_score,
                "failure_score": failure_score,
                "success_threshold": success_threshold,
                "failure_threshold": failure_threshold,
                "action": "adjust_view"
            }
        
        elif success_confident and failure_confident:
            # Both models confident - this is ambiguous
            print("CATEGORIZATION: AMBIGUOUS - Both models confident, manual inspection needed")
            return {
                "mode": "ambiguous",
                "message": "Both models confident but conflicting - manual inspection needed",
                "success_score": success_score,
                "failure_score": failure_score,
                "success_threshold": success_threshold,
                "failure_threshold": failure_threshold,
                "action": "manual_inspection"
            }
        
        else:  # Both models OOD
            # Both models detect OOD - need to move robot/PTZ camera
            print("CATEGORIZATION: ANOMOLOUS - Cannot detect gauge accurately check for shadows, blurriness, bad lightning, etc.")
            return {
                "mode": "move",
                "message": "Cannot detect gauge accurately",
                "success_score": success_score,
                "failure_score": failure_score,
                "success_threshold": success_threshold,
                "failure_threshold": failure_threshold,
                "action": "move_robot_ptz"
            }
    
    def _scp_to_laptop(self, local_file_path, remote_user="ubuntu", remote_host="your-laptop-ip", remote_dir="~/ptz_commands"):
        """Automatically SCP the PTZ command file to laptop."""
        try:
            import subprocess
            import os
            
            # Check if file exists
            if not os.path.exists(local_file_path):
                print(f"Warning: Local file {local_file_path} not found for SCP")
                return False
            
            # Build SCP command
            remote_path = f"{remote_user}@{remote_host}:{remote_dir}/"
            scp_cmd = ["scp", local_file_path, remote_path]
            
            print(f"SCPing {local_file_path} to {remote_path}")
            
            # Execute SCP
            result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                print(f"Successfully SCPed to laptop: {os.path.basename(local_file_path)}")
                return True
            else:
                print(f"SCP failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print("SCP timed out after 30 seconds")
            return False
        except Exception as e:
            print(f"Error during SCP: {e}")
            return False
    
    def _write_ptz_command(self, decision, timestamp=None):
        """Write PTZ camera command to JSON file in robot_commands directory."""
        if timestamp is None:
            from datetime import datetime
            timestamp = datetime.now().isoformat()
        
        # Create command based on decision
        if decision["action"] == "move_robot_ptz":
            # Anomaly detected - move PTZ camera
            command = {
                "command": "ptz_move",
                "timestamp": timestamp,
                "reason": decision["message"],
                "parameters": {
                    "pan": 0.0,      # Hardcoded for now
                    "tilt": 0.0,     # Hardcoded for now  
                    "zoom": 2.0      # Hardcoded for now
                },
                "priority": "high",
                "detection_scores": {
                    "success_score": decision.get("success_score", 0.0),
                    "failure_score": decision.get("failure_score", 0.0)
                }
            }
        elif decision["action"] == "adjust_view":
            # Failure mode - adjust view
            command = {
                "command": "ptz_adjust",
                "timestamp": timestamp,
                "reason": decision["message"],
                "parameters": {
                    "pan": 0.0,      # Hardcoded for now
                    "tilt": 0.0,     # Hardcoded for now
                    "zoom": 2.0      # Hardcoded for now
                },
                "priority": "medium",
                "detection_scores": {
                    "success_score": decision.get("success_score", 0.0),
                    "failure_score": decision.get("failure_score", 0.0)
                }
            }
        else:
            # No PTZ movement needed
            return
        
        # Write command to JSON file
        try:
            import json
            filename = f"robot_commands/ptz_command_{timestamp.replace(':', '-').replace('.', '-')}.json"
            with open(filename, 'w') as f:
                json.dump(command, f, indent=2)
            print(f"PTZ command written to: {filename}")
            
        except Exception as e:
            print(f"Error writing PTZ command: {e}")
    
    def process_images(self, prev_bgr, curr_bgr):
        """Process a pair of images and return the decision."""
        print(f"Processing image pair: {prev_bgr.shape} -> {curr_bgr.shape}")
        
        # Process images and make decision
        scores = self._process_image_pair(prev_bgr, curr_bgr)
        decision = self._make_decision(scores)
        
        # Write PTZ command if needed
        self._write_ptz_command(decision)
        
        return decision
    
    def test_success_command(self):
        """Test sending a success command to the robot."""
        print("\n=== TESTING SUCCESS COMMAND ===")
        from datetime import datetime
        timestamp = datetime.now().isoformat()
        
        # Create a mock success decision
        decision = {
            "mode": "success",
            "message": "TEST: Successfully detecting gauge reading",
            "success_score": 0.05,  # Below threshold
            "failure_score": 0.15,  # Above threshold
            "success_threshold": 0.1,
            "failure_threshold": 0.1,
            "action": "continue_monitoring"
        }
        
        print(f"Success Score: {decision['success_score']:.6f} (below threshold {decision['success_threshold']:.6f})")
        print(f"Failure Score: {decision['failure_score']:.6f} (above threshold {decision['failure_threshold']:.6f})")
        print("Result: SUCCESS - Gauge reading detected accurately")
        print("Action: Continue monitoring (no PTZ movement needed)")
        print("\nSUCCESS: Ready for next gauge capture.")
        
        # No PTZ command needed for success - just log the success
        try:
            filename = f"robot_commands/success_log_{timestamp.replace(':', '-').replace('.', '-')}.json"
            log_entry = {
                "event": "success",
                "timestamp": timestamp,
                "message": "Gauge reading successfully detected",
                "detection_scores": {
                    "success_score": decision["success_score"],
                    "failure_score": decision["failure_score"]
                },
                "action": "continue_monitoring"
            }
            with open(filename, 'w') as f:
                json.dump(log_entry, f, indent=2)
            print(f"Success logged to: {filename}")
        except Exception as e:
            print(f"Error writing success log: {e}")
    
    def test_ood_command(self):
        """Test sending an OOD command to the robot."""
        print("\n=== TESTING OOD COMMAND ===")
        from datetime import datetime
        timestamp = datetime.now().isoformat()
        
        # Create a mock OOD decision
        decision = {
            "mode": "move",
            "message": "TEST: Cannot detect gauge accurately",
            "success_score": 0.25,  # Above threshold
            "failure_score": 0.35,  # Above threshold
            "success_threshold": 0.1,
            "failure_threshold": 0.1,
            "action": "move_robot_ptz"
        }
        
        print(f"Success Score: {decision['success_score']:.6f} (above threshold {decision['success_threshold']:.6f})")
        print(f"Failure Score: {decision['failure_score']:.6f} (above threshold {decision['failure_threshold']:.6f})")
        print("Result: ANOMALOUS - Cannot detect gauge accurately")
        print("Action: Move robot/PTZ camera")
        print("\nANOMALOUS: Unable to see gauge reading. Trying new position.")
        
        # Send PTZ command to zoom in by 2 for debugging
        command = {
            "command": "ptz_move",
            "timestamp": timestamp,
            "reason": "TEST: OOD command simulation - zoom in for debugging",
            "parameters": {
                "pan": 0.0,      # No pan movement
                "tilt": 0.0,     # No tilt movement
                "zoom": 2.0      # Zoom in by 2 for debugging
            },
            "priority": "high",
            "detection_scores": {
                "success_score": decision["success_score"],
                "failure_score": decision["failure_score"]
            }
        }
        
        try:
            filename = f"robot_commands/ood_command_{timestamp.replace(':', '-').replace('.', '-')}.json"
            with open(filename, 'w') as f:
                json.dump(command, f, indent=2)
            print(f"OOD PTZ command sent to robot: {filename}")
            print("Command: Zoom in by 2.0x for debugging")
        except Exception as e:
            print(f"Error writing OOD command: {e}")
    
    def test_failure_command(self):
        """Test sending a failure command to the robot."""
        print("\n=== TESTING FAILURE COMMAND ===")
        from datetime import datetime
        timestamp = datetime.now().isoformat()
        
        # Create a mock failure decision
        decision = {
            "mode": "failure",
            "message": "TEST: Cannot see gauge reading accurately",
            "success_score": 0.15,  # Above threshold
            "failure_score": 0.05,  # Below threshold
            "success_threshold": 0.1,
            "failure_threshold": 0.1,
            "action": "adjust_view"
        }
        
        print(f"Success Score: {decision['success_score']:.6f} (above threshold {decision['success_threshold']:.6f})")
        print(f"Failure Score: {decision['failure_score']:.6f} (below threshold {decision['failure_threshold']:.6f})")
        print("Result: FAILURE - Cannot see gauge reading accurately")
        print("Action: Continue inspection of other gauges.")
        print("\nFAILURE: Can see gauge but reading is obscured. Logging this failure for this gauge.")
        print("Ready for next gauge capture.")
        
        # Log the failure but don't send PTZ command
        try:
            filename = f"robot_commands/failure_log_{timestamp.replace(':', '-').replace('.', '-')}.json"
            log_entry = {
                "event": "failure",
                "timestamp": timestamp,
                "message": "Gauge visible but reading obscured",
                "detection_scores": {
                    "success_score": decision["success_score"],
                    "failure_score": decision["failure_score"]
                },
                "action": "log_failure"
            }
            with open(filename, 'w') as f:
                json.dump(log_entry, f, indent=2)
            print(f"Failure logged to: {filename}")
        except Exception as e:
            print(f"Error writing failure log: {e}")
    
    def start_interactive_mode(self):
        """Start interactive mode for testing commands."""
        # print("Starting interactive debugging mode...")
        # print("Type 's', 'o', 'f', or 'q' and press Enter:")
        
        try:
            while True:
                user_input = input("> ").strip().lower()
                
                if user_input == 's':
                    self.test_success_command()
                elif user_input == 'o':
                    self.test_ood_command()
                elif user_input == 'f':
                    self.test_failure_command()
                elif user_input == 'q':
                    print("Quitting interactive mode...")
                    break
                else:
                    print("Invalid command. Use: s (success), o (ood), f (failure), or q (quit)")
                
                print("\nType another command or 'q' to quit:")
                
        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting...")
        except EOFError:
            print("\nEOF reached. Exiting...")

if __name__ == "__main__":
    # Initialize the OOD detection system
    detector = FailServerDebug()
    
    print("OOD Detection system ready!")
    
    # Check if robot_commands directory exists
    robot_commands_dir = Path("robot_commands")
    if not robot_commands_dir.exists():
        print("Creating robot_commands directory...")
        robot_commands_dir.mkdir(exist_ok=True)
    
    # Start interactive mode
    detector.start_interactive_mode() 