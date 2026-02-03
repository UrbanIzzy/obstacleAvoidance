import cv2
import torch
import numpy as np

class DepthEstimator:
    def __init__(self, model_type="MiDaS_small"):
        """
        Initializes the MiDaS depth estimation model.
        model_type: "MiDaS_small" (faster, less accurate) or "DPT_Large" (slower, more accurate)
        """
        print(f"Loading Depth Model ({model_type})...")
        
        # Load the model from torch hub
        self.midas = torch.hub.load("intel-isl/MiDaS", model_type)
        
        # Move to GPU if available, else CPU
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.midas.to(self.device)
        self.midas.eval()

        # Load the transform pipeline
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

    def compute_depth(self, frame):
        """
        Takes a BGR frame (numpy array), computes the depth map.
        Returns: A normalized color-mapped depth image for display.
        """
        # 1. Transform input for the model
        input_batch = self.transform(frame).to(self.device)

        # 2. Predict depth
        with torch.no_grad():
            prediction = self.midas(input_batch)

            # Resize to original resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        # 3. Convert to numpy
        depth_map = prediction.cpu().numpy()

        # 4. Normalize for visualization (0 to 255)
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        depth_norm = (depth_map - depth_min) / (depth_max - depth_min)
        depth_norm = (depth_norm * 255).astype(np.uint8)

        # 5. Apply heatmap color for better visualization
        depth_colormap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
        
        return depth_colormap