import numpy as np
from scipy.ndimage import affine_transform
from scipy.optimize import minimize

class ImageRegistrator:
    """
    Multi-modal Image Registration engine maximizing Mutual Information (MI).
    Uses evolutionary optimization to align images without gradients.
    """

    def __init__(self, bins: int = 64):
        """
        :param bins: Number of histogram bins for joint entropy calculation.
        """
        self.bins = bins

    def _compute_mutual_information(self, fixed: np.ndarray, moving: np.ndarray) -> float:
        """
        Computes Shannon's Mutual Information: MI(A,B) = H(A) + H(B) - H(A,B).
        """
        # Joint 2D Histogram
        hist_2d, _, _ = np.histogram2d(
            fixed.ravel(), 
            moving.ravel(), 
            bins=self.bins
        )

        # Convert to Joint Probability Distribution (PDF)
        p_xy = hist_2d / np.sum(hist_2d)

        # Marginal Probabilities
        p_x = np.sum(p_xy, axis=1) # Fixed image marginal
        p_y = np.sum(p_xy, axis=0) # Moving image marginal

        # Entropy Calculation (H = - sum(p * log(p)))
        # Using masked log to handle p=0 safely
        h_x = -np.sum(p_x * np.ma.log(p_x))
        h_y = -np.sum(p_y * np.ma.log(p_y))
        h_xy = -np.sum(p_xy * np.ma.log(p_xy))

        return h_x + h_y - h_xy

    def _apply_transform(self, image: np.ndarray, params: list) -> np.ndarray:
        """
        Applies a Rigid 2D Transformation (Rotation + Translation).
        :param params: [angle_degrees, translation_x, translation_y]
        """
        angle, tx, ty = params
        angle_rad = np.deg2rad(angle)

        # Construct 2D Rotation Matrix
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        rotation_matrix = np.array([[c, -s], [s, c]])
        
        # Adjust offset to rotate around the image center
        center_shift = np.array(image.shape) / 2.0 - 0.5
        offset = center_shift - np.dot(rotation_matrix, center_shift)
        offset += np.array([tx, ty]) # Apply translation vector

        # Apply affine transformation with linear interpolation
        return affine_transform(
            image, 
            rotation_matrix, 
            offset=offset, 
            order=1, 
            mode='constant', 
            cval=0.0
        )

    def _cost_function(self, params, fixed, moving_original):
        """
        Optimization Objective: Minimize Negative Mutual Information.
        """
        transformed_moving = self._apply_transform(moving_original, params)
        mi = self._compute_mutual_information(fixed, transformed_moving)
        return -mi

    def register(self, fixed_image: np.ndarray, moving_image: np.ndarray):
        """
        Executes the rigid registration pipeline.
        
        :param fixed_image: The target reference image.
        :param moving_image: The source image to be aligned.
        :return: (aligned_image, optimal_parameters)
        """
        # Initial search point: Identity transformation
        initial_params = [0, 0, 0]
        
        # Optimization using Powell's method (robust for non-convex image metrics)
        result = minimize(
            self._cost_function,
            initial_params,
            args=(fixed_image, moving_image),
            method='Powell',
            tol=1e-3,
            options={'disp': False} # Muted verbose output for production
        )

        final_image = self._apply_transform(moving_image, result.x)
        return final_image, result.x