import numpy as np
from scipy.ndimage import affine_transform
from scipy.optimize import minimize


class ImageRegistrator:
    """
    Multi-modal Image Registration engine using Mutual Information (MI).

    Aligns a moving image to a fixed reference by finding the rigid
    transformation (rotation + translation) that maximizes the statistical
    dependence between the two intensity distributions.

    Parameters
    ----------
    bins : int
        Number of histogram bins for joint/marginal entropy estimation.
        Higher values increase sensitivity but require more data.
    """

    def __init__(self, bins: int = 64) -> None:
        self.bins = bins

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """
        Maps an arbitrary angle to the canonical range (-180, 180] degrees.

        This avoids ambiguity in the recovered parameters (e.g. 350° vs -10°)
        and keeps the optimizer within a meaningful search region.

        Parameters
        ----------
        angle : float
            Angle in degrees, possibly outside [-180, 180].

        Returns
        -------
        float
            Equivalent angle in the range (-180, 180].
        """
        return (angle + 180) % 360 - 180

    def _compute_mutual_information(self, fixed: np.ndarray, moving: np.ndarray) -> float:
        """
        Computes Shannon's Mutual Information: MI(A, B) = H(A) + H(B) - H(A, B).

        Parameters
        ----------
        fixed : np.ndarray
            Reference image (2-D).
        moving : np.ndarray
            Transformed moving image (2-D, same shape as fixed).

        Returns
        -------
        float
            Mutual information value (non-negative; higher means better alignment).
        """
        # Joint 2D histogram
        hist_2d, _, _ = np.histogram2d(
            fixed.ravel(),
            moving.ravel(),
            bins=self.bins
        )

        # Joint probability distribution
        p_xy = hist_2d / np.sum(hist_2d)

        # Marginal distributions
        p_x = np.sum(p_xy, axis=1)
        p_y = np.sum(p_xy, axis=0)

        # Shannon entropy: H = -sum(p * log(p)), using masked log for p=0
        h_x = -np.sum(p_x * np.ma.log(p_x))
        h_y = -np.sum(p_y * np.ma.log(p_y))
        h_xy = -np.sum(p_xy * np.ma.log(p_xy))

        return h_x + h_y - h_xy

    def _apply_transform(self, image: np.ndarray, params: list) -> np.ndarray:
        """
        Applies a rigid 2D transformation (rotation around center + translation).

        Parameters
        ----------
        image : np.ndarray
            2-D image to transform.
        params : list
            [angle_degrees, translation_x, translation_y].

        Returns
        -------
        np.ndarray
            Transformed image (same shape as input).
        """
        angle, tx, ty = params
        angle_rad = np.deg2rad(angle)

        # 2D rotation matrix
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        rotation_matrix = np.array([[c, -s], [s, c]])

        # Offset so that rotation is applied around the image center
        center = np.array(image.shape) / 2.0 - 0.5
        offset = center - rotation_matrix @ center
        offset += np.array([tx, ty])

        return affine_transform(
            image,
            rotation_matrix,
            offset=offset,
            order=1,
            mode='constant',
            cval=0.0
        )

    def _cost_function(self, params: np.ndarray, fixed: np.ndarray,
                       moving_original: np.ndarray) -> float:
        """
        Optimization objective: minimize negative Mutual Information.

        Parameters
        ----------
        params : np.ndarray
            Current transformation parameters [angle, tx, ty].
        fixed : np.ndarray
            Reference image.
        moving_original : np.ndarray
            Original (unaligned) moving image.

        Returns
        -------
        float
            Negative MI (to be minimized).
        """
        transformed = self._apply_transform(moving_original, params)
        return -self._compute_mutual_information(fixed, transformed)

    def register(self, fixed_image: np.ndarray,
                 moving_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Executes the rigid registration pipeline.

        Uses Powell's method with bounded angle search to find the rigid
        transformation that maximizes Mutual Information between the two images.

        Parameters
        ----------
        fixed_image : np.ndarray
            Target reference image (2-D).
        moving_image : np.ndarray
            Source image to be aligned (2-D, same shape as fixed_image).

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            - Aligned image (2-D, same shape as input).
            - Optimal parameters as array [angle_deg, tx, ty].
        """
        initial_params = [0.0, 0.0, 0.0]

        # Bound the rotation to [-180, 180] to avoid angular ambiguity;
        # translations are bounded to half the image size.
        half_size = max(fixed_image.shape) / 2.0
        bounds = [(-180.0, 180.0), (-half_size, half_size), (-half_size, half_size)]

        result = minimize(
            self._cost_function,
            initial_params,
            args=(fixed_image, moving_image),
            method='Powell',
            bounds=bounds,
            tol=1e-3
        )

        # Normalize the recovered angle to (-180, 180]
        optimal_params = result.x.copy()
        optimal_params[0] = self._normalize_angle(optimal_params[0])

        aligned_image = self._apply_transform(moving_image, optimal_params)
        return aligned_image, optimal_params
