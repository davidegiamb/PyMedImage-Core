import numpy as np
from scipy.fft import fft, ifft, fftfreq


class CTReconstructor:
    """
    CT Reconstruction engine implementing the Filtered Back-Projection (FBP) algorithm.

    Solves the inverse problem of recovering a 2D attenuation map from its
    Radon transform (sinogram), using frequency-domain filtering to compensate
    for the radial sampling density of the back-projection operator.

    Parameters
    ----------
    filter_type : str
        Frequency-domain filter kernel. Options: 'ram-lak', 'cosine', 'shepp-logan'.
    output_size : int
        Side length of the square output image (pixels).
    """

    SUPPORTED_FILTERS = ('ram-lak', 'cosine', 'shepp-logan')

    def __init__(self, filter_type: str = 'ram-lak', output_size: int = 128) -> None:
        filter_type = filter_type.lower()
        if filter_type not in self.SUPPORTED_FILTERS:
            raise ValueError(
                f"Unknown filter '{filter_type}'. "
                f"Supported: {self.SUPPORTED_FILTERS}"
            )
        self.filter_type = filter_type
        self.output_size = output_size

    def _get_filter(self, size: int) -> np.ndarray:
        """
        Constructs the ramp filter (and optional window) in the frequency domain.

        Parameters
        ----------
        size : int
            Length of the padded projection (number of frequency bins).

        Returns
        -------
        np.ndarray
            1-D filter array to be multiplied with the FFT of each projection.
        """
        freqs = fftfreq(size)
        ramp = np.abs(freqs)

        if self.filter_type == 'ram-lak':
            return ramp

        elif self.filter_type == 'cosine':
            window = np.cos(np.pi * freqs)
            window = np.maximum(window, 0.0)
            return ramp * window

        elif self.filter_type == 'shepp-logan':
            with np.errstate(divide='ignore', invalid='ignore'):
                window = np.sin(np.pi * freqs) / (np.pi * freqs)
            window[0] = 1.0
            return ramp * window

    def reconstruct(self, sinogram: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Executes the full FBP pipeline: Pad → FFT → Filter → IFFT → Back-project.

        Parameters
        ----------
        sinogram : np.ndarray
            2-D array of shape (num_angles, num_detectors).
        theta : np.ndarray
            1-D array of projection angles in degrees.

        Returns
        -------
        np.ndarray
            Reconstructed image of shape (output_size, output_size).
        """
        num_angles, num_detectors = sinogram.shape

        # Zero-pad projections to reduce circular convolution artifacts
        pad_width = num_detectors // 2
        padded_sino = np.pad(sinogram, ((0, 0), (pad_width, pad_width)), mode='edge')
        padded_cols = padded_sino.shape[1]

        # Frequency-domain filtering
        sino_fft = fft(padded_sino, axis=1)
        filt = self._get_filter(padded_cols)
        filtered_sino = np.real(ifft(sino_fft * filt, axis=1))

        # Crop back to original detector width
        filtered_sino = filtered_sino[:, pad_width:-pad_width]

        return self._back_project(filtered_sino, theta)

    def _back_project(self, sinogram: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Back-projects filtered profiles onto the image grid.

        Uses vectorized coordinate rotation and linear interpolation
        to map each filtered projection back into image space.

        Parameters
        ----------
        sinogram : np.ndarray
            Filtered sinogram of shape (num_angles, num_detectors).
        theta : np.ndarray
            Projection angles in degrees.

        Returns
        -------
        np.ndarray
            Reconstructed image of shape (output_size, output_size).
        """
        num_angles, num_detectors = sinogram.shape
        reconstruction = np.zeros((self.output_size, self.output_size))

        # Image grid centered at origin
        ax = np.linspace(-num_detectors / 2, num_detectors / 2, self.output_size)
        x, y = np.meshgrid(ax, ax)
        detector_indices = np.arange(num_detectors)

        for i, angle_deg in enumerate(theta):
            angle_rad = np.deg2rad(angle_deg)

            # Project each pixel (x, y) onto the detector line for this angle
            t = x * np.cos(angle_rad) + y * np.sin(angle_rad)

            # Convert from centered coordinates to array indices
            t_indices = t + num_detectors / 2

            # Interpolate the filtered projection at each projected position
            projection = sinogram[i, :]
            reconstruction += np.interp(t_indices, detector_indices, projection,
                                        left=0, right=0)

        # Normalization from the continuous Radon inversion formula
        return reconstruction * (np.pi / (2 * num_angles))
