import numpy as np
from scipy.fft import fft, ifft, fftfreq

class CTReconstructor:
    """
    CT Reconstruction Engine implementing the Filtered Back-Projection (FBP) algorithm.
    """

    def __init__(self, filter_type: str = 'ram-lak', output_size: int = 128):
        """
        :param filter_type: Frequency domain filter ('ram-lak', 'cosine', 'shepp-logan').
        :param output_size: Output image dimension (square).
        """
        self.filter_type = filter_type.lower()
        self.output_size = output_size

    def _get_filter(self, size: int) -> np.ndarray:
        """Constructs the filter in the frequency domain."""
        freqs = fftfreq(size)
        w = np.abs(freqs) 

        if self.filter_type == 'ram-lak':
            return w
        
        elif self.filter_type == 'cosine':
            # Cosine windowing to reduce high-frequency noise
            cosine_window = np.cos(np.pi * freqs)
            cosine_window[cosine_window < 0] = 0
            return w * cosine_window
        
        elif self.filter_type == 'shepp-logan':
            # Sinc-based apodization
            with np.errstate(divide='ignore', invalid='ignore'):
                sinc_window = np.sin(np.pi * freqs) / (np.pi * freqs)
            sinc_window[0] = 1.0 
            return w * sinc_window
            
        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}")

    def reconstruct(self, sinogram: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Executes the FBP pipeline: Padding -> FFT -> Filtering -> IFFT -> Backprojection.
        
        :param sinogram: 2D array (Angles x Detector_Pixels).
        :param theta: 1D array of projection angles in degrees.
        """
        num_angles, num_detectors = sinogram.shape
        
        # Zero-padding to avoid aliasing and improve FFT performance
        pad_width = num_detectors // 2
        padded_sino = np.pad(sinogram, ((0, 0), (pad_width, pad_width)), mode='edge')
        padded_cols = padded_sino.shape[1]

        # 1. Frequency Domain Filtering
        sino_fft = fft(padded_sino, axis=1)
        filt = self._get_filter(padded_cols)
        filtered_sino_fft = sino_fft * filt 

        # 2. Inverse FFT (taking real part to remove numerical noise)
        filtered_sino = np.real(ifft(filtered_sino_fft, axis=1))
        
        # Crop back to original detector size
        filtered_sino = filtered_sino[:, pad_width:-pad_width]

        return self._back_project(filtered_sino, theta)

    def _back_project(self, sinogram: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Back-projects filtered profiles onto the image grid.
        Uses vectorized coordinate transformation and numpy linear interpolation.
        """
        num_angles, num_detectors = sinogram.shape
        reconstruction = np.zeros((self.output_size, self.output_size))
        
        # Define grid centered at (0,0)
        ax = np.linspace(-num_detectors/2, num_detectors/2, self.output_size)
        x, y = np.meshgrid(ax, ax)
        
        # Pre-calculate detector indices for interpolation
        detector_indices = np.arange(num_detectors)

        for i, angle_deg in enumerate(theta):
            angle_rad = np.deg2rad(angle_deg)
            
            # Rotate coordinates (Radon domain transformation)
            # t represents the position on the detector line for each pixel (x,y)
            t = x * np.cos(angle_rad) + y * np.sin(angle_rad)
            
            # Shift center to array coordinates
            t_indices = t + num_detectors / 2
            
            # Linear Interpolation
            # np.interp is significantly faster than scipy.interpolate.interp1d inside loops
            projection = sinogram[i, :]
            back_projection = np.interp(t_indices, detector_indices, projection, left=0, right=0)
            
            reconstruction += back_projection

        # Normalization factor derived from Radon inversion formula
        return reconstruction * (np.pi / (2 * num_angles))