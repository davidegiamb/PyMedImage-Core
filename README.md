# PyMedImage-Core: Medical Imaging Algorithms from Scratch

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Status](https://img.shields.io/badge/Status-Educational-green)

## What's this about?
This is my attempt at building medical imaging algorithms from the ground up. No black-box libraries, no pre-packaged solutions – just the core math and physics behind CT reconstruction and image registration.
I built this to actually understand how these techniques work, not just use them. If you're also curious about what happens under the hood of medical imaging software, this might be interesting to you.

## What's inside

### 1. CT Reconstruction Engine (`src/reconstruction.py`)
I implemented Filtered Back-Projection (FBP) to reconstruct CT images from sinograms. Basically simulating how a CT scanner goes from raw projections to an actual image you can interpret. I added different filters (Ram-Lak, Cosine, Shepp-Logan) to deal with the blurring you get from naive back-projection, and optimized the back-projection step with vectorization and linear interpolation.

### 2. Image Registration Engine (`src/registration.py`)
This module handles rigid registration between different medical images (think aligning an MRI with a CT scan). I'm using Mutual Information as the similarity metric – it's based on information theory and works well even when the images have different contrast characteristics. The optimization uses Powell's method since the cost function is pretty non-convex and derivative-free methods handle that better.

## Running it
Install dependencies: `pip install -r requirements.txt`
Then check out the notebooks in `notebooks/` to see everything in action. The demos show both the reconstruction pipeline and registration examples with real transforms and noise.




