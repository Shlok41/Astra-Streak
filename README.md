# Astra-Streak

Astra-Streak explores ways to detect fast-moving asteroids (FMAs) in astronomical images. An asteroid can leave a long streak when it moves while the camera is taking a picture. Detecting these streaks matters because it can help identify moving objects, reduce false detections, and improve the analysis of astronomical observations.

The project includes synthetic data generators, image preprocessing examples, a CNN trained on synthetic thumbnails, and a notebook for training EfficientNetB5 on an external image collection.

## Notebooks and scripts

Run the notebooks from the repository root.

1. **`Synthetic Streak Generator.ipynb`** or **`Synthetic Streak Generator.py`** creates one 256 by 256 synthetic streak and optional Gaussian noise, then saves clean and noisy FITS files.
2. **`Muliple Streak Generator.ipynb`** creates one 256 by 256 image with one to five synthetic streaks and saves clean and noisy FITS files.
3. **`image preprocess.ipynb`** loads one noisy FITS file. It applies log scaling, denoising, sharpening, edge detection, contour filtering, and the Hough line transform.
4. **`Streak_Detection.ipynb`** is a standalone synthetic-data example. It creates a 10,000 by 10,000 simulated image, extracts 15 by 15 thumbnails for stars and streaks, trains a small CNN, and evaluates it.
5. **`CNN_model_for_streak_detection.ipynb`** defines a U-Net-style 256 by 256 segmentation model. It is a template and needs an external `data` and `labels` NumPy dataset plus a `PIL.ImageFilter` import before it can run.
6. **`Streak detection using own train and test data.ipynb`** loads an external ZTF FITS image, makes thumbnails, loads external training and validation directories, trains EfficientNetB5, and evaluates the model on external test directories.

The synthetic generator and the primary CNN are independent of the notebook that uses own data. A simple learning order is:

1. Run `Synthetic Streak Generator.ipynb`.
2. Run `image preprocess.ipynb`.
3. Run `Streak_Detection.ipynb`.
4. Run `Muliple Streak Generator.ipynb` when multiple-streak examples are needed.
5. Prepare external data before running `Streak detection using own train and test data.ipynb`.
6. Treat `CNN_model_for_streak_detection.ipynb` as unfinished work rather than a ready training pipeline.

## Installation

Use Python 3.10 or newer and create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name astra-streak
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

TensorFlow and OpenCV may require compatible operating-system packages. GPU support may require an additional TensorFlow GPU setup, matching CUDA drivers, and matching cuDNN packages.

## Synthetic data

Open `Synthetic Streak Generator.ipynb` or run:

```bash
python "Synthetic Streak Generator.py"
```

The script creates 256 by 256 Gaussian streak images. The default settings create 10 streaks and save both clean and noisy FITS files.

`Muliple Streak Generator.ipynb` creates one combined image for one to five randomly placed streaks.

The notebooks currently contain Windows paths. These paths must be replaced with local paths before the notebooks can save files.

## Train the models

For the standalone synthetic CNN:

1. Open `Streak_Detection.ipynb`.
2. Run all cells in order.
3. The notebook creates the synthetic image, extracts thumbnails, splits the data, trains for five epochs, and prints test accuracy.

This notebook uses TensorFlow/Keras and requires enough memory for a 10,000 by 10,000 NumPy array and 100,000 source and streak objects.

For the external EfficientNetB5 workflow:

1. Supply a real astronomical FITS file.
2. Organize training and validation images into subfolders named for the classes, such as `Training/streaked` and `Training/clean`.
3. Put test images in a test directory.
4. Update the notebook paths.
5. Run the cells in order.

The notebook uses 128 by 128 RGB images, a batch size of 32, EfficientNetB5, binary cross-entropy, and five epochs.

The segmentation notebook does not have a complete data loader and is not ready to train.

## Test

`Streak_Detection.ipynb` evaluates the small CNN on its held-out synthetic test set.

`Streak detection using own train and test data.ipynb` evaluates the EfficientNetB5 model on external test images and prints accuracy and positive/negative counts.

The preprocessing notebook demonstrates streak detection with Canny edges and Hough line detection. It does not provide a numeric test accuracy.

## Results in saved notebook outputs

The saved `Streak_Detection.ipynb` output reports:

- 49,852 star thumbnails extracted.
- 49,843 streak thumbnails extracted.
- Training accuracy was 94.01%, 96.85%, 97.14%, 97.34%, and 97.46% over epochs 1 to 5.
- Test accuracy was 97.4%.

The saved `Streak detection using own train and test data.ipynb` output reports:

- 6,000 training images and 400 validation images.
- Training accuracy reached 100.00% on epoch 5.
- Validation accuracy was 100.00% from epoch 1 through epoch 5.
- One evaluation reported 96.08% accuracy and a loss of 0.5716.
- A second test run reported 92.00% accuracy and a loss of 0.6043.
- Another test output reported 76.69% accuracy and a loss of 0.6043.
- Training accuracy and validation accuracy in the final catalog were 99.98% and 100.00%.

These numbers describe the saved runs only. They are not a comparison of the notebooks, and no independent benchmark is provided.

## Known limitations

- The saved data and training outputs are incomplete. Many results depend on FITS files and image folders that are not in this repository.
- Synthetic images are simpler than real astronomical images.
- Stars, streaks, background noise, and overlapping objects can produce false detections.
- Galaxies, satellites, airplane trails, hot pixels, dead pixels, cosmic rays, and bad image columns are not handled by every example.
- Some notebooks use old TensorFlow/Keras APIs or APIs with changed arguments.
- The EfficientNet notebook has multiple separate test sections and some possible label-shape or class-directory problems.
- The segmentation notebook is a template that requires external NumPy arrays named `data` and `labels`; it now checks for these arrays and prints a clear error when they are missing.
- Hardcoded Windows paths prevent the notebooks and script from running unchanged on another computer.
- Results may differ by software version, random seed, hardware, and dataset.

## Next steps

- Add a portable data-loader configuration.
- Add a small checked-in example dataset.
- Clean and standardize the notebooks.
- Add command-line training and testing scripts.
- Add held-out test data and per-class metrics.
- Add clear checks for corrupted, missing, and blank images.
- Use current TensorFlow/Keras APIs.

## Provenance

`Streak_Detection.ipynb` explicitly says that its model setup is based on the model example in Rowel Atienza’s "Advanced Deep Learning with Keras" and links to a GitHub source. The notebook also contains saved output paths under `mommermi`, but no clear upstream license is included in this repository. Use and redistribute this notebook carefully until the upstream license and copyright terms are confirmed.

No explicit third-party source or license notice was found for the other notebooks or Python script in the repository. `streaked_image_16.jpg` has no identified source or provenance in the checked-in files.
