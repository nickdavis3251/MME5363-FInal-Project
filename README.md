# MME5363 Final Project: U-Net Segmentation of SEM Wafer Defects

This project trains a U-Net in PyTorch to segment defects in scanning electron microscope (SEM) images of semiconductor wafers. It uses the Carinthia-S dataset.

## Repository contents

| File | Description |
|------|-------------|
| `Final_project.ipynb` | Jupyter notebook with the U-Net model and the project code |

## Notebook contents

| Cell | Contents |
|------|----------|
| 1 | Imports |
| 2 | U-Net architecture (`DoubleConv`, `DownSample`, `UpSample`, `UNet`): 4 encoder levels (64 to 512 channels), a 1024-channel bottleneck, 4 decoder levels with skip connections, and a 1×1 output convolution |
| 3 | `CarinthiaDataset`: loads the Carinthia-S images and masks |
| 4 | Train / validation / test split (70% / 15% / 15%, fixed seed 42): 3,214 / 689 / 688 images |
| 5 | Device setup: uses the GPU (CUDA) when available, otherwise the CPU |
| 6 | Training setup: frees GPU memory from any previous run, then creates the DataLoaders (batch size 8), `UNet(in_channels=1, num_classes=1)`, AdamW optimizer (learning rate 3e-4) and `BCEWithLogitsLoss` |
| 7 | `dice_coefficient`: measures the overlap between predicted and true masks (1 = perfect, 0 = none) |
| 8 | Training loop: trains for 10 epochs, reports loss and Dice on the training and validation sets each epoch, and saves the final model to `my_checkpoint.pth` |

The saved model file (`my_checkpoint.pth`, about 124 MB) is not included in the repository because it is larger than GitHub's 100 MB file limit. Run the notebook to create it.

### Code credits

- **U-Net model, dataset class, device setup, training setup, Dice coefficient and training loop:** adapted from [Mastering U-Net: A Step-by-Step Guide to Segmentation from Scratch with PyTorch](https://medium.com/@fernandopalominocobo/mastering-u-net-a-step-by-step-guide-to-segmentation-from-scratch-with-pytorch-6a17c5916114) by Fernando Palomino Cobo (FernandoPC96), published on Medium.
- **Claude-generated or Claude-modified code:** parts of the notebook were written or adapted with Claude (Claude Code, Anthropic). This includes rewriting the dataset class for Carinthia-S and the train/validation/test split. Each cell's header comment says which source it comes from.

### `CarinthiaDataset`

```python
dataset = CarinthiaDataset(root_path="data", image_size=256, limit=None)
image, mask = dataset[0]   # each has shape [1, 256, 256]
```

- **Pairing:** images and masks are matched through `carinthia-s.csv` by file name, not by sorting the two folders.
- **Images:** loaded as grayscale (1 channel), resized to `image_size` × `image_size` (the originals are 480×480), with values scaled to 0–1.
- **Masks:** resized with nearest-neighbour interpolation and then thresholded, so every pixel is exactly 0 (background) or 1 (defect).
- **`image_size`:** must be divisible by 16, because the U-Net halves the image size four times.
- **`limit`:** optionally uses only the first *n* samples, which is useful for quick tests.
- **Labels:** each image's defect class (1 to 6) is kept in `dataset.labels`.

Because the images have 1 channel and the masks are binary, create the model with `UNet(in_channels=1, num_classes=1)` and train it with a loss that takes raw logits, such as `torch.nn.BCEWithLogitsLoss`. Defects cover only about 3% of the pixels on average, so Dice or IoU are more informative metrics than pixel accuracy.

## Data

The dataset is **not included** in this repository. Download it from Zenodo and place it as described below.

### Download

1. Download `data.zip` (about 139 MB) from the Carinthia-S dataset: https://doi.org/10.5281/zenodo.16895427
2. Unzip it into the root of this repository so that the layout is:

```
data/
├── images/            # 4,591 SEM defect images (.jpg)
├── masks/             # 4,591 binary segmentation masks (.png), one per image
└── carinthia-s.csv    # index: image_path;mask_path;filename;label
```

> **Watch for an extra folder when unzipping.** Some unzip tools, including Windows "Extract All", put the contents inside an extra folder named after the zip file, giving a path like `data (2)/data/images`. If that happens, move the inner `data` folder up so it sits next to `Final_project.ipynb`. Otherwise the notebook cannot find the files.

Each image is paired with the mask that has the same file name. The `label` column assigns every image to one of six defect classes (1 to 6).

The `data/` folder is listed in `.gitignore`, so it will not be committed.

### Sources and citation

This project uses the **Carinthia-S** dataset, which adds expert-validated binary segmentation masks to the original **Carinthia** dataset. Please cite both:

> Kofler, C., & Hasić, V. (2025). *Carinthia-S dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.16895427

> Kofler, C., Strauß, S., Zernig, A., Lazaro Garcia, E., Boxleitner, M., Mayr, B., Dicillia-Kovatsch, I., & Dohr, C. A. (2024). *Carinthia dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10715190

### License

Both datasets are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The data is used here without modification.

## Setup

The project was developed with Python 3.14 in a conda environment, using PyTorch 2.15.0 with CUDA 13.4.

1. Create and activate an environment:

   ```
   conda create -n FinalProjectML python=3.14
   conda activate FinalProjectML
   ```

2. Install PyTorch with GPU support. On Windows or Linux with an NVIDIA GPU, install the CUDA build:

   ```
   pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
   ```

   The CUDA 13.4 build needs an NVIDIA driver that supports CUDA 13.4 or newer. Run `nvidia-smi` to check. For a different CUDA version, or for a CPU-only install, use the selector at https://pytorch.org/get-started/locally/. The code also runs on the CPU, but training is much slower.

   If a CPU-only build is already installed, run `pip uninstall -y torch torchvision` first. Otherwise pip treats the same version number as already installed and skips the CUDA build.

3. Install the other packages:

   ```
   pip install numpy opencv-python pillow matplotlib tqdm jupyterlab
   ```

4. Check that PyTorch can see the GPU:

   ```
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   The output should end in `True`.

5. Download the data as described in [Data](#data), then start JupyterLab with `jupyter lab` and open `Final_project.ipynb`.
