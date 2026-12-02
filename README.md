# MME5363 Final Project: U-Net Segmentation of SEM Wafer Defects

This project trains a U-Net in PyTorch to segment defects in scanning electron microscope (SEM) images of semiconductor wafers. It uses the Carinthia-S dataset.

## Repository contents

| File | Description |
|------|-------------|
| `Final_project.ipynb` | Jupyter notebook with the U-Net model and the project code |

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

Each image is paired with the mask that has the same file name. The `label` column assigns every image to one of six defect classes (1 to 6).

The `data/` folder is listed in `.gitignore`, so it will not be committed.

### Sources and citation

This project uses the **Carinthia-S** dataset, which adds expert-validated binary segmentation masks to the original **Carinthia** dataset. Please cite both:

> Kofler, C., & Hasić, V. (2025). *Carinthia-S dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.16895427

> Kofler, C., Strauß, S., Zernig, A., Lazaro Garcia, E., Boxleitner, M., Mayr, B., Dicillia-Kovatsch, I., & Dohr, C. A. (2024). *Carinthia dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10715190

### License

Both datasets are licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The data is used here without modification.

## Requirements

- Python 3
- PyTorch and torchvision (a CUDA build is recommended for training on a GPU)
- NumPy, OpenCV (`opencv-python`), Pillow, Matplotlib, tqdm
- JupyterLab or Jupyter Notebook
