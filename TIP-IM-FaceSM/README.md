# TIP-IM FaceSM Attack

This repository contains code for running TIP-IM adversarial face attacks from a CSV file.

- `run_csv.py` runs the vanilla TIP-IM attack.
- `run_csv_facesm.py` runs the FaceSM version used in this project.

The scripts read image pairs from `pairs.csv`, generate adversarial images, save them to an output folder, and write the generated image path back into the CSV. This attack is only for impersonation.

## Requirements

This code expects a CUDA-capable GPU. The attack scripts call `.cuda()` directly, so CPU-only execution is not supported without code changes.

Install Python dependencies:

```bash
pip install numpy pandas torch torchvision opencv-python imageio scipy scikit-image six easydict deepface
```

Use a PyTorch build that matches your CUDA version. For example, install PyTorch from the official selector if the generic command above does not install a GPU-enabled build:

https://pytorch.org/get-started/locally/

## Model Checkpoints

The default source model is `ArcFace`, which expects this checkpoint:

```text
ckpts/model_ir_se50.pth
```

If the checkpoint is already present in `ckpts/`, the code will load it. If it is missing, the model loader tries to download it automatically from the URL defined in `networks/ArcFace.py`.

If automatic download fails, create the `ckpts` folder manually and place the checkpoint there:

```bash
mkdir -p ckpts
```

## Preparing Images

Put your face images in a local folder. For example:

```text
dataset_extractedfaces/
  lfw_pairs/
    Renee Zellweger_7.jpg
    Venus Williams_8.jpg
```

The current `align_methods/align.py` assumes that inputs are already face-cropped/aligned and resizes them to `112x112`.

## Preparing `pairs.csv`

The CSV must contain these columns:

```csv
img1,img2,dataset,attack_type
```

Example:

```csv
img1,img2,dataset,attack_type
lfw_pairs/Renee Zellweger_7.jpg,lfw_pairs/Venus Williams_8.jpg,lfw_pairs,impersonation_attack
lfw_pairs/Lance Armstrong_6.jpg,lfw_pairs/Venus Williams_16.jpg,lfw_pairs,impersonation_attack
```

Recommended setup:

- Keep `img1` and `img2` as paths relative to `--img_dir`.
- Set `--img_dir` to the folder that contains those relative paths.
- Use `attack_type` values that match the mode you want to run:
  - `impersonation_attack`

For example, if your image is:

```text
/home/user/data/dataset_extractedfaces/lfw_pairs/Renee Zellweger_7.jpg
```

then use this in `pairs.csv`:

```csv
lfw_pairs/Renee Zellweger_7.jpg
```

and pass:

```bash
--img_dir /home/user/data/dataset_extractedfaces
```

If you cloned this repository from GitHub, you will probably need to edit `pairs.csv`, because the included file may contain paths from the original machine or Colab environment.

## Run Vanilla TIP-IM

```bash
python run_csv.py \
  --mode impersonation_attack \
  --out_col tipim_attack_path \
  --csv_path ./pairs.csv \
  --img_dir /path/to/dataset_extractedfaces
```

By default, vanilla outputs are saved under:

```text
output/tipim_vanilla/
```

## Run TIP-IM + FaceSM

```bash
python run_csv_facesm.py \
  --mode impersonation_attack \
  --out_col tipim_attack_facesm \
  --csv_path ./pairs.csv \
  --img_dir /path/to/dataset_extractedfaces
```

By default, FaceSM outputs are saved under:

```text
output/tipim_facesm/
```

`run_csv_facesm.py` skips rows that already have a value in the output column, so it can be resumed after interruption.

## Evaluate Attack Results

After running both vanilla TIP-IM and TIP-IM + FaceSM, evaluate the generated adversarial images with:

```bash
python evaluate.py \
  --csv_path ./pairs.csv \
  --threshold_path "/path/to/thresholds (2).json" \
  --img_dir /path/to/dataset_extractedfaces
```

Put the correct local path to your threshold JSON in `--threshold_path`. The script assumes the JSON contains thresholds by DeepFace victim model and dataset, for example `VGG-Face` and `Facenet512`.

By default, evaluation uses:

```text
victim models: VGG-Face Facenet512
attack type: impersonation_attack
vanilla column: tipim_attack_path
FaceSM column: tipim_attack_facesm
```

To avoid overwriting the original CSV with evaluation columns, pass `--save_csv`:

```bash
python evaluate.py \
  --csv_path ./pairs.csv \
  --threshold_path "/path/to/thresholds (2).json" \
  --img_dir /path/to/dataset_extractedfaces \
  --save_csv ./pairs_evaluated.csv
```

The evaluation script prints a summary table and writes per-row similarity, breach, and impact columns back to the CSV.

## Useful Arguments

Common arguments for both CSV scripts:

| Argument | Default | Description |
| --- | --- | --- |
| `--csv_path` | `./datasets/pairs.csv` | Path to the CSV containing image pairs. |
| `--img_dir` | `/content/face_module/dataset_extractedfaces/celeba_pairs` | Base directory for images listed in the CSV. |
| `--mode` | varies by script | Attack type to run: `impersonation_attack` |
| `--out_col` | varies by script | CSV column where generated adversarial image paths are written. |
| `--output` | varies by script | Folder where adversarial images are saved. |
| `--num_iter` | `100` | Number of optimization iterations. |
| `--src_model` | `ArcFace` | Face recognition model used for attack generation. |
| `--gain` | `gain3` | Gain function: `gain1`, `gain2`, or `gain3`. |
| `--norm` | `l2` | Perturbation norm: `l2` or `linf`. |
| `--gamma` | `0.0` | Weight for the MMD regularization term. |

Although `config.py` contains thresholds for several recognizers, `get_model.py` currently implements `ArcFace`, `CosFace`, and `SphereFace`. Use one of those values for `--src_model` unless you add the missing model loader.

## Output

After each successful attack, the script:

1. Saves the adversarial image to the selected output folder.
2. Adds the saved image path to `pairs.csv` under `--out_col`.

Example new CSV column:

```csv
tipim_attack_path
output/tipim_vanilla/Renee Zellweger_7-12.png
```

## Troubleshooting

If you get `FileNotFoundError`, check that `pairs.csv` paths and `--img_dir` combine to the real image location.

If you get a CUDA error, confirm that:

- Your machine has an NVIDIA GPU.
- `torch.cuda.is_available()` returns `True`.
- Your installed PyTorch version matches your CUDA driver/runtime.

If the checkpoint download fails, manually place the required `.pth` file in `ckpts/`.

## Citation

This project is based on TIP-IM:

```bibtex
@InProceedings{Yang_2021_ICCV,
    author    = {Yang, Xiao and Dong, Yinpeng and Pang, Tianyu and Su, Hang and Zhu, Jun and Chen, Yuefeng and Xue, Hui},
    title     = {Towards Face Encryption by Generating Adversarial Identity Masks},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2021},
    pages     = {3897-3907}
}
```
