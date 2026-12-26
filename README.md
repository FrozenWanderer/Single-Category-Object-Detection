# Single-Category Object Detection

Detecting one object category, shoes, in frames from synthetic videos with [YOLOv8](https://github.com/ultralytics/ultralytics). The project trains a YOLOv8n baseline, tries changes to its architecture, and compares them with YOLOv8s.

![A frame before and after drawing its annotated bounding boxes](docs/sample_annotations.png)

*A sample frame and its ground-truth boxes. Only the shoe boxes are used for training.*

## Results

Scores on the validation set (219 images, 419 shoes) after 100 epochs at 640 px on a Tesla T4, taken from the logs in the notebook:

| # | Model | Params | Precision | Recall | mAP50 | mAP50-95 | Inference |
|---|---|---|---|---|---|---|---|
| 1 | YOLOv8n (baseline) | 3.0M | 0.952 | 0.900 | 0.962 | 0.821 | 2.0 ms |
| 2 | YOLOv8n, custom file | 3.0M | 0.952 | 0.900 | 0.962 | 0.821 | 2.3 ms |
| 3 | [BatchNorm in the head](configs/yolov8n-bn-head.yaml) | 4.2M | 0.966 | 0.902 | 0.959 | 0.822 | 2.8 ms |
| 4 | [Wider and deeper, Detect on P4 and P5](configs/yolov8-wide-p4p5.yaml) | 10.4M | 0.941 | 0.922 | 0.960 | 0.845 | 9.2 ms |
| 5 | **YOLOv8s, pretrained on COCO** | 11.1M | **0.974** | **0.952** | **0.977** | **0.929** | 4.5 ms |

YOLOv8s is the most accurate. None of the custom architectures comes close to it.

### Limitations

- **The scores are optimistic.** The notebook splits by frame, so near-identical frames of the same video land in both training and validation. `scripts/prepare_dataset.py` splits by video instead. The models have not been retrained on that split, and its scores will probably be lower.
- **The test set was not scored.** The notebook only runs predictions on one test image.
- **Pretraining differs.** Model 5 starts from COCO weights and models 1 to 4 from scratch, so its lead is not only due to its size.
- **Model 2 is the baseline.** It was meant to add a convolution layer, but the logged architecture and all its metrics are identical to model 1.
- **Models 3 and 4 have unusual Detect inputs.** Model 3 gets no P5 features because the added layers shifted the layer numbers, and model 4 reads P5 twice and skips P3. [`yolov8n-bn-head-fixed.yaml`](configs/yolov8n-bn-head-fixed.yaml) corrects model 3 but has not been trained.

## Data

The dataset, `elg7186_projectdata`, is stored in TensorFlow Datasets format and **is not included in this repository**. You need your own copy to rerun the project. It has three subsets of 30 videos each, with 24 frames of 256 x 256 px per video:

- `fixed_random_rotate`
- `linear_movement_rotate`
- `rotation_rotate`

Of the 2,160 frames, 1,094 contain at least one shoe. Each one is resized to 640 x 640 and lightly blurred (Gaussian, sigma 1) before training.

## Usage

Install the dependencies, ideally in a virtual environment. Training needs a GPU to be practical.

```bash
git clone https://github.com/FrozenWanderer/Single-Category-Object-Detection.git
cd Single-Category-Object-Detection
pip install -r requirements.txt
```

**1. Prepare the dataset.** This writes images, labels and a `data.yaml` to `datasets/shoe`, split 60/20/20 by video:

```bash
python scripts/prepare_dataset.py --data-dir path/to/tensorflow_data
```

Use `--category` for another category, and `--size 0 --blur 0` to keep the original frames. See `--help` for all options.

**2. Train.** `model` can be a stock model or a file from `configs/`:

```bash
yolo detect train data=datasets/shoe/data.yaml model=yolov8s.pt epochs=100 imgsz=640
yolo detect train data=datasets/shoe/data.yaml model=configs/yolov8n-bn-head-fixed.yaml epochs=100 imgsz=640
```

**3. Evaluate on the test set and predict.** Use the weights path that training prints:

```bash
yolo detect val data=datasets/shoe/data.yaml model=path/to/best.pt split=test
yolo detect predict model=path/to/best.pt source=path/to/image.png
```

Run the tests with `pytest`.

## Repository layout

| Path | Contents |
|---|---|
| `Single Category.ipynb` | The original Colab experiments with their outputs. It uses hard-coded Colab and Google Drive paths. |
| `scripts/prepare_dataset.py` | Exports one category as a YOLO dataset, split by video |
| `configs/` | Model definitions for experiments 3 and 4, rebuilt from the notebook logs, and a corrected version of 3 |
| `tests/` | Tests for the data preparation and model definitions |
