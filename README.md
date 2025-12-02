# Trash Classification for Recycling with CNN

This project trains a transfer-learning CNN (MobileNetV2) to classify trash categories and outputs training graphs, confusion matrix, classification report, and ROC curves.

## Setup
1. Install Python 3.9+
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Layout
```
DATASET_ROOT/
  train/
    class_1/
    class_2/
    ...
  val/           # optional; otherwise split from train
    class_1/
    class_2/
  test/          # optional; if absent, validation is used for reports
    class_1/
    class_2/
```

## Run
1. Open `trash_classification_cnn.ipynb`.
2. Set `data_root` to your `DATASET_ROOT` path.
3. Run all cells. Outputs are saved under `runs/<timestamp>/`:
   - `checkpoints/best.keras` best model by val accuracy
   - `models/final_model.keras` fine-tuned model
   - `logs/` for TensorBoard

## TensorBoard
```bash
python -m tensorboard.main --logdir runs
```

## Inference
Use the helper in the notebook:
```python
pred_class, conf, scores = predict_image(r'C:\\path\\to\\image.jpg')
print(pred_class, conf)
```
