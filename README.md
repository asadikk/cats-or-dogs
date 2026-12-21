# Cats vs. Dogs

An image classifier that tells cats from dogs, built with TensorFlow/Keras. It compares a small CNN trained from scratch with transfer learning from MobileNetV2.

## Results

Scored on 2,500 labelled images that were not used for training or tuning:

| Model | Accuracy | Wrong | Epochs |
|---|---|---|---|
| Baseline CNN, from scratch | 79.1% | 522 | 15 |
| **MobileNetV2, transfer learning** | **99.0%** | **25** | 5 |

![Confusion matrices for both models](docs/confusion_matrices.png)

The baseline was still improving, unevenly, when it reached its 15-epoch cap, so longer training would probably raise its score.

MobileNetV2's most confident mistakes (the title shows the true label):

![Images MobileNetV2 misclassified](docs/mistakes.png)

## Setup

Developed with Python 3.12 on an Apple M4 (CPU only).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset and trained models are not in git. Arrange the images like this:

```
cats_and_dogs_datasets/
├── training/      cats/ and dogs/, 10,000 images each
├── validation/    cats/ and dogs/, 2,500 images each
└── test/          mixed/, 100 unlabelled images
```

## Train

```bash
jupyter lab experiment.ipynb
```

Choose the `.venv` kernel and run all cells. A full run took about 2 h 40 min on the M4. If `my_models/` already holds trained models, the notebook loads them instead; set `RETRAIN = True` in the first code cell to train again.

The MobileNetV2 weights (9 MB) are downloaded the first time. If that fails with `CERTIFICATE_VERIFY_FAILED` on a Mac with Python from python.org, run `/Applications/Python 3.12/Install Certificates.command` once.

## Predict

Train first, or have `my_models/mobilenetv2.keras` in place.

```bash
python predict.py photo.jpg
python predict.py cats_and_dogs_datasets/test --csv predictions.csv
python predict.py photo.jpg --model my_models/baseline_model1.keras
```

```
photo.jpg: dog (94.0%)
```

The model always answers cat or dog, even for a picture of neither. The confidence is the model's raw score, not a calibrated probability.

## How it works

- **Data:** images are resized to 224×224. The validation folder is split in half with a fixed seed: one half guides training, the other is held out for the scores above.
- **Baseline:** three convolution and pooling blocks (32, 64, 128 filters), global average pooling and a sigmoid output.
- **MobileNetV2:** pretrained on ImageNet and kept frozen. Only a new output layer is trained, with random flips and small rotations.
- **Training:** Adam (learning rate 0.001) and binary cross-entropy, keeping the weights from the epoch with the lowest validation loss.

## Limitations

- Two images appear in both the training and validation folders (`dog.3082`/`dog.2027` and `cat.12408`/`cat.2339`). The effect on the scores is at most 0.08 percentage points.
- ImageNet includes many cat and dog breeds, which gives MobileNetV2 a head start on this task.

## Files

| Path | Contents |
|---|---|
| `experiment.ipynb` | Training, evaluation and charts |
| `predict.py` | Command-line classifier |
| `my_models/` | Trained models (not in git) |
| `my_models_history/` | Loss and accuracy for each epoch |
| `docs/` | Images used in this README |

## License

The code is released under the [MIT License](LICENSE). It does not cover the dataset or the sample photos shown in the notebook and `docs/`.
