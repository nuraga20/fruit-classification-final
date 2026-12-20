# Fruit5 | Fruit classification under domain shift

**Nurbergen Agadil** · DSSC5113 Deep Learning · Individual project, Option A

How much performance does a fruit classifier lose when it moves from studio images to phone photos? Can its confidence tell us when to withhold a prediction?

ResNet-18 scored **0.9960 macro-F1 on validation images and 0.1744 on phone photos**. In one run, it classified 46 of 50 oranges as bananas. This project compares a CNN trained from scratch with a fine-tuned ResNet-18 and examines why both struggled on ordinary photographs.

[Run a prediction](#run-a-prediction) · [Main results](#main-results) · [Reproduce the experiment](#reproduce-the-experiment) · [Check a reported score](#check-a-reported-score)

## Run a prediction

1. Open `03_inference_demo.ipynb` in [Google Colab](https://colab.research.google.com/). A CPU runtime is sufficient for a single photo.
2. Choose a checkpoint under `MODEL`. The default is `resnet18_42`. Choose `all` to see six individual predictions.
3. Run the single cell. It retrieves the [checkpoint archive from Google Drive](https://drive.google.com/file/d/13RvX6k5VHkTCn-OWk9lzWSuffb3jA6Tt/view?usp=sharing). If access fails, sign in with an authorized account or set `WEIGHTS_SOURCE` to a local ZIP or directory in Colab.
4. Upload a JPG, PNG, HEIC or HEIF photo. The notebook displays the model input, top class, confidence and scores for all five classes.

With `calibration.json`, the demo applies the saved temperature and confidence threshold for each run. **Abstain** means the model would withhold its prediction. Without calibration settings, the demo shows raw probabilities and no threshold. The demo preserves the original background. It does not segment fruit.

## Main results

The hypothesis was that ImageNet pretraining would improve macro-F1 on phone photos. Macro-F1 gives each class equal weight. Scores below are means and sample standard deviations across seeds 17, 42 and 83. Accuracy is the mean across seeds.

| Model | Validation macro-F1 | Phone macro-F1 | Phone accuracy | Drop in macro-F1 [95% CI] |
|---|---:|---:|---:|---:|
| Scratch CNN | 0.8979 ± 0.0511 | 0.1387 ± 0.0075 | 20.27% | 0.7591 [0.7290, 0.7889] |
| ResNet-18 | 0.9960 ± 0.0004 | 0.1744 ± 0.0198 | 27.60% | 0.8216 [0.7908, 0.8537] |

**The estimated ResNet-18 advantage on phones was +0.0356 macro-F1** (paired 95% CI −0.0036 to +0.0746). The interval includes zero, so these photos do not establish a clear advantage. The models also differ in architecture and learning rate, which limits what we can attribute to pretraining alone.

For each of 2,000 bootstrap draws, both models and all seeds used the same resampled phone indices. Scores were averaged across seeds before computing the difference. For each model’s domain drop, validation and phone photos were resampled independently. Intervals use the 2.5th and 97.5th percentiles. Differences use unrounded scores.

## Data and labels

Training and validation images came from [Fruits-360, 100×100 collection](https://github.com/fruits-360/fruits-360-100x100/tree/4a3e02797b3c954df5e694d521017fb6d0191152) by Horea Mureșan and Mihai Oltean, distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The phone photographs form a separate test set.

| Class in checkpoint order | Training | Validation | Phone test |
|---|---:|---:|---:|
| apple | 1,500 | 500 | 50 |
| banana | 1,500 | 500 | 50 |
| orange | 1,500 | 500 | 50 |
| mandarin | 490 | 166 | 50 |
| pear | 1,500 | 500 | 50 |
| **Total** | **6,490** | **2,166** | **250** |

The training notebook maps fruit varieties to their parent classes and removes exact pixel duplicates. It separates source folders where possible. Mandarins came from one folder and used the original source split. Similar views may remain across that split. Repeated views of the same physical fruit on phones may also make photo-level confidence intervals too narrow.

### Labeling and review

Each photo has one label for the main fruit. Hands, books and other background objects do not change that label. The parent folder supplies the ground truth. For example, a round pear remains `pear`, and a mandarin held in a hand remains `mandarin` even if the classifier predicts `banana`.

For ambiguous citrus images, check the original fruit identity or capture sequence before assigning a label. Flag unresolved cases for review. Never infer ground truth from the prediction. The loader checks filename uniqueness and agreement with `fruit_labels.csv` when present. Keep the evaluated originals unchanged.

## Training protocol

| Setting | Scratch CNN | ResNet-18 |
|---|---|---|
| Initialization | Random | ImageNet weights |
| Architecture | Four 3×3 convolution blocks, 32/64/128/192 channels | All residual layers fine-tuned |
| Classifier | Global average pooling, dropout 0.3, five outputs | New five-output linear layer |
| Learning rate | 0.001 | 0.0001 |

Both models use unweighted cross-entropy, AdamW, weight decay 0.0001 and batches of 32. Training runs for up to 15 epochs with early stopping after four epochs without improvement. Each run retains the checkpoint with the highest validation macro-F1.

The input pipeline fits the RGB image into a white 100×100 square while preserving aspect ratio, resizes it to 224×224 and applies ImageNet normalization. Only training uses random horizontal flips, rotations up to 20° and color jitter.

## Confidence and abstention

Each run fits a positive temperature on validation logits by minimizing negative log-likelihood. Temperature scaling changes confidence while preserving the top class. Expected calibration error (ECE) uses ten equal-width confidence bins. Lower values indicate closer agreement between confidence and observed accuracy.

| Model | Validation ECE, raw → scaled | Phone ECE, raw → scaled | Phone coverage | Accuracy on accepted photos |
|---|---:|---:|---:|---:|
| Scratch CNN | 0.0503 → 0.0380 | 0.6110 → 0.6315 | 62.67% | 20.31% |
| ResNet-18 | 0.0105 → 0.0026 | 0.4810 → 0.6106 | 97.73% | 27.98% |

The validation rule maximized coverage at 95% accuracy or higher while retaining at least half the images. If no threshold qualified, it chose the best accuracy at 50% coverage or higher. CNN seed 83 used this fallback.

**Calibration improved on validation and worsened on phones.** ResNet-18 accepted almost every phone image, including many errors. At seed 42 it predicted banana for 182 of 250 photos, including 47 of 50 mandarins. The validation threshold offered little protection under this shift.

## Exploratory experiment with white backgrounds

After inspecting the errors, the same six checkpoints were evaluated on cropped, white-background copies of the same 250 photographs. No retraining was involved.

| Model | Edited macro-F1 | Edited accuracy | Paired macro-F1 gain [95% CI] |
|---|---:|---:|---:|
| Scratch CNN | 0.4960 ± 0.0282 | 56.4% | +0.3572 [0.3088, 0.4021] |
| ResNet-18 | 0.6788 ± 0.0246 | 74.8% | +0.5045 [0.4634, 0.5428] |

ResNet-18 correctly classified all edited apples and bananas in each run. Its mandarin counts were **0, 1 and 0 out of 50**. The overall improvement hides this persistent failure.

The masks used class information and manual corrections. Cropping also changed the apparent size of the fruit. These results cannot isolate the effect of background removal or estimate performance on independent new photos. A follow-up could hold framing fixed and apply a label-blind segmentation method to new fruit.

## Reproduce the experiment

The recorded training run used Google Colab, a Tesla T4 and PyTorch `2.14.1+cu130`. The run identifier is `fbb5e74ad02e`. The notebooks use Google Drive for persistent storage.

| Notebook | Purpose |
|---|---|
| `01_training_evaluation.ipynb` (originally `Fruit5_Fast (2).ipynb`) | Prepare data, train six models, fit calibration, score original photos and bootstrap comparisons |
| `02_white_background.ipynb` (originally `Fruit5_White_Eval_v2 (1).ipynb`) | Evaluate frozen checkpoints on edited photos and compare matched predictions |
| `03_inference_demo.ipynb` | Predict a new photo in one cell |

1. Open the training notebook in a fresh Colab GPU runtime. Mount Drive and use a separate output directory for a new experiment to avoid reusing cached checkpoints. To match the source revision, put `4a3e02797b3c954df5e694d521017fb6d0191152` in `100x100_commit.txt` under the configured base directory before downloading the data.
2. Set `DRIVE_URL` to the labeled phone ZIP. Use one folder per class and unique filenames. Run the cells in order. Enter `TEST` only after the labels, checkpoints, temperatures and thresholds are fixed.
3. Review the twelve high-confidence errors and enter the requested cause codes to export the grouped gallery. The recorded run exported the initial gallery only.
4. The training notebook writes `Fruit5_results_<run_id>.zip` under `MyDrive/Fruit5_CE/`. Keep the configuration, manifest, training logs, checkpoints, calibration settings, per-image predictions and bootstrap results together.
5. In the white-background notebook, set `WHITE_URL` to the edited ZIP and `WEIGHTS_SOURCE` to the **full original results archive**. Keep `ALLOW_PARTIAL=False`. Matched comparisons require original phone predictions or the phone index and logits. The notebook exports its results under `MyDrive/Fruit5_White/`.

## Check a reported score

Extract the original results ZIP and run this snippet in the directory containing the prediction CSVs. It recomputes the two phone macro-F1 means and their difference without loading weights.

```python
import pandas as pd
from sklearn.metrics import f1_score

classes = ["apple", "banana", "orange", "mandarin", "pear"]
means = {}
reference = None
for model in ["cnn", "resnet18"]:
    scores = []
    for seed in [17, 42, 83]:
        df = pd.read_csv(f"{model}_{seed}_phone_predictions.csv").sort_values("path")
        truth = df.set_index("path")["fruit"]
        assert len(df) == 250 and truth.index.is_unique
        assert truth.value_counts().to_dict() == dict.fromkeys(classes, 50)
        assert df["pred"].isin(classes).all()
        if reference is None:
            reference = truth
        pd.testing.assert_series_equal(truth, reference)
        scores.append(f1_score(df["fruit"], df["pred"], labels=classes,
                               average="macro", zero_division=0))
    means[model] = sum(scores) / len(scores)
    print(model, round(means[model], 4))
print("ResNet-18 minus CNN", round(means["resnet18"] - means["cnn"], 4))
```

Expected rounded values are `0.1387`, `0.1744` and `0.0356`. See `bootstrap.csv` for the confidence intervals.

## AI assistance

with ChatGPT assistance))

