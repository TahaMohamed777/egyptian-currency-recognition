# Egyptian Currency Recognition for Visually Impaired People

A beginner-friendly deep learning final project that recognizes six denominations of Egyptian banknotes from an image and provides accessible visual and spoken feedback. CurrencyVision uses an emerald and mint scanner interface with English and Arabic display and voice settings. The model learns from Egyptian banknote photos, including front and back views and explicitly labelled new 10 and 20 EGP polymer notes.

This is an educational image classifier. It identifies the likely denomination of one banknote and cannot verify authenticity or detect counterfeit money. Unfamiliar photos can result in incorrect high-confidence predictions.

## Dataset sources

| Source | Download | Used in project |
|---|---|---|
| Roboflow Egyptian Currency, version 2 (footballdetection), CC BY 4.0 | [Dataset page and YOLOv8 download](https://universe.roboflow.com/footballdetection-3guhh/egyptian-currency-psnkr-ijone/dataset/2) | 5,170 original images; six denominations. Includes front and back filenames. |
| Samuel Ayman, Egyptian New currency with coins | [Dataset page](https://www.kaggle.com/datasets/samuelayman/egyptian-new-currency-with-coins) · [ZIP download](https://www.kaggle.com/api/v1/datasets/download/samuelayman/egyptian-new-currency-with-coins) | All six target denominations, including 300 images in each of the `10 new` and `20 new` folders before cleaning. |

Credit the original dataset creators when sharing results. The Roboflow archive was already in the course project folder. The notebook selects its six-class `New folder (2)` export and excludes empty/invalid labels, mixed-note images, corrupt photographs, conflicting source labels, notes that are too small and duplicates. Inspection showed many images containing small banknote overlays on unrelated backgrounds. The notebook uses the annotated banknote region with a small margin to prepare close-up images and includes real close-up photos from the Kaggle source. It pools original source splits, checks filename provenance, SHA-256 and near-duplicate difference hashes computed on banknotes, then performs group-safe stratified 70/15/15 splitting. The two explicitly new-note classes are stratified separately. There are no physical-banknote or capture-session IDs, so unrecognized correlated images could still affect the evaluation.

The new 10- and 20-pound polymer designs are important because paper notes also circulate. See the [Central Bank of Egypt's announcement](https://www.cbe.org.eg/en/news-publications/news/2023/06/20/07/54/the-central-bank-of-egypt-issues-the-new-20-pound-polymer-banknote). Coverage is limited to designs and capture conditions represented by the available data.

## Repository structure

```text
egyptian-currency-recognition/
├── Egyptian_Currency_Recognition.ipynb
├── app.py
├── currencyvision.css               # responsive emerald visual design
├── currencyvision_*.png             # logo and illustrations from the supplied design
├── camera_recognition.py            # banknote localization for wider camera frames
├── camera_evaluation.py             # optional reproducible simulated-camera evaluation
├── class_labels.json
├── best_model.keras                 # produced after training
├── requirements.txt
├── README.md
├── Project_Walkthrough.mp4           # narrated presentation of the completed project
├── .gitignore
├── .streamlit/
│   └── config.toml
├── audio/                           # English and Arabic spoken phrases
├── dataset/                         # local-only downloaded data
│   └── egyptian_new_currency/
└── results/
    ├── dataset_audit.json
    ├── experiments.csv
    ├── model_comparison.csv
    ├── histories.json
    ├── learning_curves.png
    ├── validation_confusion_matrices.png
    ├── test_confusion_matrix.png
    ├── test_metrics.json
    └── test_classification_report.csv
```

The JSON label order is the model output order. Preprocessing is included in the Keras model itself. The notebook's results directory also contains local split manifests and intermediate experiment models, which are excluded from Git.

## Train in Google Colab

1. Upload `Egyptian_Currency_Recognition.ipynb` to Colab and select a GPU runtime.
2. Extract the Roboflow YOLOv8 ZIP to `/content/dataset/egyptian_currency` and the Kaggle ZIP to `/content/dataset/egyptian_new_currency` (or set the two paths in the setup cell).
3. Run the notebook cells in order. MobileNetV2 downloads pretrained ImageNet weights on first use. Colab already includes most required Python packages. If PyYAML or another dependency is missing, install it with `%pip install pyyaml`.
4. The notebook generates six exploratory visualizations, fits five configurations across ANN, CNN and MobileNetV2, compares validation accuracy and macro metrics, and evaluates the winning configuration on the held-out test images.
5. Download the exported `best_model.keras`, `class_labels.json` and `results/` metrics and plots.

## Run locally

Use Python 3.11. Open a terminal in the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. If training is needed, open the notebook in Jupyter or Colab first. It automatically recognizes the existing sibling `dataset/New folder (2)` folder in the original course project. Alternatively set the `CURRENCY_DATASET` and `CURRENCY_NEW_DATASET` environment variables to the extracted datasets.

The app has labelled upload and camera controls, keyboard-accessible native Streamlit widgets, a large recognition button, high contrast, and a visible prediction with confidence. Frame one banknote to fill most of the image. Choose English or Arabic to play an announcement. If the score is below 80%, the application requests a new image. A high classifier score is still capable of being incorrect. The held-out evaluation uses close-up note photos and annotated crops, so performance on distant banknotes, unknown items and other real-world scenes is unverified.

### Camera recognition update

Webcam and upload modes use the original full-frame classifier by default, preserving the behavior for a clear, close-up banknote. When a note is small in a wider scene, the user can enable **Automatic banknote crop**. The optional method looks for the rectangular banknote, crops it, straightens its perspective and checks rotated and mirrored views. If the outline cannot be found, the app compares the full image and a central crop and accepts a prediction only when they agree with at least 97% confidence. Detected note predictions require at least 80% confidence and a clear margin over competing denominations. The optional crop may select an incorrect rectangular region in an unfamiliar setting. Disable it when the original full-frame prediction works better.

During an additional simulated camera evaluation, 48 held-out close-up images were placed on wider contrasting backgrounds with varying sizes, lighting, tilt and mirroring. Direct full-frame recognition correctly classified 15/48 (31.25%). The updated camera preprocessing correctly classified 39/48 (81.25%) before rejection, and 36 of the 39 accepted predictions were correct (92.31% conditional accuracy). These are synthetic camera-style tests, not physical webcam captures. The original notebook metrics and selected model are unchanged. Reproduce the evaluation with `python camera_evaluation.py test` after preparing the datasets and split manifests in the notebook. Individual results are in `results/camera_test_results.csv`.

## Model comparison

The notebook writes the actual experiment scores to `results/experiments.csv`, the best configuration per architecture to `results/model_comparison.csv`, and the held-out results to `results/test_metrics.json`. The best model is selected by validation macro F1, with validation accuracy as a tie-breaker. The project records test accuracy, precision, recall, F1, class-specific metrics, and the confidence policy's coverage and accepted-image accuracy. It also reports the performance on explicitly labelled new-note test photos.

### Verified run

TensorFlow 2.16.2 with Keras 3.3.3 on CPU completed every notebook code cell. The six classes retained 1,610 images after grouping and cleaning (188–426 per denomination). There were 1,127 training, 241 validation and 242 test images. Difference hashes identified many repeated overlays; 5,614 redundant images and four conflicting-group images were removed.

| Architecture (best configuration) | Validation accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| ANN | 42.32% | 47.89% | 39.87% | 35.60% |
| CNN | 65.56% | 65.79% | 62.38% | 61.63% |
| MobileNetV2 | **86.72%** | **86.01%** | **87.31%** | **86.18%** |

MobileNetV2 with a 0.003 learning rate, batch size 64 and 0.40 dropout was selected. On 242 held-out images it obtained **80.99% accuracy, 81.26% macro precision, 84.03% macro recall and 81.11% macro F1**. Its accuracy on the 55 explicitly new-polymer photos was 96.36%. With the fixed 80% confidence threshold it accepted 146 test images (60.33% coverage), and 142 of those were correct (97.26%). The remaining images were rejected, so conditional accuracy is not overall accuracy. The test set includes many photos from a close-up source and a smaller number of annotated synthetic crops; these results cannot establish performance across all real-world scenes.

Locally tested upload of a held-out 200 EGP image produced a 99.8% confidence prediction, with English and Arabic audio controls playing the corresponding voice phrases. A second held-out image scored 34.3% and correctly triggered the retry message and its voice announcement. The camera widget displayed its access prompt; capture requires a camera permission and actual banknote. A full screen-reader audit and physical camera test remain to be completed.

## Deploy using Streamlit Community Cloud

1. Create a GitHub repository named `egyptian-currency-recognition`. Add the project files, including the actual `best_model.keras` and `class_labels.json`. Keep dataset archives and intermediate models out of Git.
2. Log in to [Streamlit Community Cloud](https://share.streamlit.io/) with the intended GitHub account, select **Create app**, choose the repository and branch, set the entry point to `app.py`, and select Python 3.11 under advanced settings.
3. Deploy and wait for dependencies and the model to load. Open the assigned `https://...streamlit.app` URL over HTTPS, allow camera access and test both input methods, both voice languages and the low-confidence behavior. Update this README with the URL after confirming the deployment works.

Public deployment requires a GitHub account and Streamlit account with repository access. The app uses local model inference and static voice assets where available. Browser speech synthesis is a fallback when the recorded files are unavailable.

## Epsilon AI final project submission

This repository follows the Deep Learning Final Project criteria: problem definition, dataset documentation, preprocessing, EDA, model comparison and experiments, final test evaluation, and a web app. Submit the completed notebook, `app.py`, dataset links, saved preprocessing/model and labels, and a working deployment URL. `Project_Walkthrough.mp4` provides a narrated presentation of the actual completed project. The provided course reference is the [Epsilon AI Egypt website](https://epsilonaiglobal.com/eg/en/). The instructor's specific main GitHub repository URL was unavailable and can be added when provided.

### Suggested video walkthrough

1. Explain how currency recognition can assist users with visual impairments and define the six output classes.
2. Show both dataset sources, cleaning counts, the six EDA charts and split distribution.
3. Explain the layers in the ANN, CNN and MobileNetV2, and the experiment settings.
4. Show the actual validation comparison, best-model choice, test confusion matrix and limitations.
5. Demonstrate the deployed app on one clear banknote and a low-confidence photo using upload or camera, then play Arabic and English announcements.

## Deployment status

**Live application:** [egyptian-currency-recognition-taha.streamlit.app](https://egyptian-currency-recognition-taha.streamlit.app/)

**GitHub:** [TahaMohamed777/egyptian-currency-recognition](https://github.com/TahaMohamed777/egyptian-currency-recognition)

The deployed app loaded successfully using Python 3.11. A hosted upload of the 200 EGP test photo produced 99.8% confidence, English and Arabic voice controls, and the Arabic audio player's playback state was confirmed. The uncertain test photo scored 34.3% and displayed the Arabic retry instruction. Local camera widget access was verified. A physical photo capture and a full screen-reader accessibility audit still require testing with the intended user device.
