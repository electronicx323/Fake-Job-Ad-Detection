# Fake Job Advertisement Detection

A machine learning-based application designed to identify potentially fraudulent job advertisements through natural language processing (NLP).

The system compares Logistic Regression with a Multilayer Perceptron (MLP) neural network trained from scratch using PyTorch. Both models use TF-IDF text representation to analyze English-language job titles and descriptions.

## Live Demo

[Launch Fake Job Advertisement Detection](https://fake-job-ad-detection.streamlit.app/)

## Application Features

- Interactive screening of job titles and descriptions.
- Independent predictions from Logistic Regression and MLP.
- Fraud scores and model-specific classification thresholds.
- 15 fictional job advertisements for demonstration.
- Random example selection and automatic input loading.
- Clear button to reset the screening fields and results.
- Warnings when the two models disagree.
- Model performance comparison through tables and charts.

## Dataset and Methodology

### Dataset and Preprocessing

The project uses the Employment Scam Aegean Dataset (EMSCAD), available on [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

- Original dataset: 17,880 advertisements.
- Cleaned dataset: 15,584 advertisements after removing 2,296 duplicate normalized texts.
- Legitimate advertisements: 14,917 (95.72%).
- Fraudulent advertisements: 667 (4.28%).
- Model inputs: job title and job description.

The cleaned dataset was divided using a stratified split:

| Dataset | Advertisements | Fraudulent |
|---|---:|---:|
| Training (70%) | 10,908 | 467 |
| Validation (15%) | 2,338 | 100 |
| Testing (15%) | 2,338 | 100 |

Text was converted into numerical features using TF-IDF with a vocabulary of 10,000 words and two-word phrases. The vectorizer was fitted exclusively on training data to prevent information leakage from the validation and test sets.

### Model Architecture and Training

**Logistic Regression — baseline model**

- Input: 10,000 TF-IDF features.
- Balanced class weights to address class imbalance.
- L2 regularization.

**Multilayer Perceptron (MLP) — neural network**

| Layer | Configuration |
|---|---|
| Input | 10,000 features |
| Hidden layer 1 | 128 neurons, ReLU, dropout 0.3 |
| Hidden layer 2 | 32 neurons, ReLU, dropout 0.2 |
| Output | 1 neuron; sigmoid applied during inference |

The MLP contains 1,284,289 trainable parameters. It was trained using PyTorch, the Adam optimizer and weighted binary cross-entropy loss. Early stopping monitored validation Average Precision, with the best model obtained at epoch 11.

### Evaluation Strategy

Both models were evaluated on the same held-out test set of 2,338 advertisements, including 100 labelled fraudulent advertisements.

Classification thresholds were selected by maximizing fraud-class F1-score on the validation set and were frozen before final testing.

- Logistic Regression threshold: 0.6667.
- MLP threshold: 0.9659.

## Results

| Held-out test metric | Logistic Regression | MLP |
|---|---:|---:|
| Accuracy | 96.75% | **97.39%** |
| Fraud precision | 63.04% | **77.46%** |
| Fraud recall | **58.00%** | 55.00% |
| Fraud F1-score | 60.42% | **64.33%** |
| Average Precision | 64.32% | **69.61%** |
| ROC-AUC | 91.12% | **92.36%** |

The MLP achieved higher scores on five of the six evaluation metrics on this test split. It improved fraud precision by 14.42 percentage points and fraud F1-score by 3.91 percentage points, but achieved slightly lower recall.

### Fraud Detection Outcomes

| Outcome | Logistic Regression | MLP |
|---|---:|---:|
| Legitimate advertisements correctly classified | 2,204 | 2,222 |
| Legitimate advertisements incorrectly flagged | 34 | 16 |
| Fraudulent advertisements missed | 42 | 45 |
| Fraudulent advertisements detected | 58 | 55 |

The MLP reduced false alarms from 34 to 16, a reduction of approximately 53%. However, it missed 45 of the 100 labelled fraudulent advertisements at its selected threshold.

Five misclassified advertisements were examined to identify plausible limitations and explain the precision-recall trade-off. The analysis is available in `results/five_failure_analysis.csv` and the training notebook.

## Limitations

- The models analyze English-language advertisement text only.
- Professional-looking fraudulent advertisements can remain undetected.
- Legitimate advertisements may contain wording associated with fraudulent recruitment.
- Historical training data may not represent current scam tactics.
- Near-duplicate advertisements may remain despite exact normalized-text deduplication.
- Fraud scores are uncalibrated model outputs, not probabilities of fraud.
- Results from a single held-out split do not establish universal superiority or statistical significance.
- The application does not verify employer identity, website authenticity or current scam reports.

This application is a research prototype intended to support preliminary fraud screening, not to replace independent verification or manual review.

## Run the Application Locally

Use Python 3.11 or 3.12. Clone the repository, navigate to the project directory and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The deployed application uses an equivalent NumPy implementation of the trained MLP for efficient CPU inference. It preserves the original learned weights and does not require PyTorch or a GPU to generate predictions.

## Repository Contents

| File or directory | Description |
|---|---|
| `app.py` | Interactive Streamlit application |
| `inference.py` | Text preprocessing and model inference |
| `requirements.txt` | Application dependencies |
| `Fake_job_ad_detection.ipynb` | Complete training, evaluation and failure analysis notebook |
| `models/` | Trained TF-IDF vectorizer, Logistic Regression model, MLP weights and configuration |
| `results/` | Experimental metrics, training history, predictions and five-failure analysis |
| `smoke_test.py` | Basic inference functionality checks |
| `README.md` | Project documentation |

The original CSV dataset is not included in this repository. Original advertisement text is omitted from the public results package. The original PyTorch state dictionary and equivalent NumPy weights are retained in `models/`, together with full-precision classification thresholds.

Only load trusted model files, because joblib deserialization is not safe for untrusted artifacts.

## Reproducing the Experiment

1. Download the original `fake_job_postings.csv` dataset from Kaggle.
2. Open `Fake_job_ad_detection.ipynb` in Google Colab.
3. Select a CPU runtime and run the notebook from the beginning.
4. Upload the original, unedited CSV when prompted.
5. The notebook performs preprocessing, training, validation, final testing and failure analysis, and exports the trained models and results.

Random seeds are fixed to support reproducibility. Exact results may vary with hardware and library versions. The notebook records the library versions used for the experiment.

## Verify Inference

After installing the application dependencies, run:

```bash
python smoke_test.py
```

## Technologies Used

Python · Google Colab · Pandas · NumPy · Scikit-learn · PyTorch · TF-IDF · Streamlit · GitHub
