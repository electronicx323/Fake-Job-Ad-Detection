# Fake Job Advertisement Detection

A machine learning-based application designed to identify potentially fraudulent job advertisements through natural language processing (NLP).

The system compares two classification models: Logistic Regression and a Multilayer Perceptron (MLP) neural network trained from scratch using PyTorch. Both models use TF-IDF text representation to analyze job titles and descriptions.

The application provides interactive fraud screening, model comparison and performance evaluation.

## Run the application

Use Python 3.11 or 3.12. Install dependencies and launch the app from this directory:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, upload these files to a GitHub repository, select `app.py` as the entry point, and select Python 3.12 if available. The deployed app does not require PyTorch or a GPU.

## Dataset and methodology

Dataset: Employment Scam Aegean Dataset (EMSCAD), [Kaggle copy](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction). 17,880 original ads; 15,584 after normalized title-description deduplication. Stratified training/validation/test sizes: 10,908 / 2,338 / 2,338. Only title and description are model inputs. The vocabulary and IDF weights were fitted on training data alone. Both models use class weighting. Logistic regression is the baseline, the MLP has 10,000 inputs, hidden layers of 128 and 32 neurons, ReLU and dropout during training. It uses Adam and weighted binary cross-entropy, with best validation AP at epoch 11. Classification thresholds were selected by validation F1, then frozen for testing.

## Results

| Held-out test metric | Logistic regression | MLP |
|---|---:|---:|
| Accuracy | 96.75% | 97.39% |
| Fraud precision | 63.04% | 77.46% |
| Fraud recall | 58.00% | 55.00% |
| Fraud F1 | 60.42% | 64.33% |
| Average precision | 64.32% | 69.61% |
| ROC-AUC | 91.12% | 92.36% |

The MLP had fewer false alarms (16 vs 34) but missed more fraud (45 vs 42). Its improvement on this single held-out split is not evidence of universal superiority or statistical significance. Scores are not calibrated fraud probabilities. The dataset is historical; near-duplicate ads may remain, and the model does not verify employer identity.

## Repository contents

- `app.py`: interactive Streamlit interface.
- `inference.py`: text preprocessing and inference using the frozen models.
- `models/`: original trained vectorizer, baseline and PyTorch state dictionary, full-precision thresholds, and an equivalent NumPy export of the MLP weights. The deployed inference uses the same learned weights, without dropout, as in PyTorch evaluation mode.
- `results/`: actual experimental results and five-failure analysis, with original ad text omitted from the public package.
- `smoke_test.py`: basic inference checks.

The original CSV is not included. The training notebook should be added from Google Colab before final submission; it records model construction and training. The original PyTorch file is retained for reproducibility. Only load trusted model files, because joblib deserialization is not safe for untrusted artifacts.

## Verify inference

```bash
python smoke_test.py
```
