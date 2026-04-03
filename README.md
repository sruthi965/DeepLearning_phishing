# DeepPhish — Deep Learning-Based Phishing Detection through Optimized Feature Subsets

A Flask web application that detects phishing URLs and emails using an ensemble of deep learning models. Users can register, log in, and submit URLs or email content for real-time threat classification with confidence scores.

---

## Features

- **URL Phishing Detection** — Classifies URLs as Legitimate or Phishing using 20 handcrafted structural features
- **Email Phishing Detection** — Classifies email content using TF-IDF vectorization and a DNN classifier
- **Ensemble Prediction** — Averages probability outputs from all loaded URL models for higher accuracy
- **Scan History** — Stores all predictions per user in a local SQLite database
- **User Authentication** — Register/login with hashed passwords via Werkzeug
- **Model Leaderboard** — View accuracy rankings for all deployed models

---

## Models

| Model | Type | Input | Notes |
|---|---|---|---|
| **DNN** | Deep Neural Network | 20 URL features | Primary URL classifier |
| **Autoencoder** | Encoder + Classifier | 20 URL features | Anomaly-aware classification |
| **TabTransformer** | Attention-based Transformer | 20 URL features | Loaded via `tabtransformer_fix.py` |
| **Email DNN** | Deep Neural Network | TF-IDF (500 features) | Email phishing classifier |

All URL models are loaded at startup. The ensemble mode averages softmax probabilities across DNN, Autoencoder, and TabTransformer.

---

## Project Structure

```
PROJECT ROOT/
│
├── BACK END/
│   ├── app.py                  # Flask application (routes, inference, auth)
│   ├── tabtransformer_fix.py   # Fixed TabTransformer architecture & loader
│   ├── train_models.py         # Script to train the email model and generate scalers
│   ├── users.db                # SQLite database (auto-created)
│   ├── dnn_model.pt            # Trained DNN weights
│   ├── autoencoder_model.pt    # Trained Autoencoder weights
│   ├── tabtransformer_model.pt # Trained TabTransformer weights
│   ├── email_model.pt          # Trained Email DNN weights
│   ├── url_scaler.pkl          # StandardScaler for URL features
│   ├── email_tfidf.pkl         # TF-IDF vectorizer for email content
│   └── Requriments.txt         # Python dependencies
│
└── FRONT END/
    └── templates/
        ├── index.html          # Landing page
        ├── about.html          # Project overview
        ├── login.html          # Login page
        ├── register.html       # Registration page
        ├── home.html           # Post-login dashboard
        ├── model.html          # Model leaderboard
        └── prediction.html     # Prediction interface
```

---

## Requirements

- Python 3.9+
- The packages listed in `Requriments.txt`:

```
Flask==3.1.0
Werkzeug==3.1.3
torch==2.6.0
torchvision==0.21.0
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.6.0
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/deepphish.git
cd deepphish
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r "BACK END/Requriments.txt"
```

### 4. Place model files in the BACK END directory

Ensure the following files exist in `BACK END/`:

```
dnn_model.pt
autoencoder_model.pt
tabtransformer_model.pt
email_model.pt
url_scaler.pkl
email_tfidf.pkl
```

> If `email_model.pt` and `email_tfidf.pkl` are missing, run `train_models.py` (see below).

### 5. Run the application

```bash
cd "BACK END"
python app.py
```

The app will start at `http://127.0.0.1:5000`.

---

## Training Models

The URL models (`dnn_model.pt`, `autoencoder_model.pt`, `tabtransformer_model.pt`) are pre-trained and included. To generate the URL scaler and train the email model from scratch:

```bash
cd "BACK END"
python train_models.py
```

This script expects the following CSV datasets in a `DATA SETS/` directory alongside `BACK END/`:

```
DATA SETS/
├── URLs_dataset/
│   └── dataset_B_05_2020 (1).csv    # URL features dataset
└── EMAIL_dataset/
    ├── SpamAssasin.csv               # Required
    ├── Ling.csv                      # Optional
    └── Enron.csv                     # Optional
```

---

## URL Features Extracted

The app extracts 20 features from every submitted URL without making any external requests:

| Feature | Description |
|---|---|
| `length_url` | Total URL character length |
| `length_hostname` | Hostname character length |
| `ip` | 1 if hostname is a raw IP address |
| `nb_qm` | Number of `?` characters |
| `nb_eq` | Number of `=` characters |
| `nb_slash` | Number of `/` characters |
| `nb_www` | Count of `www` occurrences |
| `ratio_digits_url` | Fraction of digits in the URL |
| `ratio_digits_host` | Fraction of digits in the hostname |
| `tld_in_subdomain` | TLD present in subdomain |
| `prefix_suffix` | Hyphen present in hostname |
| `shortest_word_host` | Length of shortest word in hostname |
| `longest_word_path` | Length of longest word in path |
| `phish_hints` | Count of phishing-related keywords |
| `nb_hyperlinks` | Estimated hyperlink count |
| `ratio_intHyperlinks` | Ratio of internal hyperlinks |
| `domain_in_title` | Domain found in page title |
| `domain_age` | Estimated domain age (days) |
| `google_index` | 1 if domain is a known legitimate site |
| `page_rank` | Estimated page rank score |

---

## Routes

| Route | Method | Description | Auth Required |
|---|---|---|---|
| `/` | GET | Landing page | No |
| `/about` | GET | Project overview | No |
| `/register` | GET, POST | User registration | No |
| `/login` | GET, POST | User login | No |
| `/logout` | GET | Log out current user | Yes |
| `/home` | GET | User dashboard | Yes |
| `/model` | GET | Model leaderboard | Yes |
| `/prediction` | GET, POST | URL / email prediction | Yes |
| `/history` | GET | Full scan history | Yes |
| `/clear-email-history` | GET | Clear email scan history | Yes |

---

## TabTransformer Fix

The pre-trained `tabtransformer_model.pt` was saved with a custom architecture that does not match the standard PyTorch `TransformerEncoder`. The `tabtransformer_fix.py` module provides `TabTransformerFixed` — a drop-in replacement that exactly matches the saved weight layout, including:

- `transformer.layers.*` key prefix via a `_TransformerEncoder` wrapper
- Correct gate parameter shapes (`static_alpha`, `static_beta`, `dynamic_alpha_fn`, etc.)
- Stream-split gating in the FeedForward block

Import and usage in `app.py`:

```python
from tabtransformer_fix import TabTransformerFixed as TabTransformer
from tabtransformer_fix import load_tabtransformer, predict as tab_predict
```

To smoke-test the fix independently:

```bash
python tabtransformer_fix.py tabtransformer_model.pt
```

---

## Acknowledgements

- URL dataset: [dataset_B_05_2020] — phishing URL feature dataset
- Email datasets: SpamAssassin Public Corpus, Ling Spam, Enron Spam
- Model architecture inspired by [TabTransformer (Huang et al., 2020)](https://arxiv.org/abs/2012.06678)
