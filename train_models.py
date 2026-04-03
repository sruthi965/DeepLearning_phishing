"""
train_models.py
===============
Trains / prepares all models for DeepPhish:

  URL models  (all use 20 features from dataset_B_05_2020__1_.csv):
    - dnn_model.pt          ← ALREADY EXISTS, skipped
    - autoencoder_model.pt  ← ALREADY EXISTS, skipped
    - tabtransformer_model.pt ← ALREADY EXISTS, skipped
    - url_scaler.pkl        ← generated from dataset

  Email model (trained on SpamAssasin.csv + Ling.csv):
    - email_model.pt        ← trained here
    - email_tfidf.pkl       ← generated here

Run:
    python train_models.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

# ── Path setup ────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))   # .../CODE/BACK END/
DATASET_DIR    = os.path.join(BASE_DIR, '..', 'DATA SETS')
URL_DATA_DIR   = os.path.join(DATASET_DIR, 'URLs_dataset')
EMAIL_DATA_DIR = os.path.join(DATASET_DIR, 'EMAIL_dataset')

# ─────────────────────────────────────────────
# ARCHITECTURES  (must match app.py exactly)
# ─────────────────────────────────────────────
class DNN(nn.Module):
    def __init__(self, input_dim=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, 2)
        )
    def forward(self, x): return self.net(x)

class Autoencoder(nn.Module):
    def __init__(self, input_dim=20, encoding_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(),
            nn.Linear(16, encoding_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 16), nn.ReLU(),
            nn.Linear(16, input_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(encoding_dim, 8), nn.ReLU(),
            nn.Linear(8, 2)
        )
    def forward(self, x):
        return self.classifier(self.encoder(x))

class TabTransformer(nn.Module):
    def __init__(self, input_dim=20, dim=32, depth=2, heads=4, mlp_dim=64):
        super().__init__()
        self.shared_category_embed = nn.Embedding(100, dim)
        self.category_embed = nn.Embedding(input_dim, dim)
        self.norm = nn.LayerNorm(dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=mlp_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.mlp_head = nn.Sequential(
            nn.Linear(dim * input_dim, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        batch = x.shape[0]
        idx   = torch.arange(x.shape[1]).unsqueeze(0).expand(batch, -1)
        embeds = self.category_embed(idx) * x.unsqueeze(-1)
        embeds = self.norm(embeds)
        out    = self.transformer(embeds).reshape(batch, -1)
        return self.mlp_head(out)

# ─────────────────────────────────────────────
# TRAIN LOOP
# ─────────────────────────────────────────────
def train_loop(model, ld_tr, ld_val, epochs=40, lr=1e-3):
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sch  = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    best_acc, best_state = 0.0, None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in ld_tr:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        sch.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in ld_val:
                preds.extend(torch.argmax(model(xb), dim=1).numpy())
                labels.extend(yb.numpy())
        acc = accuracy_score(labels, preds)
        if acc > best_acc:
            best_acc  = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"    Epoch {ep:3d}/{epochs}  val_acc={acc:.4f}  best={best_acc:.4f}")

    model.load_state_dict(best_state)
    return model, best_acc

# ─────────────────────────────────────────────
# STEP 1 — URL SCALER
# ─────────────────────────────────────────────
def prepare_url_scaler():
    print("\n" + "="*60)
    print("STEP 1 — URL SCALER")
    print("="*60)

    URL_FEATURES = [
        'length_url','length_hostname','ip','nb_qm','nb_eq',
        'nb_slash','nb_www','ratio_digits_url','ratio_digits_host',
        'tld_in_subdomain','prefix_suffix','shortest_word_host',
        'longest_word_path','phish_hints','nb_hyperlinks',
        'ratio_intHyperlinks','domain_in_title','domain_age',
        'google_index','page_rank'
    ]

    csv_path = os.path.join(URL_DATA_DIR, 'dataset_B_05_2020 (1).csv')
    if not os.path.exists(csv_path):
        csvs = [f for f in os.listdir(URL_DATA_DIR) if f.endswith('.csv')] if os.path.exists(URL_DATA_DIR) else []
        if csvs:
            csv_path = os.path.join(URL_DATA_DIR, csvs[0])
            print(f"  Using: {csvs[0]}")
        else:
            print(f"⚠️  No CSV found in {URL_DATA_DIR} — skipping scaler")
            return

    df  = pd.read_csv(csv_path).dropna(subset=URL_FEATURES)
    X   = df[URL_FEATURES].values.astype(np.float32)
    sc  = StandardScaler()
    sc.fit(X)
    pickle.dump(sc, open('url_scaler.pkl', 'wb'))
    print("✅ url_scaler.pkl saved")

# ─────────────────────────────────────────────
# STEP 2 — EMAIL MODEL
# ─────────────────────────────────────────────
def train_email_model():
    print("\n" + "="*60)
    print("STEP 2 — EMAIL MODEL")
    print("="*60)

    spam_path = os.path.join(EMAIL_DATA_DIR, 'SpamAssasin.csv')
    ling_path = os.path.join(EMAIL_DATA_DIR, 'Ling.csv')
    enron_path = os.path.join(EMAIL_DATA_DIR, 'Enron.csv')

    frames = []
    for path in [spam_path, ling_path, enron_path]:
        if os.path.exists(path):
            print(f"  Loading: {os.path.basename(path)}")
            frames.append(pd.read_csv(path))
        else:
            print(f"  Skipping (not found): {os.path.basename(path)}")

    if not frames:
        print(f"❌ No email CSV files found in {EMAIL_DATA_DIR}")
        return None

    spam = frames[0]
    ling = frames[1] if len(frames) > 1 else None

    spam['text'] = spam['subject'].fillna('') + ' ' + spam['body'].fillna('')
    frames = [spam[['text', 'label']]]
    if ling is not None:
        ling['text'] = ling['subject'].fillna('') + ' ' + ling['body'].fillna('')
        frames.append(ling[['text', 'label']])

    df = pd.concat(frames, ignore_index=True).dropna()
    df['label'] = df['label'].astype(int)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Emails: {len(df)}  |  phishing={( df['label']==1).sum()}  legit={(df['label']==0).sum()}")

    N = 500
    tfidf = TfidfVectorizer(max_features=N, sublinear_tf=True,
                            strip_accents='unicode', analyzer='word',
                            token_pattern=r'\w{2,}', ngram_range=(1,2),
                            stop_words='english')
    X = tfidf.fit_transform(df['text']).toarray().astype(np.float32)
    y = df['label'].values.astype(np.int64)
    pickle.dump(tfidf, open('email_tfidf.pkl', 'wb'))
    print(f"✅ email_tfidf.pkl saved ({N} features)")

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15,
                                                  random_state=42, stratify=y)
    ld_tr  = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                        batch_size=64, shuffle=True)
    ld_val = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                        batch_size=256)

    model, best_acc = train_loop(DNN(input_dim=N), ld_tr, ld_val, epochs=40)

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in ld_val:
            preds.extend(torch.argmax(model(xb), dim=1).numpy())
            labels.extend(yb.numpy())

    print(f"\n✅ Email Model Accuracy: {best_acc*100:.2f}%")
    print(classification_report(labels, preds, target_names=['Legitimate','Phishing']))
    torch.save(model.state_dict(), 'email_model.pt')
    print("✅ email_model.pt saved")
    return best_acc

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("DeepPhish — Model Setup Script")
    print("="*60)
    print("URL models already trained:")
    for f in ['dnn_model.pt','autoencoder_model.pt','tabtransformer_model.pt']:
        status = "✅ found" if os.path.exists(f) else "❌ missing"
        print(f"  {f:35s} {status}")

    prepare_url_scaler()
    email_acc = train_email_model()

    print("\n" + "="*60)
    print("SETUP COMPLETE — Files ready:")
    for f in ['dnn_model.pt','autoencoder_model.pt','tabtransformer_model.pt',
              'url_scaler.pkl','email_model.pt','email_tfidf.pkl']:
        status = "✅" if os.path.exists(f) else "❌ missing"
        print(f"  {status}  {f}")
    print("="*60)
    print("\nRun:  python app.py")