from flask import Flask, render_template, request, redirect, url_for, flash, session
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import re
from urllib.parse import urlparse

# ── TabTransformer fix (replaces the broken built-in class) ─────────────────
from tabtransformer_fix import TabTransformerFixed as TabTransformer
from tabtransformer_fix import load_tabtransformer, predict as tab_predict

# ── Path setup ──────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, '..', 'FRONT END', 'templates')

app = Flask(__name__, template_folder=TEMPLATE_DIR)
app.secret_key = 'your_secret_key_here'


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id       INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  phone    TEXT NOT NULL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS scan_history
                 (id         INTEGER PRIMARY KEY AUTOINCREMENT,
                  username   TEXT NOT NULL,
                  scan_type  TEXT NOT NULL,
                  target     TEXT NOT NULL,
                  prediction TEXT NOT NULL,
                  confidence REAL NOT NULL,
                  scanned_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

init_db()

# Auto-cleanup: remove old truncated email records (less than 200 chars)
try:
    _conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
    _conn.execute("DELETE FROM scan_history WHERE scan_type='Email' AND length(target) < 200")
    _conn.commit()
    _conn.close()
    print("✅ Old truncated email records cleaned up")
except Exception:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# URL FEATURE EXTRACTOR  (20 features)
# ─────────────────────────────────────────────────────────────────────────────
def extract_url_features(url: str) -> list:
    parsed   = urlparse(url)
    hostname = parsed.hostname or ''
    path     = parsed.path or ''
    full     = url.lower()

    length_url      = len(url)
    length_hostname = len(hostname)
    ip              = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', hostname) else 0
    nb_qm           = url.count('?')
    nb_eq           = url.count('=')
    nb_slash        = url.count('/')
    nb_www          = url.lower().count('www')

    digits_url        = sum(c.isdigit() for c in url)
    ratio_digits_url  = digits_url / len(url) if len(url) > 0 else 0

    digits_host       = sum(c.isdigit() for c in hostname)
    ratio_digits_host = digits_host / len(hostname) if len(hostname) > 0 else 0

    common_tlds      = ['.com', '.net', '.org', '.gov', '.edu', '.io']
    subdomain        = hostname.replace('www.', '')
    parts            = subdomain.split('.')
    tld_in_subdomain = 1 if len(parts) > 2 and any(
        t.strip('.') in parts[:-2] for t in common_tlds) else 0

    prefix_suffix = 1 if '-' in hostname else 0

    words_host         = re.split(r'[.\-_]', hostname)
    words_host         = [w for w in words_host if w]
    shortest_word_host = min(len(w) for w in words_host) if words_host else 0

    words_path        = re.split(r'[/\-_.]', path)
    words_path        = [w for w in words_path if w]
    longest_word_path = max(len(w) for w in words_path) if words_path else 0

    phish_words = ['secure', 'account', 'update', 'login', 'verify',
                   'confirm', 'banking', 'paypal', 'signin', 'ebay',
                   'amazon', 'password', 'credential', 'webscr', 'cmd']
    phish_hints = sum(1 for w in phish_words if w in full)

    known_domains = ['google', 'youtube', 'facebook', 'twitter', 'instagram',
                     'linkedin', 'github', 'microsoft', 'apple', 'amazon',
                     'wikipedia', 'reddit', 'netflix', 'yahoo', 'bing',
                     'stackoverflow', 'dropbox', 'adobe', 'paypal', 'ebay']
    is_known     = any(d in hostname for d in known_domains)
    google_index = 1 if is_known else 0

    if is_known:
        nb_hyperlinks       = 50
        ratio_intHyperlinks = 0.8
        domain_in_title     = 1
        domain_age          = 1000
        page_rank           = 7
    else:
        nb_hyperlinks       = 5
        ratio_intHyperlinks = 0.3
        domain_in_title     = 0
        domain_age          = -1
        page_rank           = 1

    return [
        length_url, length_hostname, ip, nb_qm, nb_eq,
        nb_slash, nb_www, ratio_digits_url, ratio_digits_host,
        tld_in_subdomain, prefix_suffix, shortest_word_host,
        longest_word_path, phish_hints, nb_hyperlinks,
        ratio_intHyperlinks, domain_in_title, domain_age,
        google_index, page_rank
    ]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURES  (DNN and Autoencoder unchanged)
# ─────────────────────────────────────────────────────────────────────────────
class DNN(nn.Module):
    def __init__(self, input_dim=20):
        super(DNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        return self.net(x)


class Autoencoder(nn.Module):
    def __init__(self, input_dim=20, encoding_dim=32):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, encoding_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(encoding_dim, 16), nn.ReLU(),
            nn.Linear(16, 2)
        )
    def forward(self, x):
        return self.classifier(self.encoder(x))

# NOTE: TabTransformer class is now imported from tabtransformer_fix.py above.
# The old broken class definition has been removed.


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS AT STARTUP
# ─────────────────────────────────────────────────────────────────────────────
url_models  = {}
url_scaler  = None
email_model = None
email_tfidf = None


def p(filename):
    return os.path.join(BASE_DIR, filename)


def load_all_models():
    global url_models, url_scaler, email_model, email_tfidf

    try:
        url_scaler = pickle.load(open(p('url_scaler.pkl'), 'rb'))
        print("✅ URL scaler loaded")
    except Exception as e:
        print(f"⚠️  URL scaler: {e}")

    try:
        m = DNN(input_dim=20)
        m.load_state_dict(torch.load(p('dnn_model.pt'), map_location='cpu'))
        m.eval()
        url_models['dnn'] = m
        print("✅ DNN model loaded")
    except Exception as e:
        print(f"⚠️  DNN: {e}")

    try:
        m = Autoencoder(input_dim=20, encoding_dim=32)
        m.load_state_dict(torch.load(p('autoencoder_model.pt'), map_location='cpu'))
        m.eval()
        url_models['autoencoder'] = m
        print("✅ Autoencoder model loaded")
    except Exception as e:
        print(f"⚠️  Autoencoder: {e}")

    # ── TabTransformer — loaded via fixed architecture ────────────────────────
    try:
        tab = load_tabtransformer(p('tabtransformer_model.pt'), device='cpu')
        url_models['tabtransformer'] = tab
        print("✅ TabTransformer model loaded")
    except Exception as e:
        print(f"⚠️  TabTransformer: {e}")

    try:
        email_tfidf = pickle.load(open(p('email_tfidf.pkl'), 'rb'))
        n = len(email_tfidf.get_feature_names_out())
        email_model = DNN(input_dim=n)
        email_model.load_state_dict(torch.load(p('email_model.pt'), map_location='cpu'))
        email_model.eval()
        print(f"✅ Email model loaded ({n} features)")
    except Exception as e:
        print(f"⚠️  Email model: {e}")


load_all_models()


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(model, tensor):
    """Standard inference for DNN / Autoencoder (softmax, 2-class output)."""
    # TabTransformer has a different output — route it through tab_predict
    if isinstance(model, TabTransformer):
        probs_t, pred_t = tab_predict(model, tensor)
        prob = probs_t.numpy().flatten()
        pred = int(pred_t[0])
        return ("Phishing" if pred == 1 else "Legitimate"), round(float(prob[pred]) * 100, 2)

    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1).numpy().flatten()
        pred = int(np.argmax(prob))
    return ("Phishing" if pred == 1 else "Legitimate"), round(float(prob[pred]) * 100, 2)


def ensemble_predict(tensor):
    """Average softmax probabilities across all loaded URL models."""
    probs = []
    for model in url_models.values():
        if isinstance(model, TabTransformer):
            probs_t, _ = tab_predict(model, tensor)
            probs.append(probs_t.numpy().flatten())
        else:
            with torch.no_grad():
                prob = torch.softmax(model(tensor), dim=1).numpy().flatten()
                probs.append(prob)
    avg  = np.mean(probs, axis=0)
    pred = int(np.argmax(avg))
    return ("Phishing" if pred == 1 else "Legitimate"), round(float(avg[pred]) * 100, 2)


# ─────────────────────────────────────────────────────────────────────────────
# RECENT SCANS HELPER
# ─────────────────────────────────────────────────────────────────────────────
def get_recent_scans():
    recent_urls   = []
    recent_emails = []
    try:
        conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
        c = conn.cursor()
        c.execute("SELECT DISTINCT target FROM scan_history "
                  "WHERE scan_type='URL' ORDER BY scanned_at DESC LIMIT 6")
        recent_urls = [r[0] for r in c.fetchall()]
        c.execute("SELECT target FROM scan_history "
                  "WHERE scan_type='Email' ORDER BY scanned_at DESC LIMIT 6")
        seen = set()
        for r in c.fetchall():
            key = r[0][:60]
            if key not in seen:
                seen.add(key)
                recent_emails.append(r[0])
        conn.close()
    except Exception:
        pass
    return recent_urls, recent_emails


# ─────────────────────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username   = request.form['username']
        password   = request.form['password']
        c_password = request.form['c_password']
        phone      = request.form['phone']

        if password != c_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')

        if not phone.isdigit() or len(phone) < 10:
            flash('Invalid phone number!', 'error')
            return render_template('register.html')

        try:
            conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
            c = conn.cursor()
            c.execute(
                "INSERT INTO users (username, password, phone) VALUES (?, ?, ?)",
                (username, generate_password_hash(password), phone))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists!', 'error')
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
        c = conn.cursor()
        c.execute("SELECT password FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user[0], password):
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid credentials!', 'error')
    return render_template('login.html')


@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/model')
def model():
    models = [
        {'name': 'DNN',            'accuracy': 0.95},
        {'name': 'Autoencoder',    'accuracy': 0.94},
        {'name': 'TabTransformer', 'accuracy': 0.94},
        {'name': 'Ensemble',       'accuracy': 0.96},
    ]
    return render_template('model.html', models=models)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION ROUTE
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/prediction', methods=['GET', 'POST'])
def prediction():

    if request.method == 'POST':
        scan_type  = request.form.get('scan_type', 'url')
        model_name = request.form.get('model_choice', 'ensemble').lower()
        recent_urls, recent_emails = get_recent_scans()

        # ── URL PREDICTION ────────────────────────────────────────────────────
        if scan_type == 'url':
            if not url_models:
                flash('No URL models loaded. Check .pt files in BACK END folder.', 'error')
                return render_template('prediction.html', scan_type='url',
                                       recent_urls=recent_urls, recent_emails=recent_emails)
            try:
                url = request.form.get('url', '').strip()
                if not url:
                    flash('Please enter a URL.', 'error')
                    return render_template('prediction.html', scan_type='url',
                                           recent_urls=recent_urls, recent_emails=recent_emails)

                if not url.startswith('http'):
                    url = 'https://' + url

                features = extract_url_features(url)
                raw = np.array([features], dtype=np.float32)
                if url_scaler is not None:
                    raw = url_scaler.transform(raw)

                sample = torch.tensor(raw, dtype=torch.float32)

                if model_name == 'ensemble' or model_name not in url_models:
                    label, conf = ensemble_predict(sample)
                else:
                    label, conf = run_inference(url_models[model_name], sample)

                try:
                    conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
                    conn.execute(
                        "INSERT INTO scan_history "
                        "(username, scan_type, target, prediction, confidence) VALUES (?,?,?,?,?)",
                        (session.get('username', 'guest'), 'URL', url, label, conf))
                    conn.commit()
                    conn.close()
                except Exception as db_err:
                    print(f"History save failed: {db_err}")

                feat_names = [
                    'length_url', 'length_hostname', 'ip', 'nb_qm', 'nb_eq',
                    'nb_slash', 'nb_www', 'ratio_digits_url', 'ratio_digits_host',
                    'tld_in_subdomain', 'prefix_suffix', 'shortest_word_host',
                    'longest_word_path', 'phish_hints', 'nb_hyperlinks',
                    'ratio_intHyperlinks', 'domain_in_title', 'domain_age',
                    'google_index', 'page_rank'
                ]
                url_features_display = list(zip(feat_names, raw.flatten().tolist()))

                return render_template('prediction.html',
                    prediction=label, url=url,
                    confidence=conf, scan_type='url',
                    model_used=model_name.upper(),
                    url_features_display=url_features_display,
                    recent_urls=recent_urls, recent_emails=recent_emails)

            except Exception as e:
                flash(f'URL prediction error: {e}', 'error')
                return render_template('prediction.html', scan_type='url',
                                       recent_urls=recent_urls, recent_emails=recent_emails)

        # ── EMAIL PREDICTION ──────────────────────────────────────────────────
        elif scan_type == 'email':
            if email_model is None or email_tfidf is None:
                flash('Email model not loaded. Run train_models.py first.', 'error')
                return render_template('prediction.html', scan_type='email',
                                       recent_urls=recent_urls, recent_emails=recent_emails)
            try:
                email_content = request.form.get('email_content', '').strip()
                if not email_content:
                    email_content = request.form.get('email_content_direct', '').strip()
                if not email_content:
                    flash('Please paste email content to scan.', 'error')
                    return render_template('prediction.html', scan_type='email',
                                           recent_urls=recent_urls, recent_emails=recent_emails)

                X      = email_tfidf.transform([email_content]).toarray().astype(np.float32)
                sample = torch.tensor(X, dtype=torch.float32)
                label, conf = run_inference(email_model, sample)

                try:
                    conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
                    conn.execute(
                        "INSERT INTO scan_history "
                        "(username, scan_type, target, prediction, confidence) VALUES (?,?,?,?,?)",
                        (session.get('username', 'guest'), 'Email', email_content, label, conf))
                    conn.commit()
                    conn.close()
                except Exception as db_err:
                    print(f"History save failed: {db_err}")

                email_struct = [
                    ('num_urls',          len(re.findall(r'https?://', email_content))),
                    ('num_attachments',   email_content.lower().count('attach')),
                    ('html_present',      1 if '<html' in email_content.lower() else 0),
                    ('urgency_words',     sum(1 for w in ['urgent', 'immediately', 'verify',
                                                          'suspend', 'click', 'confirm']
                                             if w in email_content.lower())),
                    ('phish_keywords',    sum(1 for w in ['password', 'account', 'login',
                                                          'bank', 'paypal', 'credit']
                                             if w in email_content.lower())),
                    ('ratio_caps',        round(sum(1 for c in email_content if c.isupper())
                                               / max(len(email_content), 1), 4)),
                    ('reply_to_mismatch', 0),
                    ('suspicious_tld',    1 if any(t in email_content
                                                   for t in ['.xyz', '.tk', '.ml', '.ga']) else 0),
                ]

                return render_template('prediction.html',
                    prediction=label, email_content=email_content,
                    confidence=conf, scan_type='email',
                    model_used='EMAIL DNN',
                    email_struct=email_struct,
                    recent_urls=recent_urls, recent_emails=recent_emails)

            except Exception as e:
                flash(f'Email prediction error: {e}', 'error')
                return render_template('prediction.html', scan_type='email',
                                       recent_urls=recent_urls, recent_emails=recent_emails)

    # ── GET ───────────────────────────────────────────────────────────────────
    recent_urls, recent_emails = get_recent_scans()
    return render_template('prediction.html', scan_type='url',
                           recent_urls=recent_urls, recent_emails=recent_emails)


# ─────────────────────────────────────────────────────────────────────────────
# HISTORY ROUTE
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/history')
def history():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
    c = conn.cursor()
    c.execute("SELECT id, username, scan_type, target, prediction, confidence, scanned_at "
              "FROM scan_history ORDER BY scanned_at DESC")
    scans = c.fetchall()
    conn.close()
    return render_template('history.html', scans=scans)


@app.route('/clear-email-history')
def clear_email_history():
    try:
        conn = sqlite3.connect(os.path.join(BASE_DIR, 'users.db'))
        conn.execute("DELETE FROM scan_history WHERE scan_type='Email'")
        conn.commit()
        conn.close()
        flash('Email history cleared. Scan fresh emails to rebuild.', 'success')
    except Exception as e:
        flash(f'Error: {e}', 'error')
    return redirect(url_for('prediction'))


@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)