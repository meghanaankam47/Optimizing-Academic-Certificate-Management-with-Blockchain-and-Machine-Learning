import os, uuid, hashlib, json, io, base64, segno
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.utils
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

app = Flask(__name__)
app.config['SECRET_KEY'] = 'blockchain-secure-2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///academic_blockchain.db'

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- Database Model ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(50))
    role = db.Column(db.String(20)) # Institution, Student, Verifier
    did = db.Column(db.String(100), unique=True)

# --- Algorithm 1: Optimistic Batching (Merkle Tree) ---
def generate_merkle_root(data_list):
    hashes = [hashlib.sha256(str(x).encode()).hexdigest() for x in data_list]
    if not hashes: return "0x0"
    while len(hashes) > 1:
        if len(hashes) % 2 != 0: hashes.append(hashes[-1])
        hashes = [hashlib.sha256((hashes[i] + hashes[i+1]).encode()).hexdigest() for i in range(0, len(hashes), 2)]
    return hashes[0]

# --- Algorithm 2 & 3: opML Engine (SMOTE + XGBoost) ---
def run_fraud_detection(df):
    features = ['issuer_rep', 'batch_size', 'tx_volume', 'risk_score']
    X, y = df[features], df['is_fraud']
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    model = XGBClassifier(eval_metric='logloss').fit(X_res, y_res)
    return model.predict(X)

# --- Algorithm 4: Bisection Protocol ---
def bisection_protocol(seq_states, chal_states):
    low, high = 0, len(seq_states) - 1
    fault_idx = -1
    while low <= high:
        mid = (low + high) // 2
        if seq_states[mid] == chal_states[mid]: low = mid + 1
        else: fault_idx = mid; high = mid - 1
    return fault_idx

# --- Routes ---
@login_manager.user_loader
def load_user(user_id): return User.query.get(int(user_id))

@app.route('/')
def index(): return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        did = f"did:acad:{hashlib.md5(request.form['username'].encode()).hexdigest()[:8]}"
        new_user = User(username=request.form['username'], password=request.form['password'], 
                        role=request.form['role'], did=did)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and user.password == request.form['password']:
            login_user(user); return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/dashboard')
@login_required
def dashboard(): return render_template('dashboard.html', user=current_user)

@app.route('/upload_batch', methods=['POST'])
@login_required
def upload_batch():
    certs = request.form.get('cert_ids').split(',')
    root = generate_merkle_root(certs)
    flash(f"L2 Batch Created. Merkle Root: {root}")
    return redirect(url_for('dashboard'))

@app.route('/reports', methods=['GET', 'POST'])
@login_required
def reports():
    graphJSON = None
    if request.method == 'POST':
        file = request.files['dataset']
        if file:
            df = pd.read_csv(file)
            df['ml_prediction'] = run_fraud_detection(df)
            fig1 = px.pie(df, names='status', title="Class Distribution")
            fig2 = px.histogram(df, x="ml_prediction", color="status", title="XGBoost Accuracy")
            fig3 = px.scatter(df, x="issuer_rep", y="risk_score", color="status", title="Fraud Clusters")
            graphJSON = json.dumps([fig1, fig2, fig3], cls=plotly.utils.PlotlyJSONEncoder)
    return render_template('reports.html', graphJSON=graphJSON)

@app.route('/certificate/<cert_id>')
@login_required
def certificate_view(cert_id):
    qr = segno.make_qr(url_for('verify_public', cert_id=cert_id, _external=True))
    buff = io.BytesIO()
    qr.save(buff, kind='png', scale=5)
    return render_template('certificate_view.html', cert_id=cert_id, qr_code=base64.b64encode(buff.getvalue()).decode())

@app.route('/verify/<cert_id>')
def verify_public(cert_id): return render_template('verify_public.html', cert_id=cert_id)

@app.route('/dispute')
@login_required
def dispute():
    idx = bisection_protocol(["S1","S2","S3","ERR"], ["S1","S2","S3","OK"])
    flash(f"Bisection Protocol: Fault located at Step {idx}")
    return redirect(url_for('dashboard'))

@app.route('/logout')
def logout(): logout_user(); return redirect(url_for('login'))

if __name__ == '__main__':
    with app.app_context(): db.create_all()
    app.run(debug=True)