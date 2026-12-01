"""
Credit Card Fraud Detection - Flask web app
-------------------------------------------
Flow:
  1. User submits a transaction (email + 30 features: Time, V1..V28, Amount)
  2. Random Forest returns a fraud probability
  3. Below threshold -> APPROVED
     At/above threshold -> a 6-digit OTP is sent by email (SMTP) and the
     cardholder must verify it -> VERIFIED, or BLOCKED after 3 wrong tries / 5 minutes
  4. Every transaction and its final status is stored in MySQL
Run: python app.py   (then open http://127.0.0.1:5000)
"""
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import db

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "fraud_model.joblib"
SAMPLES_PATH = BASE_DIR / "model" / "samples.json"
OTP_TTL_SECONDS = 300
MAX_OTP_ATTEMPTS = 3
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run `python train_model.py` first.")

_bundle = joblib.load(MODEL_PATH)
MODEL, SCALER = _bundle["model"], _bundle["scaler"]
FEATURES, THRESHOLD = _bundle["features"], _bundle["threshold"]
SAMPLES = json.loads(SAMPLES_PATH.read_text()) if SAMPLES_PATH.exists() else {}

db.init_db()


# ---------------------------------------------------------------- helpers
def parse_features(raw: str) -> list:
    parts = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
    if len(parts) != len(FEATURES):
        raise ValueError(
            f"Expected {len(FEATURES)} values (Time, V1-V28, Amount) but got {len(parts)}."
        )
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise ValueError("All feature values must be numbers.")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Feature values must be finite numbers.")
    if values[-1] < 0:
        raise ValueError("Amount cannot be negative.")
    return values


def fraud_probability(values: list) -> float:
    frame = pd.DataFrame([values], columns=FEATURES)
    scale_cols = ["Time", "Amount"]
    frame[scale_cols] = SCALER.transform(frame[scale_cols])
    return float(MODEL.predict_proba(frame)[0, 1])


def hash_otp(otp: str) -> str:
    return hmac.new(app.secret_key.encode(), otp.encode(), hashlib.sha256).hexdigest()


def send_otp(email: str, otp: str, amount: float):
    """Returns (emailed: bool, error: str | None). Without SMTP settings it prints the OTP (dev mode)."""
    host = os.environ.get("SMTP_HOST")
    if not host:
        print(f"[DEV MODE] OTP for {email}: {otp}")
        return False, None
    try:
        msg = EmailMessage()
        msg["Subject"] = "Verify your transaction"
        msg["From"] = os.environ.get("SMTP_FROM") or os.environ["SMTP_USER"]
        msg["To"] = email
        msg.set_content(
            f"We detected a suspicious transaction of {amount:,.2f} on your card.\n\n"
            f"Your verification code is: {otp}\n"
            f"It expires in {OTP_TTL_SECONDS // 60} minutes. If this was not you, ignore this email "
            f"and the transaction will be blocked.\n"
        )
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", 587)), timeout=15) as server:
            server.starttls()
            server.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
            server.send_message(msg)
        return True, None
    except Exception as exc:
        print(f"[SMTP] could not send email: {exc}")
        return False, str(exc)


def mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:1]}***@{domain}"


# ---------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html", samples=SAMPLES, email="", features="", error=None)


@app.route("/predict", methods=["POST"])
def predict():
    email = request.form.get("email", "").strip()
    raw = request.form.get("features", "")

    def back(error):
        return (
            render_template("index.html", samples=SAMPLES, email=email, features=raw, error=error),
            400,
        )

    if not EMAIL_RE.match(email):
        return back("Please enter a valid email address.")
    try:
        values = parse_features(raw)
    except ValueError as exc:
        return back(str(exc))

    amount = values[-1]
    prob = fraud_probability(values)

    if prob < THRESHOLD:
        db.log_transaction(email, amount, prob, "LEGIT", "APPROVED")
        return render_template("result.html", outcome="approved", prob=prob, amount=amount)

    txn_id = db.log_transaction(email, amount, prob, "FRAUD", "OTP_PENDING")
    otp = f"{secrets.randbelow(10**6):06d}"
    session["otp"] = {
        "hash": hash_otp(otp),
        "expires": time.time() + OTP_TTL_SECONDS,
        "attempts": 0,
        "txn_id": txn_id,
        "email": email,
        "amount": amount,
        "prob": prob,
    }
    emailed, error = send_otp(email, otp, amount)
    session["otp_info"] = {"emailed": emailed, "error": error}
    return redirect(url_for("verify"))


@app.route("/verify", methods=["GET", "POST"])
def verify():
    data = session.get("otp")
    if not data:
        return redirect(url_for("index"))
    info = session.get("otp_info", {})

    def page(error=None):
        left = MAX_OTP_ATTEMPTS - data["attempts"]
        return render_template(
            "verify.html",
            masked=mask_email(data["email"]),
            emailed=info.get("emailed"),
            send_error=info.get("error"),
            attempts_left=left,
            error=error,
        )

    if request.method == "GET":
        return page()

    def finish(status, outcome):
        db.update_status(data["txn_id"], status)
        session.pop("otp", None)
        session.pop("otp_info", None)
        return render_template("result.html", outcome=outcome, prob=data["prob"], amount=data["amount"])

    if time.time() > data["expires"]:
        return finish("BLOCKED", "expired")

    entered = request.form.get("otp", "").strip()
    if hmac.compare_digest(hash_otp(entered), data["hash"]):
        return finish("VERIFIED", "verified")

    data["attempts"] += 1
    if data["attempts"] >= MAX_OTP_ATTEMPTS:
        return finish("BLOCKED", "blocked")
    session["otp"] = data
    return page("Incorrect code. Please try again.")


@app.route("/history")
def history():
    return render_template("history.html", rows=db.recent(50), db_ok=db.available())


if __name__ == "__main__":
    app.run(debug=True)
