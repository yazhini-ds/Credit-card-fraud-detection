# Credit Card Fraud Detection Using Machine Learning

A machine learning system that scores card transactions for fraud, asks the cardholder to confirm
suspicious ones with an email OTP, and stores every transaction in MySQL.

**Stack:** Python, pandas, scikit-learn (Random Forest), Flask, MySQL, SMTP (OTP email)

## How it works

```
Transaction ──> Random Forest ──> fraud probability
                                     │
                  < 0.5 ─────────────┴───────────── >= 0.5
                APPROVED                       OTP emailed to cardholder
                                          correct OTP -> VERIFIED
                                          3 wrong tries / 5 min -> BLOCKED
        (every transaction + final status saved in MySQL)
```

## Setup

1. **Dataset:** download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection", by ULB) and
   put it in the `data/` folder. (284,807 transactions, 492 frauds, features Time, V1-V28, Amount, Class.)
2. **Install:**
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   ```
3. **Train the model** (takes a few minutes):
   ```
   python train_model.py
   ```
   This prints the evaluation and saves the model and plots in `model/`.
4. **Configure:** copy `.env.example` to `.env` and fill in your MySQL password.
   - SMTP is optional. If `SMTP_HOST` is empty the OTP is printed in the terminal (dev mode).
   - For Gmail, turn on 2-step verification and use an **App Password**.
5. **Run:**
   ```
   python app.py
   ```
   Open http://127.0.0.1:5000, click **Load sample: fraud transaction**, and submit.

## Project structure

| File | Purpose |
|------|---------|
| `train_model.py` | Data checks, scaling, Random Forest + Logistic Regression baseline, evaluation, plots, saves model |
| `app.py` | Flask app: prediction, OTP verification, history |
| `db.py` | MySQL connection and queries (app still runs if MySQL is down) |
| `templates/` | HTML pages |
| `schema.sql` | Database table (created automatically too) |
| `model/` | Saved model, `metrics.json`, confusion matrix, PR curve, feature importance |

## Key design decisions (be ready to explain these)

- **Why not accuracy?** Only about 0.17% of transactions are fraud, so a model that says "legit"
  every time scores about 99.8% accuracy and catches nothing. I use precision, recall, F1 and PR-AUC.
- **Class imbalance:** handled with `class_weight="balanced_subsample"` so missed frauds are penalised more.
- **Data leakage:** the train/test split is stratified, and the scaler is fitted on the training data only.
- **Baseline:** Logistic Regression is trained first so the Random Forest result has something to be compared with.
- **Precision vs recall:** a missed fraud (false negative) costs money, but a false alarm annoys the
  customer. The OTP step softens false alarms: a real customer can confirm the transaction in seconds.
- **Threshold:** 0.5 by default (`THRESHOLD` in `train_model.py`). Lowering it catches more fraud but
  raises false alarms.
- **OTP security:** only a hash of the OTP is kept in the session, it expires after 5 minutes, and
  there are at most 3 attempts.

## Limitations (also worth mentioning in a viva or interview)

- V1-V28 are anonymised PCA features, so a real user can't type them. The demo loads sample rows.
  A production system would compute features from the raw transaction history.
- The dataset covers 2 days of European card transactions, so real-world performance would differ.
- Not production-ready: no login, no rate limiting, Flask debug server.

## Ideas to extend it

- Handle imbalance with SMOTE or undersampling and compare with `class_weight`
- Try XGBoost / LightGBM and tune the threshold using the precision-recall curve
- Add SHAP to explain why a transaction was flagged
- Deploy on Render or PythonAnywhere

## Putting it on your resume

Run it yourself first, and use your own numbers from `model/metrics.json`:

> Built a credit card fraud detection system on 284K transactions using Random Forest (scikit-learn),
> achieving **[your recall]%** recall and **[your precision]%** precision on the fraud class; handled
> 0.17% class imbalance with class weighting; deployed a Flask app with email OTP verification and
> MySQL transaction logging.
