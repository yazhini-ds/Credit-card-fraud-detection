-- Optional: the app runs this automatically on start-up (db.py).
CREATE DATABASE IF NOT EXISTS fraud_db;
USE fraud_db;

CREATE TABLE IF NOT EXISTS transactions (
    id                INT AUTO_INCREMENT PRIMARY KEY,
    email             VARCHAR(255) NOT NULL,
    amount            DECIMAL(12,2) NOT NULL,
    fraud_probability FLOAT NOT NULL,
    prediction        VARCHAR(10) NOT NULL,   -- LEGIT or FRAUD
    status            VARCHAR(20) NOT NULL,   -- APPROVED, OTP_PENDING, VERIFIED, BLOCKED
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
