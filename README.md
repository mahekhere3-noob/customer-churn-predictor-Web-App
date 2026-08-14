# Customer Churn Predictor 📡

A **Logistic Regression** model that predicts whether a telecom customer is likely to churn, based on their account details, contract type, and subscribed services. Built with `pandas` and `scikit-learn`, with an interactive **Streamlit web interface** on top.

---

## 📊 Problem Statement

Can a customer's account profile predict whether they're about to leave?

This project uses a telecom customer dataset to train a logistic regression model that classifies customers as likely to churn (1) or stay (0), based on demographics, account information, and subscribed services.

---

## 📁 Dataset

- **600** customer records
- **19** features after preprocessing: demographics (gender, senior citizen, partner, dependents), account details (tenure, contract, billing, payment method, charges), and services (phone, internet, security, backup, streaming, etc.)
- **Target:** `Churn` (Yes / No)
- **Class split:** 421 stayed vs. 179 churned (~70/30)

---

## ⚙️ Approach

1. Load the dataset and drop the customer ID column
2. Convert `TotalCharges` to numeric and drop rows with missing values
3. Map `Churn` to binary (Yes → 1, No → 0)
4. One-hot encode all categorical features with `pd.get_dummies`
5. Split into training and test sets (80/20)
6. Fit a `LogisticRegression` model on the training set
7. Evaluate with accuracy, a classification report, and a confusion matrix
8. Predict churn — and probability — for a new customer

---

## 🧠 Tech Stack

**Model:**
- Python 3
- pandas
- scikit-learn
- Matplotlib (churn-by-contract-type visualization)

**Web Interface:**
- Streamlit

---

## 🚀 How to Run

### Option 1 — Run the script
```bash
git clone <your-repo-url>
cd customer-churn-predictor
pip install pandas scikit-learn matplotlib
python customer-churn-prediction.py
```

### Option 2 — Run the web app
```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```
This opens an interactive dashboard where you can enter a customer's full profile and get an instant Stay/Churn result with a probability score.

### Sample Output (script)
