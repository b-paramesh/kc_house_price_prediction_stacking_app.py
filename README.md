# 🏠 KC House Price Prediction using Stacking Ensemble

## 📌 Project Overview
This project predicts whether a house price in **King County (USA)** falls into a **High Price** or **Low Price** category using a **Stacking Ensemble Machine Learning model**.

The application is built using **Streamlit** and combines multiple base learners to improve prediction accuracy and robustness.

---

## 🧠 Business Problem
Real estate companies and investors need fast and reliable tools to:
- Identify high-value properties
- Assist buyers and sellers with pricing decisions
- Reduce manual property evaluation time

👉 **Objective:**  
Build an AI-based decision system that classifies houses into **High** or **Low price segments** using historical housing data.

---

## 📊 Dataset Information
- **Dataset Name:** KC House Sales Dataset
- **Source:** Kaggle
- **Region:** King County, USA

### Target Variable
- `price_binary`
  - **1** → High Price (above median)
  - **0** → Low Price (below median)

### Selected Features
| Feature | Description |
|------|------------|
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| sqft_living | Living area in square feet |
| floors | Number of floors |
| waterfront | Waterfront presence (0/1) |
| grade | Overall construction & design quality |
| yr_built | Year the house was built |
| sqft_living15 | Avg. living area of nearby houses |

> Features were carefully selected to balance predictive power and model efficiency.

---

## 🛠️ Technologies Used
- **Python**
- **Pandas & NumPy**
- **Scikit-learn**
- **Streamlit**
- **Git & GitHub**

---

## 🤖 Machine Learning Approach

### Base Models
- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors
- Random Forest Classifier

### Meta Model
- Logistic Regression

### Ensemble Technique
**Stacking Classifier** with 5-fold cross-validation.

---

## 🔧 Data Preprocessing
- Converted continuous price into a binary classification target
- Performed train-test split with stratification
- Applied feature scaling using `StandardScaler`
- Cached dataset loading for faster Streamlit performance

---

## 📈 Model Output
- Binary prediction:
  - 💰 High Price House
  - 🏷️ Low Price House
- Confidence score using prediction probabilities
- Business-friendly explanation of prediction

---

## 🌐 Streamlit Application Features
- Interactive sidebar inputs
- Real-time predictions
- Confidence scoring
- Business explanation for decision support
- Clean UI with no runtime warnings

---

## 🚀 How to Run the Project

### 1️⃣ Clone the repository
```bash
git clone https://github.com/b-paramesh/<your-repo-name>.git
cd <your-repo-name>
2️⃣ Create and activate virtual environment
python -m venv venv
venv\Scripts\activate
3️⃣ Install dependencies
pip install -r requirements.txt
4️⃣ Run Streamlit app
streamlit run app.py
📌 Business Value
Faster pricing decisions

Reduced risk in property investment

Improved buyer & seller recommendations

Scalable model for real estate platforms

⚠️ Model Limitations
Binary classification does not predict exact price

Model performance depends on data quality

Market trends may change over time

🔮 Future Enhancements
Multi-class price segmentation

Regression-based price prediction

Model performance metrics dashboard

Cloud deployment (AWS / Azure / GCP)

👨‍💻 Author
Paramesh B
Machine Learning & Data Science Enthusiast

🔗 GitHub: https://github.com/b-paramesh

⭐ Support
If you find this project helpful, please give it a ⭐ on GitHub!


---

## ✅ How to add this README to your repo

```bash
notepad README.md
Paste → Save → then:

git add README.md
git commit -m "Add README for KC House Price Stacking model"
git push
