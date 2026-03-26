import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

# Page config for nice UI
st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")

st.title("🏦 Loan Approval Prediction App")
st.markdown("Enter your details to check if you qualify for a personal loan.")

# Load and preprocess data (same as notebook)
@st.cache_data
def load_and_preprocess_data():
    csv_path = r"c:/Users/adity/Desktop/Tekworks/Week-10/Day-20/UniversalBank.csv"
    df = pd.read_csv(csv_path)
    
    # Drop unnecessary columns
    df.drop(['ID', 'ZIP Code'], axis=1, inplace=True)
    
    # Cap outliers function
    def cap_outliers(df, column):
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[column] = df[column].clip(lower_bound, upper_bound)
        return df
    
    columns_to_cap = ['Income', 'CCAvg', 'Mortgage', 'Securities Account', 'CD Account', 'CreditCard']
    for col in columns_to_cap:
        df = cap_outliers(df, col)
    
    X = df.drop(columns=['Personal Loan'])
    y = df['Personal Loan']
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # Train RandomForest (good performing model from notebook)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_smote, y_train_smote)
    
    return model, X.columns.tolist()

model, feature_names = load_and_preprocess_data()

# Sidebar inputs
st.sidebar.header("Enter Your Information")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 80, 40)
with col2:
    experience = st.slider("Experience (years)", 0, 50, 15)

col1, col2 = st.columns(2)
with col1:
    income = st.number_input("Income ($k)", 0.0, 300.0, 60.0)
with col2:
    ccavg = st.number_input("CCAvg (avg credit card spending per month in $k)", 0.0, 15.0, 2.0)

col1, col2 = st.columns(2)
with col1:
    family = st.selectbox("Family Size", [1, 2, 3, 4], 2)
with col2:
    education = st.selectbox("Education (1=Undergrad, 2=Graduate, 3=Advanced)", [1, 2, 3], 1)

col1, col2 = st.columns(2)
with col1:
    mortgage = st.number_input("Mortgage ($k)", 0.0, 700.0, 0.0)
with col2:
    securities = st.selectbox("Securities Account (1=yes)", [0, 1], 0)

col1, col2 = st.columns(2)
with col1:
    cd_account = st.selectbox("CD Account (1=yes)", [0, 1], 0)
with col2:
    online = st.selectbox("Online (1=yes)", [0, 1], 1)

credit_card = st.selectbox("CreditCard (1=yes)", [0, 1], 0)

# Prepare input data
input_data = np.array([[age, experience, income, family, ccavg, education, mortgage, securities, cd_account, online, credit_card]])
input_df = pd.DataFrame(input_data, columns=feature_names)

if st.button("Predict Loan Approval", type="primary"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if prediction == 1:
            st.success(f"✅ **Approved!**")
            st.metric("Approval Probability", f"{probability:.1%}")
        else:
            st.error(f"❌ **Not Approved**")
            st.metric("Approval Probability", f"{probability:.1%}")
    
    with st.expander("Model Details"):
        st.info("Model trained on UniversalBank.csv using RandomForestClassifier after outlier capping and SMOTE oversampling. Accuracy typically ~95% on test set.")

