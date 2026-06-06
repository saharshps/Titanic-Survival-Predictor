import streamlit as st
import joblib
import numpy as np

model = joblib.load('titanic_model.pkl')

st.title("Titanic Survival Predictor ")

pclass   = st.selectbox("Passenger Class", [1, 2, 3])
sex      = st.selectbox("Sex", ["Male", "Female"])
age      = st.slider("Age", 1, 80, 25)
sibsp    = st.number_input("Siblings/Spouses", 0, 8, 0)
parch    = st.number_input("Parents/Children", 0, 6, 0)
fare     = st.number_input("Fare", 0.0, 520.0, 14.5)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# Encode inputs
sex_enc      = 0 if sex == "Male" else 1
embarked_enc = {"S": 0, "C": 1, "Q": 2}[embarked]

# Predict
if st.button("Predict"):
    input_data = np.array([[pclass, sex_enc, age, sibsp, parch, fare, embarked_enc]])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success(" Survived!")
    else:
        st.error("Did Not Survive")