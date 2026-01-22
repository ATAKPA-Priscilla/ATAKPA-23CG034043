import streamlit as st
import joblib
import pandas as pd

# Part B: Load saved model
model = joblib.load('model/titanic_survival_model.pkl')

st.title("Titanic Survival Prediction")

# Input passenger details
pclass = st.selectbox("Pclass", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 100, 25)
sibsp = st.number_input("SibSp (Siblings/Spouses)", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 500.0, 32.0)

# Map sex back to numeric
sex_val = 1 if sex == "female" else 0

if st.button("Predict"):
    # Pass input data to model
    input_df = pd.DataFrame([[pclass, sex_val, age, sibsp, fare]], 
                           columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Fare'])
    prediction = model.predict(input_df)
    
    # Display Result
    if prediction[0] == 1:
        st.success("Result: Survived")
    else:
        st.error("Result: Did Not Survive")