# Phillip Waller
# Programming 2 Final Project

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import plotly.graph_objects as go

s = pd.read_csv("social_media_usage.csv")

def clean_sm(x):
    x = np.where(x == 1, 1, 0)
    return x

ss = pd.DataFrame({
    'sm_li': clean_sm(s['web1h']),
    'income': np.where(s['income'] <= 9, s['income'], pd.NA),
    'education': np.where(s['educ2'] <= 8, s['educ2'], pd.NA),
    'parent': clean_sm(s['par']),
    'married': clean_sm(s['marital']),
    'female': np.where(s['gender'] == 2, 1, 0),
    'age': np.where(s['age'] <= 97, s['age'], pd.NA)
})
ss = ss.dropna()

ss.income = ss.income.astype(int)
ss.education = ss.education.astype(int)
ss.age = ss.age.astype(int)

y = ss['sm_li']
X = ss.drop(columns=['sm_li'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

logit_model2 = LogisticRegression(class_weight='balanced')
logit_model2.fit(X_train, y_train)



st.title("Welcome! Please enter your information below:")

income = st.selectbox(
    "Household Income",
    ("Less than $10,000", "$10,000 to $20,000", "$20,000 to $30,000",
     "$30,000 to $40,000", "$40,000 to $50,000", "$50,000 to $75,000",
     "$75,000 to $100,000", "$100,000 to $150,000", "$150,000 or more")
)

if income == "Less than $10,000":
    income = 1
elif income == "$10,000 to $20,000":
    income = 2
elif income == "$20,000 to $30,000":
    income = 3
elif income == "$30,000 to $40,000":
    income = 4
elif income == "$40,000 to $50,000":
    income = 5
elif income == "$50,000 to $75,000":
    income = 6
elif income == "$75,000 to $100,000":
    income = 7
elif income == "$100,000 to $150,000":
    income = 8
elif income == "$150,000 or more":
    income = 9

education = st.selectbox(
    "Highest Level of School/Degree Completed",
    ("Less than high school", "High school incomplete",
     "High school graduate", "Some college, no degree", 
     "Two-year associate degree", "Bachelor's degree", 
     "Some postgraduate or professional schooling, no postgraduate degree", 
     "Postgraduate or professional degree (MA, MS, PhD, MD, JD, etc.)")
)

if education == "Less than high school":
    education = 1
elif education == "High school incomplete":
    education = 2
elif education == "High school graduate":
    education = 3
elif education == "Some college, no degree":
    education = 4
elif education == "Two-year associate degree":
    education = 5
elif education == "Bachelor's degree":
    education = 6
elif education == "Some postgraduate or professional schooling, no postgraduate degree":
    education = 7
elif education == "Postgraduate or professional degree (MA, MS, PhD, MD, JD, etc.)":
    education = 8

parent = st.selectbox(
    "Are you a parent of a child under 18 living in your home?",
    ("Yes", "No")
)

if parent == "Yes":
    parent = 1
elif parent == "No":
    parent = 0

married = st.selectbox(
    "Current Marital Status",
    ("Married", "Single")
)

if married == "Married":
    married = 1
elif married == "Single":
    married = 0

female = st.selectbox(
    "Gender",
    ("Female", "Male")  
)

if female == "Female":
    female = 1
elif female == "Male":
    female = 0

age = st.number_input(
    "Age",
    min_value=0,
    max_value=98,
)

button1 = st.button("Submit")

if button1:
    data = {
        "income": [income],
        "education": [education],
        "parent": [parent],
        "married": [married],
        "female": [female],
        "age": [age]
    }

    df = pd.DataFrame(data)
    probability = logit_model2.predict_proba(df)[0, 1]
    st.success(f"User's probability of using LinkedIn is: {probability:.2%}")

    if probability >= 0.5:
        st.write("The user is likely to use LinkedIn.")
    else:
        st.write("The user is unlikely to use LinkedIn.")

    fig = go.Figure(go.Indicator(
    mode = "gauge+number",
    value = probability * 100,
    title = {'text': "LinkedIn User Likelihood (%)"},
    gauge = {
        'axis': {'range': [0, 100]},
        'bar': {'color': "darkblue"},
        'steps': [
            {'range': [0, 50], 'color': "lightgray"}
        ],
        'threshold': {
            'line': {'color': "red", 'width': 4},
            'thickness': 0.75,
            'value': 50
        }
    }
))

    st.plotly_chart(fig)