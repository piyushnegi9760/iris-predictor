import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.title("🌸 Iris Flower Predictor")

# Load data (built-in dataset)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

# Simple model
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2)
model = LogisticRegression().fit(X_train, y_train)

# User input
length1 = st.slider("Sepal Length", 4.0, 8.0, 5.0)
width1 = st.slider("Sepal Width", 2.0, 4.5, 3.0)
length2 = st.slider("Petal Length", 1.0, 7.0, 1.5)
width2 = st.slider("Petal Width", 0.1, 2.5, 0.2)

if st.button("Predict Flower Type"):
    prediction = model.predict([[length1, width1, length2, width2]])[0]
    st.success(f"Predicted: {iris.target_names[prediction]}")
    st.dataframe(df.head())
