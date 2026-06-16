import streamlit as st 
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle 

# Load the trained model
# model = tf.keras.models.load_model('my_model.h5')
model = tf.keras.models.load_model('my_model.h5', compile=False)


# Load the encoders and scaler
with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('geo_OHE_encoder.pkl', 'rb') as file:
    geo_OHE_encoder = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

st.title('Customer Churn Prediction')    

# User inputs
geography = st.selectbox('Geography', geo_OHE_encoder.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance', min_value=0.0, step=100.0)
credit_score = st.number_input('Credit Score', min_value=300, max_value=850, step=1)
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, step=100.0)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number Of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# Convert categorical and numeric inputs into DataFrame
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# One-hot encode geography (ensure proper feature naming)
geo_encoded = geo_OHE_encoder.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded, 
    columns=geo_OHE_encoder.get_feature_names_out(['Geography'])
)

# Combine OHE columns with input data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale the input data
input_data_scaled = scaler.transform(input_data)

# Predict churn
prediction = model.predict(input_data_scaled)
prediction_proba = prediction[0][0]

st.subheader('Prediction Result')
if prediction_proba > 0.5:
    st.success(f"The customer is **likely to churn** (probability: {prediction_proba:.2f})")
else:
    st.info(f"The customer is **not likely to churn** (probability: {prediction_proba:.2f})")
