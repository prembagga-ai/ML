from flask import Flask , render_template , request , jsonify
import pickle
import pandas as pd 
import numpy as np
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

# import ridge regressor and standard scaler pickle

import os

# Absolute path
model_path1 = os.path.join("C:/prem program files/Machine Learning/ML Project Deployment/13.AlgerianProjectDeployment/Model/ridge.pkl")
ridge_model = pickle.load(open(model_path1, 'rb'))
# ridge_model = pickle.load(open('Model/ridge.pkl','rb'))


model_path2 = os.path.join("C:/prem program files/Machine Learning/ML Project Deployment/13.AlgerianProjectDeployment/Model/scaler.pkl")
standard_scaler = pickle.load(open(model_path2,'rb'))
# standard_scaler = pickle.load(open('Model/scaler.pkl','rb'))


@app.route("/")
def index():
    template_path1=os.path.join("C:/prem program files/Machine Learning/ML Project Deployment/13.AlgerianProjectDeployment/template/index.html")
    return render_template(template_path1)

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method =='POST':  ##requests
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        WS = float(request.form.get('WS'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        new_data_scaled = standard_scaler.transform([[Temperature,RH,WS,Rain,FFMC,DMC,ISI,Classes,Region]])
        result = ridge_model.predict(new_data_scaled)

        return render_template('home.html',results=result[0]) 

    else:
        return render_template('home.html')
    

if __name__=="__main__":
    # application.run(host="0.0.0.0")
    app.run(debug=True)
