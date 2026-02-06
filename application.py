import pickle
from flask import Flask,render_template,request,jsonify
import pandas as pd
import pandas as numpy
from sklearn.preprocessing import StandardScaler 


application = Flask(__name__)
app=application

###import ridge reg and standard scalar

ridge_model=pickle.load(open('models/ridge.pkl','rb'))
standard_scalar=pickle.load(open('models/scaler.pkl','rb'))


@app.route("/")
def index():
    return render_template('index.html')
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":

        Temperature = float(request.form['Temperature'])
        RH = float(request.form['RH'])
        WS = float(request.form['Ws'])
        Rain = float(request.form['Rain'])
        FFMC = float(request.form['FFMC'])
        DMC = float(request.form['DMC'])
        ISI = float(request.form['ISI'])
        Classes = float(request.form['Classes'])
        Region = float(request.form['Region'])

        new_data_scaled = standard_scalar.transform([[
            Temperature, RH, WS, Rain, FFMC, DMC, ISI, Classes, Region
        ]])

        result = ridge_model.predict(new_data_scaled)

        return render_template('home.html', result=result[0])

    # for GET request
    return render_template('home.html')


if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True)
