from flask import Flask ,request,render_template
import pickle
import numpy as np
app=Flask(__name__)
#Load model
model=pickle.load(open("loan_model.pk1","rb"))
scaler=pickle.load(open("scaler.pk1","rb"))
@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict',methods=['POST'])
def predict():
    try:
        data=[float(x) for x in request.form.values()]
        features=np.array(data).reshape(1,-1)
        scaled=scaler.transform(features)
        prediction=model.predict(scaled)
        probability=model.predict_proba(scaled)
        if prediction[0]==1:
            result =f"Loan Approved (confidence:{probability[0][1]*100:.2f}%)"
        else:
            result=f"Loan Rejected (confidence:{probability[0][0]*100:.2f}%)"
        return render_template('index.html',prediction_text=result)
    except Exception as e:
        return render_template('index.html',prediction_text=f"Error:{str(e)}")
if __name__=="__main__":
    app.run(debug=True)
        
