# 1.import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle
# 2.load Dataset
df=pd.read_csv("loan_approval_dataset.csv")
#clean column names
df.columns=df.columns.str.strip()
#3.Remove unnecessary columns
if 'loan_id' in df.columns:
    df=df.drop('loan_id',axis=1)
#4.handle missing values
#numeric->mean
df.fillna(df.mean(numeric_only=True),inplace=True)
#categorical ->mode
for col in df.select_dtypes(include='object').columns:
    df[col].fillna(df[col].mode()[0],inplace=True)
#5.fix target encoding (important)
#remove spaces and convert properly
df['loan_status']=df['loan_status'].str.strip()
#Manual Mapping (clear and correct)
df['loan_status']=df['loan_status'].map({
    'Approved':1,
    'Rejected':0
})
#6.Encode other categorical columns
le=LabelEncoder()
df['education']=le.fit_transform(df['education'])
df['self_employed']=le.fit_transform(df['self_employed'])
#7.Define features and target
x=df.drop('loan_status',axis=1)
y=df['loan_status']
print("\nFeature columns:\n",x.columns)
print("Total features:",x.shape[1])
#8 Feature scaling
scaler =StandardScaler()
x_scaled=scaler.fit_transform(x)
#9.Train-Test split
x_train,x_test,y_train,y_test=train_test_split(
    x_scaled,y,test_size=0.2,random_state=42
)
#10.train model(FIXED)
model=LogisticRegression(class_weight='balanced',max_iter=1000)
model.fit(x_train,y_train)
print("\n Model training completed")
#11.Evaluation
y_pred=model.predict(x_test)
print("\n Accuracy :",accuracy_score(y_test,y_pred))
print("\n Confusion Matrix:\n",confusion_matrix(y_test,y_pred))
print("\n Classification Report:\n",classification_report(y_test,y_pred))
#12.save model
pickle.dump(model,open("loan_model.pk1","wb"))
pickle.dump(scaler,open("scaler.pk1","wb"))
print("\n Model & Scaler saved successfully!")
#13.Test sample Input
sample=[[
    1,          #dependents
    1,          #education
    0,          #self_employed
    8000000,     #income
    2000000,    #loan amount
    10,         #term
    780,        #cibil
    3000000,    #residential
    1500000,    #commercial
    1000000,    #luxury
    2500000 #bank
    
]]
print("\n Debug Info:")
print("Scaler expects:",scaler.n_features_in_)
print("sample features:",len(sample[0]))
sample_scaled=scaler.transform(sample)
prediction =model.predict(sample_scaled)
probability=model.predict_proba(sample_scaled)
print("\nProbability",probability)
if prediction[0]==1:
    print("\n Loan approved")
else:
    print("\n Loan Rejected")

