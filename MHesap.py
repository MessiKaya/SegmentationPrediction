import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer

#Veri Okuma
dt = pd.read_csv('data/raw/Test.csv')
df = pd.read_csv('data/raw/Train.csv')

#Veri Ayrıştırma
drop_cols = ['Var_1','ID']
df = df.drop(drop_cols, axis=1)
dt = dt.drop(drop_cols, axis=1)


X = df.drop('Segmentation', axis=1)
y = df['Segmentation']

X_test = dt.drop('Segmentation', axis=1,errors='ignore')


#Eksik Veri Doldurma(Ever_Married,Graduated,Profession,Work_Experience,Family_Size)
numeric_data = ['Age','Work_Experience','Family_Size']
categorical_data = ['Gender','Ever_Married','Graduated','Profession','Spending_Score']

imputer = KNNImputer(n_neighbors = 3)
df['Ever_Married_num'] = df['Ever_Married'].map({'Yes':1, 'No':0})
df[['Age','Ever_Married_num']] = imputer.fit_transform(df[['Age','Ever_Married_num']])
df['Ever_Married'] = df['Ever_Married_num'].round().map({1:'Yes',0:'No'})

df['Graduated_num'] = df['Graduated'].map({'Yes':1, 'No':0})
df[['Age','Graduated']] = imputer.fit_transform(df[['Age','Graduated_num']])

mf = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
mn = SimpleImputer(missing_values=np.nan, strategy='mean')
df['Profession'] = mf.fit_transform(df[['Profession']])[:,0]

df['Work_Experience'] = mn.fit_transform(df[['Work_Experience']])

df['Family_Size'] = mn.fit_transform(df[['Family_Size']])

#Scaling

num_pipeline = Pipeline([
    ('num_imp',SimpleImputer(missing_values=np.nan, strategy='median')),
    ('numeric',StandardScaler())
])
cat_pipeline = Pipeline([
    ('cat_imp',SimpleImputer(missing_values=np.nan, strategy='most_frequent')),
    ('categorical',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num_pre',num_pipeline,numeric_data),
    ('cat_pre',cat_pipeline,categorical_data)
])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier',LogisticRegression())
])

le = LabelEncoder() # ['A','B','C'] -> ['1','2','3']
y  = le.fit_transform(y)

pipeline.fit(X,y)

predictions = pipeline.predict(X_test)

y_pred_labels = le.inverse_transform(predictions)
output = pd.DataFrame({
    'ID':pd.read_csv('data/raw/Test.csv')['ID'],
    'Segment':y_pred_labels})

output.to_csv('segmentations3.csv',index=False)

print('done')

