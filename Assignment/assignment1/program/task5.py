print("name: Manibala")
print("reg no: 1924260190")
import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.metrics import *
d=pd.read_csv("cleaned_food_delivery.csv"); d["late_order"]=(d.delay_min>15).astype(int)
cols=["hour","day_type","rain_mm","temp_c","zone","avg_distance_km","num_riders","kitchen_type","is_peak"]
X=d[cols]; yr=d.delay_min; yc=d.late_order
num=["hour","rain_mm","temp_c","avg_distance_km","num_riders","is_peak"]; cat=["day_type","zone","kitchen_type"]
prep=ColumnTransformer([("n",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("c",Pipeline([("fill",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,yr,test_size=.2,random_state=42)
base=np.full(len(yte),ytr.mean())
print("Baseline RMSE",mean_squared_error(yte,base)**.5)
reg=Pipeline([("prep",prep),("model",RandomForestRegressor(n_estimators=100,random_state=42))])
lin=Pipeline([("prep",prep),("model",LinearRegression())])
for m in [lin,reg]:
 m.fit(Xtr,ytr); p=m.predict(Xte)
 print(type(m[-1]).__name__,mean_absolute_error(yte,p),mean_squared_error(yte,p)**.5,r2_score(yte,p))
print("5-fold CV RMSE",-cross_val_score(reg,X,yr,cv=5,scoring="neg_root_mean_squared_error").mean())
Xtr,Xte,ytr,yte=train_test_split(X,yc,test_size=.2,random_state=42,stratify=yc)
for m in [Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))]),
          Pipeline([("prep",prep),("model",RandomForestClassifier(n_estimators=100,random_state=42,class_weight="balanced"))])]:
 m.fit(Xtr,ytr); p=m.predict(Xte)
 print(type(m[-1]).__name__,accuracy_score(yte,p),precision_score(yte,p,zero_division=0),recall_score(yte,p,zero_division=0),f1_score(yte,p,zero_division=0))
 print(confusion_matrix(yte,p))
joblib.dump(reg,"delivery_delay_model.joblib")
