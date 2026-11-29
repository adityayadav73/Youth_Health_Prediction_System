import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score
import joblib

df=pd.read_csv("data/processed/Youth_health_data.csv")

features = ['screen_time_hours','hours_on_TikTok','sleep_hours']

X = pd.get_dummies(df[features],drop_first=True)
y = df['stress_level']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=20,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train,y_train)
y_pred =model.predict(X_test)

mee =mean_absolute_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)

print("Mee",mee)
print("r2",r2)

joblib.dump(model,"train_model.joblib")
joblib.dump(list(X.columns),"train_features.joblib")