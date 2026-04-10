import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load the CSV file into Python using pandas.
df=pd.read_csv("marketing_campaign_dataset.csv")
df["Week_Start_Date"]=pd.to_datetime(df["Week_Start_Date"])
df["month"]=df["Week_Start_Date"].dt.month
df["week"]=df["Week_Start_Date"].dt.isocalendar().week

# Check the first few rows, data types, and missing values.
print("first 5 rows:",df.head())
print("\n data types:",df.dtypes)
print("\n missing values:",df.isnull().sum())

# Select input features and the target column Weekly_Sales_k.
x=df[["Social_Media_Spend_k","Search_Ads_Spend_k","Email_Spend_k","Discount_Rate_pct","Holiday_Flag","month","week"]]
y=df["Weekly_Sales_k"]

# Split the dataset into training and test sets, for example 80:20.
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)

# Create a baseline Linear Regression model.
pipeline=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler()),
    ("regressor",LinearRegression()),
])

# Train the model on the training data.
pipeline.fit(x_train,y_train)

# Generate predictions for the test data.
y_pred=pipeline.predict(x_test)

result=pd.DataFrame({
    "actual":y_test.values,
    "predicted":y_pred
})
print("\ncomparison of actual and predicted values:",result)

# Evaluate the model using MAE and RMSE.
mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print("mae:",mae)
print("r2:",r2)