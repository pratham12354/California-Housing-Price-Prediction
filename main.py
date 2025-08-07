import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("Scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    Full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return Full_pipeline

if not os.path.exists(MODEL_FILE):
    # TRAINING PHASE

    #load the data
    housing = pd.read_csv("housing.csv")

    # 2. Create a stratified test set based on income category

    housing["income_cat"] = pd.cut(housing["median_income"], bins= [0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels = [1, 2, 3, 4, 5])

    split = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

    for train_index, test_index in split.split(housing, housing["income_cat"]):
        housing.loc[test_index].drop("income_cat", axis = 1).to_csv("input.csv",  index= False)
        housing = housing.loc[train_index].drop("income_cat", axis = 1)

    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis = 1)

    # 4. Separate numerical and categorical columns

    num_attribs = housing_features.drop("ocean_proximity", axis = 1).columns.tolist()
    cat_attribs = ["ocean_proximity"]
    print(cat_attribs)

    # 5. pipeline

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Save model and pipeline

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("Model trained and saved.")

else:
    # INFERENCE PHASE

    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data["median_house_value"] = predictions

    input_data.to_csv("output.csv", index = False)
    print("Inference complete. Results saved to output.csv") 

    # Calculate RMSE for training data

    compare_inputs = pd.read_csv("input - Copy.csv")
    compare_inputs_labels = compare_inputs["median_house_value"]
    #print(compare_inputs_labels)

    model_rmse = root_mean_squared_error(compare_inputs_labels, predictions)
    print(model_rmse)

    sns.lineplot(compare_inputs_labels[:10])
    sns.lineplot(predictions[:10])
    plt.show()