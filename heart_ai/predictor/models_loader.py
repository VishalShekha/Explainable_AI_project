import pickle
import numpy as np
import pandas as pd
from interpret import show

# Load models once
log_model = pickle.load(open("C:\\Users\\shekh\\Documents\\EXAI\\project\\logistic.pkl", "rb"))
rf_model = pickle.load(open("C:\\Users\\shekh\\Documents\\EXAI\\project\\random_forest.pkl", "rb"))
ebm_model = pickle.load(open("C:\\Users\\shekh\\Documents\\EXAI\\project\\ebm.pkl", "rb"))

FEATURES = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak",
    "slope","ca","thal"
]


def predict_all(data_dict):

    df = pd.DataFrame([data_dict])

    # ---------- Predictions ----------
    log_pred = log_model.predict(df)[0]
    rf_pred = rf_model.predict(df)[0]
    ebm_pred = ebm_model.predict(df)[0]

    # ---------- EBM Explanation ----------
    ebm_exp = ebm_model.explain_local(df)

    local_contribs = ebm_exp.data(0)["scores"]
    feature_names = ebm_exp.data(0)["names"]

    local_explanation = dict(zip(feature_names, local_contribs))

    global_exp = ebm_model.explain_global()
    global_importances = list(
        zip(
            global_exp.data()["names"],
            global_exp.data()["scores"]
        )
    )

    return {
        "logistic": int(log_pred),
        "random_forest": int(rf_pred),
        "ebm": int(ebm_pred),
        "local_explanation": local_explanation,
        "global_importances": global_importances
    }