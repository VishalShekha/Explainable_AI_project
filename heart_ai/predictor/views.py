from django.shortcuts import render
from .models_loader import predict_all
from .llm import get_simple_explanation

FEATURES = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak",
    "slope","ca","thal"
]


def home(request):

    result = None
    explanation = None

    if request.method == "POST":

        data = {
            f: float(request.POST[f])
            for f in FEATURES
        }

        result = predict_all(data)

        explanation = get_simple_explanation(
            result["global_importances"],
            result["local_explanation"],
            result["ebm"]
        )

    return render(
        request,
        "index.html",
        {
            "result": result,
            "explanation": explanation,
            "features": FEATURES,   # ⭐ PASS TO TEMPLATE
        },
    )