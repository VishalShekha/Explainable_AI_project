import ollama


def build_prompt(global_importances, local_contribs, prediction):

    return f"""
You are a medical AI assistant explaining a heart disease prediction.
You explain medical AI predictions simply to patients.

GLOBAL MODEL INSIGHTS:
Top Features:
{global_importances[:5]}

MODEL PREDICTION:
{prediction}

FEATURE CONTRIBUTIONS:
{local_contribs}

Explain simply:
1. Why prediction happened
2. Risk factors
3. Protective factors
4. Human friendly medical summary
"""


def get_simple_explanation(global_imp, local_exp, pred):

    prompt = build_prompt(global_imp, local_exp, pred)

    response = ollama.chat(
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}],
    )

    return response["message"]["content"]