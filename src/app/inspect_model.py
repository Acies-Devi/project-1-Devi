from pathlib import Path

import joblib

model_path = Path("artifacts/best_baseline.joblib")

model = joblib.load(model_path)

print("Model Pipeline:")
print(model)

print("\nTF-IDF settings:")
print(model.named_steps["tfidf"].get_params())

print("\nLogistic Regression settings:")
print(model.named_steps["classifier"].get_params())

print("\nClasses learned by the model:")
print(model.named_steps["classifier"].classes_)
