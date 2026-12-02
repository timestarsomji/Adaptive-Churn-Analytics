
import joblib

model = joblib.load("models/best_churn_model.joblib")

print("========== MODEL INSPECTION ==========")

print("\nModel Type:")
print(type(model))

print("\nModel Structure:")
print(model)

if hasattr(model, "named_steps"):
    print("\nPipeline Steps:")

    for name, step in model.named_steps.items():
        print(name, ":", type(step))

    print("\nFinal Estimator:")
    print(type(model.steps[-1][1]))

print("\n========== INSPECTION COMPLETED ==========")
