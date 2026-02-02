from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
from preprocess import load_and_preprocess

# Load and preprocess
df, X, y, le_sex, le_emb, le_title = load_and_preprocess()

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models to train
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

# Train and collect accuracies
accuracies = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    accuracies[name] = model.score(X_test, y_test)

# Save models, encoders, and performance
joblib.dump(models, "model.pkl")
joblib.dump((le_sex, le_emb, le_title), "encoders.pkl")
joblib.dump(accuracies, "performance.pkl")

