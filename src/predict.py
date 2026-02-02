import pandas as pd
import joblib

# Load trained models and encoders
models = joblib.load("model.pkl")
le_sex, le_emb, le_title = joblib.load("encoders.pkl")
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Title', 'FamilySize']

def predict_survival(Pclass, Gender, Age, SibSp, Parch, Fare, Embarked, Title, model_name="Random Forest"):
    # FamilySize is calculated from SibSp and Parch
    FamilySize = SibSp + Parch + 1
    
    input_df = pd.DataFrame([[Pclass, Gender, Age, SibSp, Parch, Fare, Embarked, Title, FamilySize]], columns=features)
    
    # Select model
    model = models.get(model_name, models["Random Forest"])
    
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    
    result = "✅ Weather survived" if pred == 1 else "❌ Did not survive"
    return {result: float(prob), "Other": 1.0 - float(prob)}
