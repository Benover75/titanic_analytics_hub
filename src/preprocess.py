import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(path="data/titanic.csv"):
    df = pd.read_csv(path)
    
    # Fill missing values safely
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # Feature Engineering: Title
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    # Simplify Titles
    title_map = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
        "Dr": "Other", "Rev": "Other", "Col": "Other", "Major": "Other",
        "Mlle": "Miss", "Mme": "Mrs", "Ms": "Miss", "Capt": "Other",
        "Lady": "Other", "Countess": "Other", "Don": "Other", "Sir": "Other", 
        "Jonkheer": "Other"
    }
    df['Title'] = df['Title'].map(title_map).fillna("Other")

    # Feature Engineering: FamilySize
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Encode categorical variables
    le_sex = LabelEncoder()
    le_emb = LabelEncoder()
    le_title = LabelEncoder()
    
    df['Sex'] = le_sex.fit_transform(df['Sex'])
    df['Embarked'] = le_emb.fit_transform(df['Embarked'])
    df['Title'] = le_title.fit_transform(df['Title'])
    
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Title', 'FamilySize']
    target = 'Survived'
    
    X = df[features]
    y = df[target]
    
    return df, X, y, le_sex, le_emb, le_title
