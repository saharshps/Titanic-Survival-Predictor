import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import precision_score, recall_score, f1_score


train = pd.read_csv(r"C:\Users\sahar\OneDrive\Desktop\ds and ml files\Titanic_train.csv")
test  = pd.read_csv(r"C:\Users\sahar\OneDrive\Desktop\ds and ml files\Titanic_test.csv")


train['Age'].fillna(train['Age'].median(), inplace=True)
test['Age'].fillna(test['Age'].median(), inplace=True)
test['Fare'].fillna(test['Fare'].median(), inplace=True)
train['Embarked'].fillna('S', inplace=True)
train['Cabin'] = train['Cabin'].fillna('Unknown')
test['Cabin'] = test['Cabin'].fillna('Unknown')


train['Sex'] = train['Sex'].map({'male': 0, 'female': 1})
test['Sex']  = test['Sex'].map({'male': 0, 'female': 1})
train['Embarked'] = train['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
test['Embarked']  = test['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print(train)
print(test)

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

X_train = train[features]
y_train = train['Survived']
X_test  = test[features]


model = LogisticRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_train)

print("Accuracy:", accuracy_score(y_train, y_pred))
print("Precision:", precision_score(y_train, y_pred))
print("Recall:", recall_score(y_train, y_pred))
print("F1-Score:", f1_score(y_train, y_pred))

cm = confusion_matrix(y_train, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Died','Survived'],
            yticklabels=['Died','Survived'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


predictions = model.predict(X_test)
output = pd.DataFrame({'Name': test['Name'], 'Survived': predictions})
print("\nPredictions:")
print(output.head(10))


y_prob = model.predict_proba(X_train)[:, 1]
print("ROC-AUC Score:", roc_auc_score(y_train, y_prob))
fpr, tpr, _ = roc_curve(y_train, y_prob)

plt.plot(fpr, tpr, color='green', label=f'AUC = {roc_auc_score(y_train, y_prob):.3f}')
plt.plot([0,1], [0,1], color='red', linestyle='--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()


coef_df = pd.DataFrame({
    'Feature'    : features,
    'Coefficient': model.coef_[0]
})

coef_df = coef_df.sort_values('Coefficient', ascending=False)
print(coef_df)

print("Sex      - Females survived more than males")
print("Pclass   - 1st class survived more than 3rd class")
print("Fare     - Higher fare = better survival")
print("Age      - Children survived more than older people")
print("SibSp    - Traveling alone is better than large family")
print("Parch    - Small effect on survival")
print("Embarked - Very less effect on survival")

import joblib
joblib.dump(model, 'titanic_model.pkl')