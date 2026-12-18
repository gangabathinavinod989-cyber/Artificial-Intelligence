import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'Amount': [100, 500, 10000, 200, 15000, 300, 20000, 400],
    'Transactions': [1, 2, 10, 1, 15, 2, 20, 1],
    'Fraud': [0, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Amount', 'Transactions']]
y = df['Fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, prediction))

new_transaction = pd.DataFrame(
    [[12000, 12]], columns=['Amount', 'Transactions']
)

result = model.predict(new_transaction)

if result[0] == 1:
    print("Fraudulent Transaction Detected")
else:
    print("Normal Transaction")
