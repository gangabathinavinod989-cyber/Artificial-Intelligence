import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Month': [1, 2, 3, 4, 5, 6],
    'Sales': [100, 120, 140, 160, 180, 200]
}

df = pd.DataFrame(data)

X = df[['Month']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

future = pd.DataFrame({'Month': [7]})

prediction = model.predict(future)

print("Future Month:", 7)
print("Predicted Demand:", prediction[0])
