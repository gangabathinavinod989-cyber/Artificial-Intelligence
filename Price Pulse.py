import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Demand': [10, 20, 30, 40, 50, 60],
    'Price': [100, 150, 200, 250, 300, 350]
}

df = pd.DataFrame(data)

X = df[['Demand']]
y = df['Price']

model = LinearRegression()
model.fit(X, y)

demand = pd.DataFrame({'Demand': [70]})

predicted_price = model.predict(demand)

print("Demand:", 70)
print("Predicted Price:", predicted_price[0])
