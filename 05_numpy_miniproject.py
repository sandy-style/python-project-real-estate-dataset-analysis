# Numpy miniset project: Real estate Dataset Analysis
# tasks:
# 1.load/create synthetic real state matrix
# 2.Compute summary statistics (Mean,median,standard deviation)
# 3.Filter outlier luxury homes (price>500000)
# 4.Compute price per square foot
# 5.Feature scale(min-max normalization) price column
import numpy as np

np.random.seed(101)

sqft = np.random.randint(800, 3500, size=(10, 1))
beds = np.random.randint(1, 5, size=(10, 1))
baths = np.random.randint(1, 4, size=(10, 1))
price = sqft * 180 + beds * 15000 + np.random.randint(10000, 50000, size=(10, 1))
housing_dataset = np.hstack((sqft, beds, baths, price))
print("Dataset Matrix (First 5 homes):\n [sqft,beds,baths,price]")
print(housing_dataset[:5])

prices = housing_dataset[:, 3]
print(f"Average house price:${np.mean(prices):.2f}")
print(f"Median house price:${np.median(prices):.2f}")
print(f"Standard Dev of price:${np.std(prices):.2f}")

luxury_houses = housing_dataset[prices > 500000]
print("Number of luxury houses (>500000$):", len(luxury_houses))

price_per_sqft = prices / housing_dataset[:, 0]
print("\nPrice per sqft (first 5)", np.round(price_per_sqft[:5], 2))

normalized_price = (prices - np.min(prices)) / (np.max(prices) - np.min(prices))
print("Normalized Prices(first 5):", np.round(normalized_price[:5], 3))
