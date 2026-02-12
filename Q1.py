import pandas as pd

crime_df = pd.read_csv('crime1.csv')
violent_crimes = crime_df['ViolentCrimesPerPop']
print(f"Mean: {violent_crimes.mean()}")
print(f"Median: {violent_crimes.median()}")
print(f"Standard Deviation: {violent_crimes.std()}")
print(f"Minimum: {violent_crimes.min()}")
print(f"Maximum: {violent_crimes.max()}")