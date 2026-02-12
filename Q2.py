import pandas as pd
import matplotlib.pyplot as plt

crime_df = pd.read_csv('crime1.csv')
plt.figure(figsize=(8, 6))
plt.scatter(crime_df['PctUnemployed'], crime_df['ViolentCrimesPerPop'], alpha=0.5)
plt.title('Relationship between Unemployment and Violent Crimes')
plt.xlabel('Percent Unemployed')
plt.ylabel('Violent Crimes per Population')
plt.grid(True)
plt.show()
# Analysis of Question 2:
# The scatter plot visualizes the relationship between the unemployment rate and the violent crime rate.
# By observing the distribution of the data points, we can examine the positive correlation between these two variables,
# meaning that areas with higher unemployment rates are likely to have higher crime rates as well.
# The data from Q1.py shows a median of 0.39, meaning that half of the communities have a crime rate below 0.39,
# and the other half have a rate above 0.39.
# Furthermore, this data set contains outliers.
# The maximum value of 1.0 is significantly higher than the average (0.44), indicating that some communities have extremely high crime rates.
# Therefore, this point is typically considered an outlier.
