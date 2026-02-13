import pandas as pd

# Load the data set
df = pd.read_csv('crime1.csv')

# ViolentCrimesPerPop column
column = df['ViolentCrimesPerPop']

# Compute and print statistical measures
mean_value = column.mean()
median_value = column.median()
std_value = column.std()
min_value = column.min()
max_val = column.max()

# Print statistical measures
print(mean_value)
print(median_value)
print(std_value)
print(min_value)
print(max_val)


# a) The mean is slightly higher than the median which means that the distribution is right-skewed
# meaning the mean is being pulled toward the higher end by a smaller number of high-crime areas.

# b) The mean is affected by more extreme values because it is an average of every value, the median
# would only shift by the number of extreme values as it is the middle value meaning it would
# shift regardless as if the value was extreme or not.