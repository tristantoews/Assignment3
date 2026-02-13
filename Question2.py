import pandas as pd
import matplotlib.pyplot as plt

# Load the data set
df = pd.read_csv('crime1.csv')

# Create a figure with two subplots
plt.figure(figsize=(12, 5))

# Plot histogram
plt.subplot(1, 2, 1)
plt.hist(df['ViolentCrimesPerPop'], bins=15, color='skyblue', edgecolor='black')
plt.title('Distribution of Violent Crimes Per Population')
plt.xlabel('Violent Crimes Per Population')
plt.ylabel('Number of Communities (Frequency)')

# Plot box plot
plt.subplot(1, 2, 2)
plt.boxplot(df['ViolentCrimesPerPop'], patch_artist=True, boxprops=dict(facecolor='lightgreen'))
plt.title('Box Plot of Violent Crimes Per Population')
plt.xlabel('Dataset')
plt.ylabel('Violent Crimes Per Population')
plt.xticks([1], ['Crime Data'])

plt.show()

# a) The histogram shows that the data for violent crimes per population is positively skewed (right).
# The data values are spread so most communities have crime rates concentrated between 0.1 and 0.5
# b) The box plot shows that the median is around 0.35, represented by the orange line.
# c) Based on this it could be said that there are no presence of outliers in the data set.
# This indicates that while there is variation in crime rates, no single community is statistically
# extreme compared to the rest of the group.

