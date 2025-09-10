# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------------------
print("Loading dataset...")

# Load Iris dataset from sklearn
iris_data = load_iris(as_frame=True)
df = iris_data.frame

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Check structure (data types + missing values)
print("\nDataset info:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

# No missing values in Iris dataset, but if there were:
# df.fillna(df.mean(), inplace=True)  # or df.dropna()

# ------------------------------------------
# Task 2: Basic Data Analysis
# ------------------------------------------
print("\nBasic Statistics:")
print(df.describe())

# Add species column (categorical target)
df["species"] = df["target"].map(dict(enumerate(iris_data.target_names)))

# Grouping example: mean of sepal length per species
print("\nAverage sepal length per species:")
print(df.groupby("species")["sepal length (cm)"].mean())

# ------------------------------------------
# Task 3: Data Visualization
# ------------------------------------------

# 1. Line Chart (just for demonstration: cumulative mean sepal length)
df.groupby("species")["sepal length (cm)"].mean().plot(
    kind="line", marker="o", title="Average Sepal Length per Species"
)
plt.xlabel("Species Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# 2. Bar Chart: average petal length per species
df.groupby("species")["petal length (cm)"].mean().plot(
    kind="bar", color="skyblue", title="Average Petal Length per Species"
)
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram: distribution of sepal length
plt.hist(df["sepal length (cm)"], bins=20, color="green", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: sepal length vs petal length
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["target"], cmap="viridis")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species")
plt.show()

# Bonus: Seaborn pairplot (all features)
sns.pairplot(df, hue="species")
plt.show()

# ------------------------------------------
# Observations
# ------------------------------------------
print("\nObservations:")
print("1. Setosa has smaller petal and sepal lengths compared to other species.")
print("2. Versicolor and Virginica overlap slightly but can be separated by petal width.")
print("3. The distribution of sepal length shows most values around 5–6 cm.")
