import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("C:/Users/scs73/Downloads/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69.csv")
#Basic Understanding(EDA)
df.head()
df.shape
df.info()
df.describe()
#Data Cleaning
df.isnull().sum()
# filling missing values using median
df['pollutant_min'].fillna(df['pollutant_min'].median(), inplace=True)
df['pollutant_max'].fillna(df['pollutant_max'].median(), inplace=True)
df['pollutant_avg'].fillna(df['pollutant_avg'].median(), inplace=True)
df.isnull().sum()
#Distribution
plt.figure()
df['pollutant_avg'].hist()
plt.title("Distribution of Pollutant Average")
plt.xlabel("pollutant_avg")
plt.ylabel("Frequency")
plt.show()
#Outliers
plt.figure()
sns.boxplot(x=df['pollutant_avg'])
plt.title("Boxplot of Pollutant Average")
plt.show()
#City Wise Analysis
plt.figure()
df.groupby('city')['pollutant_avg'].mean().sort_values().plot(kind='bar')
plt.title("Average Pollution by City")
plt.xticks(rotation=90)
plt.show()
#Pollutant Type Analysis
plt.figure()
df.groupby('pollutant_id')['pollutant_avg'].mean().plot(kind='bar')
plt.title("Average Pollution by Pollutant Type")
plt.xticks(rotation=90)
plt.show()
#Correlation Heatmap
plt.figure()
sns.heatmap(df[['pollutant_min','pollutant_max','pollutant_avg']].corr(), annot=True)
plt.title("Correlation between Pollutants")
plt.show()
#Scatterplot
plt.figure()
sns.scatterplot(x='pollutant_min', y='pollutant_avg', data=df)
plt.title("Relationship between Pollutant Min and Average")
plt.show()
#Feature Selection
X = df[['pollutant_min','pollutant_max']]
y = df['pollutant_avg']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
#Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Machine Learning Model
model = LinearRegression()
model.fit(X_train, y_train)

#Prediction
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
