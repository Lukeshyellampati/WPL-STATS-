import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

df = pd.read_csv(r"C:\Users\YELLAMPATI LUKESH\OneDrive\문서\wpl_data.csv")

print("Dataset Preview:")
print(df.head())

# -----------------------------
# Data Cleaning
# -----------------------------
print("\nMissing Values:\n", df.isnull().sum())

df = df.drop_duplicates()
df = df.fillna(0)

#==

# 1. Bar Chart
df.plot(x='player', y='runs', kind='bar', title='Runs by Player')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Horizontal Bar Chart
df.plot(x='player', y='runs', kind='barh', title='Runs by Player (Horizontal)')
plt.tight_layout()
plt.show()

# 3. Line Chart
plt.figure()
plt.plot(df['matches'], df['runs'], marker='o')
plt.title("Matches vs Runs")
plt.xlabel("Matches")
plt.ylabel("Runs")
plt.grid()
plt.show()

# 4. Histogram
plt.figure()
plt.hist(df['runs'])
plt.title("Runs Distribution")
plt.xlabel("Runs")
plt.ylabel("Frequency")
plt.show()

# 5. Pie Chart
team_runs = df.groupby('team')['runs'].sum()

plt.figure()
team_runs.plot(kind='pie', autopct='%1.1f%%')
plt.title("Team-wise Runs Contribution")
plt.ylabel("")
plt.show()

# 6. Heatmap
plt.figure()
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()

# 7. Scatter Plot
plt.figure()
plt.scatter(df['balls_faced'], df['runs'])
plt.xlabel("Balls Faced")
plt.ylabel("Runs")
plt.title("Balls Faced vs Runs")
plt.show()

# 8. Box Plot
plt.figure()
plt.boxplot(df['runs'])
plt.title("Box Plot of Runs")
plt.ylabel("Runs")
plt.show()

# 9. Count Plot
plt.figure()
sns.countplot(x='team', data=df)
plt.title("Number of Players per Team")
plt.show()

# 10. Violin Plot
plt.figure()
sns.violinplot(x='team', y='runs', data=df)
plt.title("Runs Distribution by Team")
plt.show()

# =====================================================
# 📈 INTERACTIVE DASHBOARD (PLOTLY)
# =====================================================

# Interactive Bar Chart
fig1 = px.bar(df, x='player', y='runs', color='team',
              title="WPL Player Runs Dashboard")
fig1.show()

# Interactive Scatter Plot
fig2 = px.scatter(df, x='balls_faced', y='runs',
                  color='team', size='matches',
                  title="Runs vs Balls Faced")
fig2.show()

# Interactive Pie Chart
fig3 = px.pie(df, names='team', values='runs',
              title="Team Contribution")
fig3.show()



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Features and Target
X = df[['matches', 'balls_faced']]
y = df['runs']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

print("\nPredictions:", predictions)
print("Actual Values:", list(y_test))

# Evaluation
error = mean_absolute_error(y_test, predictions)
print("\nMean Absolute Error:", error)