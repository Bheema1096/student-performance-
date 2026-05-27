import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from google.colab import files
uploaded = files.upload()

data = pd.read_excel("student_data (7).xlsx", header=0)
data.columns = data.columns.str.strip()
data = data.iloc[:, :6]
data = data.iloc[2:]
data.columns = [
    "StudyHours",
    "Attendance",
    "PreviousMarks",
    "Assignments",
    "SleepHours",
    "FinalScore"
]

print("Columns:", data.columns)

print("\nFirst 5 rows:")
print(data.head())

data = data.apply(pd.to_numeric, errors='coerce')
data = data.dropna()
X = data[["StudyHours", "Attendance", "PreviousMarks", "Assignments", "SleepHours"]]
y = data["FinalScore"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
study = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance: "))
previous = float(input("Enter Previous Marks: "))
assignments = float(input("Enter Assignments Completed: "))
sleep = float(input("Enter Sleep Hours: "))
sample = [[study, attendance, previous, assignments, sleep]]

result = model.predict(sample)

print("\nPredicted Final Score:", result[0])

print("\nCustom Prediction:")
print("Predicted Final Score:", result[0])

plt.figure()

plt.scatter(y_test, y_pred, label="Test Predictions")

plt.scatter([result[0]], [result[0]], marker='X', s=200, label="Your Prediction")

plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])

plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")
plt.title("Actual vs Predicted (with User Input)")
plt.legend()

plt.show()
