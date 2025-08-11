import pandas as pan
import matplotlib.pyplot as plt
import tensorflow as tf
from pyod.models.auto_encoder import AutoEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# Load and preview the dataset

df = pan.read_csv('creditcard.csv')
df.head()

# Assign model features and the target label column to variables

X= df.columns.drop('Class')
y = df['Class']

# Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.4, random_state=47)

autoen = AutoEncoder(epochs=20, contamination=0.001, hidden_neurons=[64,32,32,64])
autoen.fit(X_train)

y_test_pred = autoen.predict(X_test)
y_test_scores = autoen.decision_function(X_test)


print("Confusion Matrix\n")
print(confusion_matrix(y_test, y_test_pred))


print("Classification Report\n")
print(classification_report(y_test, y_test_pred,))


# Visualize anomaly scores with red horizontal threshold line

plt.rcParams["figure.figsize"] = (15,8)
plt.plot(y_test_scores)
plt.axhline(y=autoen.threshold_, c='r', ls='dotted', label='threshold')
plt.xlabel('Frequency')
plt.ylabel('Anomaly Scores')
plt.title('Anomaly Scores with Auto-Calculated Threshold')
plt.show()

plt.hist(y_test_scores, bins=20)
plt.title("Histogram of Anomaly Scores")
plt.xlabel("Frequency")
plt.ylabel("Anomaly Scores")
plt.show()
