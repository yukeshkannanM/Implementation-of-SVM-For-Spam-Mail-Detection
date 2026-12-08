# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required Python libraries.

2. Load the spam mail dataset (spam.csv).

3. Select the relevant columns (message and label).

4. Encode the class labels (spam = 1, ham = 0).

5. Visualize the distribution of spam and ham emails.

6. Separate features (email text) and target labels.

7. Split the dataset into training and testing sets.

8. Convert text data into numerical features using TF-IDF.

9. Initialize the Support Vector Machine classifier.

10. Define hyperparameters and perform Grid Search for tuning.

11. Train the SVM model using the best parameters.

12. Predict the class labels for test data.

13. Evaluate the model using accuracy, confusion matrix, and classification 

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: YUKESHKANNA M
RegisterNumber: 212225040503
*/

import chardet
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
file_path = "spam.csv" 
with open(file_path, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

print("Detected Encoding:", result)
data = pd.read_csv(file_path, encoding=result['encoding'])
print(data.head())
print(data.info())
print(data.isnull().sum())
plt.figure(figsize=(5,4))
sns.countplot(x=data['v1'])
plt.title("Distribution of Spam and Ham Messages")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()
data['msg_length'] = data['v2'].apply(len)

plt.figure(figsize=(6,4))
sns.histplot(data=data, x='msg_length', hue='v1', bins=50, kde=True)
plt.title("Message Length Distribution (Spam vs Ham)")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.show()
x = data['v2'].values   
y = data['v1'].values
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)
cv = CountVectorizer()
x_train_vec = cv.fit_transform(x_train)
x_test_vec = cv.transform(x_test)
svc = SVC(kernel='linear')
svc.fit(x_train_vec, y_train)
y_pred = svc.predict(x_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title("Confusion Matrix – SVM Spam Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

```

## Output:
<img width="762" height="546" alt="image" src="https://github.com/user-attachments/assets/873cbfd3-9975-428d-87e1-48439497d2b0" />
<img width="630" height="367" alt="image" src="https://github.com/user-attachments/assets/4042570f-33d0-47e4-a04f-1c0594690ab7" />
<img width="687" height="558" alt="image" src="https://github.com/user-attachments/assets/76aa8900-52ef-433e-a73e-fec6dd7cccca" />
<img width="497" height="372" alt="image" src="https://github.com/user-attachments/assets/192731f2-ca97-4a28-9c4f-2c4914a10e08" />



## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
