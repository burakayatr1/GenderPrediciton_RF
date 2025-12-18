import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("gender.csv")
test_data = pd.read_csv("test.csv")
print(data.columns)

data['Gender'] = data['Gender'].apply(lambda x: 1 if x == "F" else (0 if x == "M" else x))
"""
data["id"] = [i for i in range(len(data))]
columns = ['Favorite Color', 'Favorite Music Genre', 'Favorite Beverage',
       'Favorite Soft Drink', 'Gender']
for col in columns:
    pivot = pd.pivot_table(data,index = "Gender", columns = col,values="id",aggfunc="count")
    plt.figure(figsize=(6, 4))
    sns.heatmap(pivot, annot=True, cmap="Blues", fmt=".1f")
    plt.show()
"""


df_encoded = pd.get_dummies(data, columns=['Favorite Color', 'Favorite Music Genre', 'Favorite Beverage',
       'Favorite Soft Drink'], drop_first=True)
print(df_encoded.info())

test_encoded = pd.get_dummies(test_data, columns=['Favorite Color', 'Favorite Music Genre', 'Favorite Beverage',
       'Favorite Soft Drink'], drop_first=True)
print(test_encoded.info())

missing_columns = set(df_encoded.columns) - set(test_encoded.columns)

for col in missing_columns:
    test_encoded[col] = False

test_encoded = test_encoded[df_encoded.columns]

X_train = df_encoded.drop(columns=['Gender'])
y_train = df_encoded['Gender']

#################################################################
"""from sklearn.naive_bayes import GaussianNB

nb_clf = GaussianNB()
nb_clf.fit(X_train, y_train)

X_test = test_encoded.drop(test_encoded.columns[0], axis=1)
y_pred = nb_clf.predict(X_test)

submission = pd.DataFrame({
    "ID":[1,2,3,4,5],
    "TARGET":y_pred})

submission.to_csv('submission.csv', index=False)"""
#########################################################################
from sklearn.linear_model import LogisticRegression

log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)

X_test = test_encoded.drop(test_encoded.columns[0], axis=1)
y_pred = log_reg.predict(X_test)

submission = pd.DataFrame({
    "ID":[1,2,3,4,5],
    "TARGET":y_pred})

submission.to_csv('submission.csv', index=False)












