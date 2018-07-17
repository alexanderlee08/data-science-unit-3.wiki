I am to improve on these results:

Training set accuracy:
Percent Type I errors: 0.04650845608292417
Percent Type II errors: 0.17607746863066012

Test set accuracy:
Percent Type I errors: 0.06257668711656442
Percent Type II errors: 0.18527607361963191

My initial settings were to play with the estimators.  I then decided to make a loop to try out different estimators.  The following code is from the example:

```python
import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
%matplotlib inline

from sklearn import ensemble
from sklearn import datasets
from sklearn.utils import shuffle
from sklearn.metrics import mean_squared_error

df = pd.read_csv((
    "https://raw.githubusercontent.com/Thinkful-Ed/data-201-resources/"
    "master/ESS_practice_data/ESSdata_Thinkful.csv")).dropna()

# Definine outcome and predictors.
# Set our outcome to 0 and 1.
y = df['partner'] - 1
X = df.loc[:, ~df.columns.isin(['partner', 'cntry', 'idno'])]

# Make the categorical variable 'country' into dummies.
X = pd.concat([X, pd.get_dummies(df['cntry'])], axis=1)

# Create training and test sets.
offset = int(X.shape[0] * 0.9)

# Put 90% of the data in the training set.
X_train, y_train = X[:offset], y[:offset]

# And put 10% in the test set.
X_test, y_test = X[offset:], y[offset:]
```

This sets up a loop to try different estimators.  Since the goal is to find a minimum of the errors, I take their average.

```python
foldresults = list()
train_ti = list()
train_tii = list()
test_ti = list()
test_tii = list()
errors = list()
for i in range(200, 1000, 25):
    # k-fold cross validation evaluation of xgboost model
    #2-8 for max depth
    #shrinkage learning rate
    params = {'n_estimators': i, 'max_depth': 3, 'learning_rate': .01, 'loss': 'deviance'}
    clf = ensemble.GradientBoostingClassifier(**params)

    # CV model
    kfold = KFold(n_splits=5, random_state=7)
    foldresults.append(cross_val_score(clf, X_train, y_train, cv=kfold))
    clf.fit(X_train, y_train)
    predict_train = clf.predict(X_train)
    predict_test = clf.predict(X_test)

    # Accuracy tables.
    table_train = pd.crosstab(y_train, predict_train, margins=True)
    table_test = pd.crosstab(y_test, predict_test, margins=True)

    t1 = table_train.loc[0.0,1.0] / table_train.loc['All','All']
    t2 = table_train.loc[1.0,0.0] / table_train.loc['All','All']
    t3 = table_test.loc[0.0,1.0]/table_test.loc['All','All']
    t4 = table_test.loc[1.0,0.0]/table_test.loc['All','All']
    train_ti.append(t1)
    train_tii.append(t2)

    test_ti.append(t3)
    test_tii.append(t4)
    e = ((t1 + t2 + t3 + t4) / 4.0)
    errors.append(e)
```

So the first thing to check is the total error.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L5%20total%20error.png) 

It goes down pretty steadily, so the total accuracy is improving.  But what is the trade off?

It appears the increase in accuracy is the trade off between type 2 errors and type 1, with false positives increasing and false negatives decreasing.  Interestingly this is between both training and test sets.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L5%20type%20error.png)

Following my mentor's guidance, I make another loop this time to find the optimal N with the optimal depth.

```python
train_tik = list()
train_tiik = list()
test_tik = list()
test_tiik = list()
errorsk = list()
for i in range(0, 50):
    esti = (i + 1) * 50 
    train_tik.append(list())
    train_tiik.append(list())

    test_tik.append(list())
    test_tiik.append(list())
    errorsk.append(list())
    for k in range(0, 3):
        max = (k + 1) * 3
        # k-fold cross validation evaluation of xgboost model
        #2-8 for max depth
        #shrinkage learning rate
        params = {'n_estimators': esti, 'max_depth': max, 'learning_rate': .01, 'loss': 'deviance'}
        clf = ensemble.GradientBoostingClassifier(**params)

        # CV model
        kfold = KFold(n_splits=5, random_state=7)
        foldresults.append(cross_val_score(clf, X_train, y_train, cv=kfold))
        clf.fit(X_train, y_train)
        predict_train = clf.predict(X_train)
        predict_test = clf.predict(X_test)

        # Accuracy tables.
        table_train = pd.crosstab(y_train, predict_train, margins=True)
        table_test = pd.crosstab(y_test, predict_test, margins=True)

        t1 = table_train.loc[0.0,1.0] / table_train.loc['All','All']
        t2 = table_train.loc[1.0,0.0] / table_train.loc['All','All']
        t3 = table_test.loc[0.0,1.0]/table_test.loc['All','All']
        t4 = table_test.loc[1.0,0.0]/table_test.loc['All','All']
        train_tik[i].append(t1)
        train_tiik[i].append(t2)

        test_tik[i].append(t3)
        test_tiik[i].append(t4)
        e = ((t1 + t2 + t3 + t4) / 4.0)
        errorsk[i].append(e)
```
For brevity, I skip some of the values.  This still takes the better part of an evening to run.  I chart the total accuracy against both N and different depths.

I try depths of 3, 6 and 9.  It appears that 9 does really well with the values reaching an a plateau around 1550.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L5%20n_depth.png)

When I search for the minimum error with 9 trees, I get an N of 1600.  Running the tree with 1600 estimators at a depth of 9 yields this error rate:
Training set accuracy:
Percent Type I errors: 0.0
Percent Type II errors: 0.0006819421713038735

Test set accuracy:
Percent Type I errors: 0.10797546012269939
Percent Type II errors: 0.17914110429447852

This looks much better but all this work came at a small gain.

At 1600 N with 9 max depth I have an accuracy of Accuracy: 73.24% (2.57%)

Compare this with the exercise's settings:
```python
# k-fold cross validation evaluation of xgboost model
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score

params = {'n_estimators': 500,
          'max_depth': 2,
          'loss': 'deviance'}
clf = ensemble.GradientBoostingClassifier(**params)

# CV model
kfold = KFold(n_splits=10, random_state=7)
results = cross_val_score(clf, X_train, y_train, cv=kfold)
print("Accuracy: %.2f%% (%.2f%%)" % (results.mean()*100, results.std()*100))
```

Accuracy: 75.49% (2.48%)

We are looking at a difference of about 2%.  Further refinement can be done around 1400-1700 trees with different depths to find a better minimum error rate.