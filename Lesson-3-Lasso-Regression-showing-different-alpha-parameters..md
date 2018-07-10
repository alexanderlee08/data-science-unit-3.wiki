Here is the code.  I then chart the relationship of a changing alpha on a plot to the accuracy.

```python
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
import math
import seaborn as sns
import sklearn
from sklearn import linear_model
from sklearn import preprocessing
from sklearn.model_selection import cross_val_score
%matplotlib inline
sns.set_style('white')

# Load the data again. Keep air quality data, drop the index column
# and any missing data columns.
df = pd.read_csv(
    'https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/Default.csv'
).iloc[:,1:].dropna()

# Recode strings to numeric.
df['default'] = np.where(df['default']=='Yes', 1, 0)
df['student'] = np.where(df['student']=='Yes', 1, 0)
names = df.columns
df = pd.DataFrame(preprocessing.scale(df), columns=names)

# Define the training and test sizes.
trainsize = int(df.shape[0] / 2)
df_test = df.iloc[trainsize:, :].copy()
df_train = df.iloc[:trainsize, :].copy()

Y_train = df_train['income'].values.reshape(-1, 1)
X_train = df_train.loc[:, ~(df_train.columns).isin(['income'])]

# Make some new features to capture potential quadratic and cubic
# relationships between solar radiation and day or temperature.
df_train['balance_student'] = df_train['balance'] * df_train['student']
df_train['balance_default'] = df_train['balance'] * df_train['default']
df_train['student_default'] = df_train['student'] * df_train['default']
df_train['balance_sqrt'] = (df_train['balance'] + 100) ** .5
df_train['balance2'] = (df_train['balance'] + 100) ** 2
df_train['balance3'] = (df_train['balance'] + 100) ** 3

X_train2 = df_train.loc[:, ~(df_train.columns).isin(['income'])]

# Test the simpler model with smaller coefficients.
Y_test = df_test['income'].values.reshape(-1, 1)
X_test = df_test.loc[:, ~(df_test.columns).isin(['income'])]

# Test the more complex model with larger coefficients.
df_test['balance_student'] = df_test['balance'] * df_test['student']
df_test['balance_default'] = df_test['balance'] * df_test['default']
df_test['student_default'] = df_test['student'] * df_test['default']
df_test['balance_sqrt'] = (df_test['balance'] + 100) ** .5
df_test['balance2'] = (df_test['balance'] + 100) ** 2
df_test['balance3'] = (df_test['balance'] + 100) ** 3
X_test2 = df_test.loc[:, ~(df_test.columns).isin(['income'])]

alpha1 = 0
best_score1 = 0
bigscore1 = []
params1 = []
# Small number of parameters.
for i in range(0, 1000):
    alpha = i / 1000
    lass = linear_model.Lasso(alpha = alpha)
    lassfit = lass.fit(X_train, Y_train)
#print('R² for the model with few features:')
#print(lass.score(X_train, Y_train))
    origparams = np.append(lassfit.coef_, lassfit.intercept_)
#print('\nParameter estimates for the model with few features:')
#print(origparams)
    this_score = np.mean(cross_val_score(lassfit, X_test, Y_test, cv=5))
    bigscore1.append(this_score)
    params1.append(origparams)
    #print(origparams)
    if (this_score > best_score1):
            alpha1 = i
            best_score1 = this_score

alpha2 = 0
best_score2 = 0
bigscore2 = []
params2 = []
# Large number of parameters.
for i in range(0, 1000):
    alpha = i / 1000
    lassBig = linear_model.Lasso(alpha = alpha)
    lassBig = lass.fit(X_train2, Y_train)
#print('R² for the model with few features:')
#print(lass.score(X_train, Y_train))
    origparams = np.append(lassBig.coef_, lassBig.intercept_)
#print('\nParameter estimates for the model with few features:')
#print(origparams)
    this_score = np.mean(cross_val_score(lassBig, X_test2, Y_test, cv=5))
    bigscore2.append(this_score)
    params2.append(origparams)
    #print(origparams)
    if (this_score > best_score2):
            alpha2 = i
            best_score2 = this_score

print(str(best_score1) + " " + str(alpha1 / 1000) + " " + str(params1[i]))

print(str(best_score2) + " " + str(alpha2 / 1000) + " " + str(params2[i]))

#results
0.5634053049523713 0.007 [-0.         -0.         -0.          0.00400056]
0.018437585973324965 0.0 [ 0.00000000e+00 -0.00000000e+00  0.00000000e+00 -0.00000000e+00
  0.00000000e+00 -0.00000000e+00  0.00000000e+00  0.00000000e+00
 -5.42632651e-06  5.43049790e+00]
```

I note that the lasso with lots of columns doesn't yield any significant accuracy; in fact having all of the additional columns seems to confuse the algorithm since it throws out all the significant data.

So I am only charting the original features.

```python
plt.plot(bigscore1)
plt.xlabel('lambda')
#plt.xticks(np.arange(min(0), max(1000), .5))
plt.xticks([1, 250, 500, 750, 1000], ['0.0', '.25', '0.5', '.75', '1.0'])
plt.ylabel('accuracy')
plt.title('Lasso with few columns')
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20lasso%20plot.png)

I cycle through all the alpha between 0 and 1 in increments of 1/1000.

Here we see that the accuracy drops as alpha starts to throw out features that are highly relevant. As found with the algorithm above, the accuracy is highest at 0.5634053049523713 with .0007 as the alpha parameter.