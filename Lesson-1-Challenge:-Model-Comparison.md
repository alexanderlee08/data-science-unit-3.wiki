I would bet that OLS vs KNN would have different strengths/drawbacks.  OLS would be good for showing linear relationships, such as + in the independent variable is correlated with a consistent -/+ in the dependent variable.  KNN would be better for non-linear relations, such as when an independent variable is highly correlated with a dependent variable but there is no linear/vector relationship such that at any given change in the independent variable is correlated with a linear change in the dependent variable.

To simplify the examination, I will pick the NYC crime data and look at a correlation between population and murder.  From the analysis I've already done, this should be a strong linear relationship due to the outlier NYC, but given populations around 0-100,000 it may not be a linear relationship.  When compared with all the other potential features, murders and population are one of the least correlated relationships.  

Since this data is strongly linear overall, it will be more interesting to later limit the scope so as to see if nonlinear relationships bear better with KNN.

Setting up the context:
```python
get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model
import re
from scipy import stats
import statsmodels.formula.api as sm
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import cross_val_score

df = pd.read_csv("Google Drive/Python/U2 L5/FBIcrime.txt", skipfooter=3, skiprows=5, names=['City', 'Population', 'Violent_crime', 'Murder', 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft', 'Motor_vehicle_theft', 'Arson'], engine='python')

df['Violent_crime'] = df['Violent_crime'].apply(lambda x: int(x.replace(',', '')))
df['Robbery'] = df['Robbery'].apply(lambda x: int(x.replace(',', '')))
df['Population'] = df['Population'].apply(lambda x: int(x.replace(',', '')))
df['Burglary'] = df['Burglary'].apply(lambda x: int(x.replace(',', '')))
df['Larceny_theft'] = df['Larceny_theft'].apply(lambda x: int(x.replace(',', '')))
df['Rape_legacy'] = df['Rape_legacy'].apply(lambda x: int(x.replace(',', '')))
df['Property_crime'] = df['Property_crime'].apply(lambda x: int(x.replace(',', '')))
df['Aggrevated_assault'] = df['Aggrevated_assault'].apply(lambda x: int(x.replace(',', '')))
df['Motor_vehicle_theft'] = df['Motor_vehicle_theft'].apply(lambda x: int(x.replace(',', '')))
df['Rape_revised'] = df['Rape_revised'].fillna(0)
df['Arson'] = df['Arson'].fillna(0)
df = df[df.City != 'New York']
```

Now we create the two models and then we compare their charts.

Linear Regression:
```python
regr = linear_model.LinearRegression()
Y = df['Population'].values.reshape(-1, 1)
X = df['Murder'].values.reshape(-1, 1) # 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft']]
model = regr.fit(X, Y)
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

result = sm.ols(formula="Population ~ Murder", data=df).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))

#results
Coefficients: 
 [[5525.49160825]]

Intercept: 
 [12612.72842152]

R-squared:
0.572141922608175

R-squared:0.572141922608175

Adj R-squared:0.5709017542679088
```

Now KNN:
```python
from sklearn import neighbors

knn = neighbors.KNeighborsRegressor(n_neighbors=6, weights='distance')
X = df['Murder'].values.reshape(-1, 1)
Y = df['Population'].values.reshape(-1, 1)
knn.fit(X, Y)

# Set up our prediction line.
T = np.arange(0, max(df['Murder']), 0.1)[:, np.newaxis]

# Trailing underscores are a common convention for a prediction.
Y_ = knn.predict(T)
```

We can compare their accuracy:
```python
score_w = cross_val_score(model, X, Y, cv=5)
print("Linear Accuracy: %0.2f (+/- %0.2f)" % (score_w.mean(), score_w.std() * 2))
#Linear Accuracy: 0.42 (+/- 0.49)

score_w = cross_val_score(knn, X, Y, cv=5)
print("KNN Weighted Accuracy: %0.2f (+/- %0.2f)" % (score_w.mean(), score_w.std() * 2))
#KNN Weighted Accuracy: 0.27 (+/- 0.59)
```

Linear regression has a greater accuracy is to be expected overall since in general, the graph will have an overall positive rise.  This discounts the non-linear "noise" towards the lower left of the graph.  This is perhaps due to the fact that the model KNN is weighted, so that outliers to the top right are discounted as they are so far away.

```python
fig, ax = plt.subplots(nrows=1,ncols=2, figsize=(10,5))
plt.subplot(1,2,1)
plt.scatter(df['Murder'], df['Population'])
plt.xlabel("Murders")
plt.ylabel("Population")
axes = plt.gca()
x_vals = np.array(axes.get_xlim())
y_vals = 12612.72842152 + 5525.49160825 * x_vals
plt.plot(x_vals, y_vals, '--')
plt.title('Regression Line')

plt.subplot(1,2,2)
plt.scatter(X, Y, c='k', label='data')
plt.ylim(0,300000)
plt.xlabel("Murders")
plt.ylabel("Population")
plt.plot(T, Y_, c='g', label='prediction')
plt.title('K=6, Weighted')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L1%20models_pop_murder_weighted.png)

This trend is not unexpected since when looking at two highly correlated variables at .9889, we see the same kind of trend with the linear regression model doing well.

```python
regr = linear_model.LinearRegression()
Y = df['Motor_vehicle_theft'].values.reshape(-1, 1)
X = df['Robbery'].values.reshape(-1, 1) # 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft']]
model = regr.fit(X, Y)
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

result = sm.ols(formula="Motor_vehicle_theft ~ Robbery", data=df).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))

Coefficients: 
 [[0.70477294]]

Intercept: 
 [1.99252967]

R-squared:
0.9780131823475131

R-squared:0.9780131823475131

Adj R-squared:0.9779494524412741

from sklearn import neighbors

knn = neighbors.KNeighborsRegressor(n_neighbors=6, weights='distance')
X = df['Robbery'].values.reshape(-1, 1)
Y = df['Motor_vehicle_theft'].values.reshape(-1, 1)
knn.fit(X, Y)

# Set up our prediction line.
T = np.arange(0, max(df['Robbery']), 0.1)[:, np.newaxis]

# Trailing underscores are a common convention for a prediction.
Y_ = knn.predict(T)

fig, ax = plt.subplots(nrows=1,ncols=2, figsize=(10,5))
plt.subplot(1,2,1)
plt.scatter(X, Y)
plt.xlabel("Robbery")
plt.ylabel("Motor_vehicle_theft")
axes = plt.gca()
x_vals = np.array(axes.get_xlim())
y_vals = 1.99252967 + 0.70477294 * x_vals
plt.plot(x_vals, y_vals, '--')
plt.title('Regression Line')

plt.subplot(1,2,2)
plt.scatter(X, Y, c='k', label='data')
plt.ylim(0,1000)
plt.xlabel("Robbery")
plt.ylabel("Motor_vehicle_theft")
plt.plot(T, Y_, c='g', label='prediction')
plt.legend()
plt.title('K=6, Weighted')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L1%20models_mvt_robbery.png)

We can see their relative accuracies here:
Linear regression: Accuracy: 0.93 (+/- 0.11)
KNN: Weighted Accuracy: 0.74 (+/- 0.26)

Since my theory is that the overall linear relationship of the variables makes the linear regression algorithm so much more accurate, I'm going to run the same modeling as above, but on a narrowed scope for Population and Murder, since those two variables show a vertical relationship.

The additional line I will add in engineering the data is:
```python
df = df[df['Murder'] < 10]
```

Here is the code for running this new test:

```python
regr = linear_model.LinearRegression()
Y = df['Population'].values.reshape(-1, 1)
X = df['Murder'].values.reshape(-1, 1) # 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft']]
model = regr.fit(X, Y)
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

result = sm.ols(formula="Population ~ Murder", data=df).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))

#results:
Coefficients: 
 [[10939.70976262]]

Intercept: 
 [11323.65341506]

R-squared:
0.2987933995621246

R-squared:0.2987933995621245

Adj R-squared:0.2967370752206644

from sklearn import neighbors

knn = neighbors.KNeighborsRegressor(n_neighbors=6, weights='distance')
X = df['Murder'].values.reshape(-1, 1)
Y = df['Population'].values.reshape(-1, 1)
knn.fit(X, Y)

# Set up our prediction line.
T = np.arange(0, max(df['Murder']), 0.1)[:, np.newaxis]

# Trailing underscores are a common convention for a prediction.
Y_ = knn.predict(T)

fig, ax = plt.subplots(nrows=1,ncols=2, figsize=(10,5))
plt.subplot(1,2,1)
plt.scatter(df['Murder'], df['Population'])
plt.xlabel("Murders")
plt.ylabel("Population")
axes = plt.gca()
x_vals = np.array(axes.get_xlim())
y_vals = 12612.72842152 + 5525.49160825 * x_vals
plt.plot(x_vals, y_vals, '--')
plt.title('Regression Line')

plt.subplot(1,2,2)
plt.scatter(X, Y, c='k', label='data')
plt.ylim(0,300000)
plt.xlabel("Murders")
plt.ylabel("Population")
plt.plot(T, Y_, c='g', label='prediction')
plt.title('K=6, Weighted')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L1%20models_pop_murder_weighted_limited.png)

This is interesting since there are so many vertical columns, perhaps because murder is limited to only 10.  Additionally, since there is only one data point at 6 murders, with a high population, that seems to throw knn off.  Let's check their relative accuracies:


Linear Accuracy: 0.19 (+/- 0.40)

KNN Weighted Accuracy: 0.04 (+/- 0.34)

Again, the linear model is that much better, perhaps that one outlier at 6 is the problem.

When we run the same code again with the added restriction:

```python
df = df[(df['Murder'] < 10) & (df['Murder'] > 1)]
```

This is the resulting graph and accuracy:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L1%20models_pop_murder_weighted_limited_more.png)

KNN Weighted Accuracy: -3.62 (+/- 10.47)

Linear Accuracy: -4.78 (+/- 17.67)

In this case, KNN seems more accurate, although since it is a larger value than the linear accuracy... Here the value at 6 murders can be included by KNN but it throws off the the accuracy due to the rigidity of the linear regressions' calculations.
