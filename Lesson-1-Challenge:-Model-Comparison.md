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

First thing to do is to normalize the features.
```python
from sklearn import neighbors
from sklearn import preprocessing

#Normalize the data
x = df[['Population', 'Murder', 'Robbery']].values #returns a numpy array
min_max_scaler = preprocessing.MinMaxScaler()
x_scaled = min_max_scaler.fit_transform(x)
df3 = pd.DataFrame(x_scaled) #Replace df with normalized values
df3.rename(columns={0: 'Population', 1: 'Murder', 2: 'Robbery'}, inplace=True)

knn = neighbors.KNeighborsRegressor(n_neighbors=6, weights='distance')
X = df3['Murder'].values.reshape(-1, 1)
Y = df3['Population'].values.reshape(-1, 1)
knn.fit(X, Y)
```

We can compare their accuracy:
```python
score_w = cross_val_score(model, X, Y, cv=5)
print("Linear Accuracy: %0.2f (+/- %0.2f)" % (score_w.mean(), score_w.std() * 2))
#Linear Accuracy: 0.55 (+/- 0.30)

score_w = cross_val_score(knn, X, Y, cv=5)
print("KNN Weighted Accuracy: %0.2f (+/- %0.2f)" % (score_w.mean(), score_w.std() * 2))
#Weighted Accuracy: 0.57 (+/- 0.36)
```

KNN has a greater weighted accuracy, because it can account for the high variance in the lower ranges.  We both know that robbery and murder are positively correlated with population because in general cities with more people have more crime overall.  If we were to limit the data beyond the initial values that have high variance (small cities may have lots of crime or none at all) I would expect linear regression to do better.  If we had data that was not so strongly correlated then we should see KNN doing better.
