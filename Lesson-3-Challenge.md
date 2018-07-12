I'm supposed to use the NY 2013 FBI crime data to model three models: vanilla logical regression, ridge regression and lasso regression.

Initially I ran through all algorithms, looking to run them on a binary variable of my creating.  I chose rape_legacy because of rape and arson columns, which were sparse, rape_legacy would have the most difference.  I assumed that picking a sparse variable might highlight differences between other columns.

I ran the code successfully on each algorithm. What I got was very strange.

# Initial data-engineering, which is all the same
```python
get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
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
df['Rape_binary'] = df['Rape_legacy'].apply(lambda x: 1 if x > 0 else 0)
df.fillna(0)

df.drop(['Rape_revised'], 1, inplace=True)
df.drop(['Rape_legacy'], 1, inplace=True)
df.drop(['Arson'], 1, inplace=True)
#df.drop(['City'], 1, inplace=True)
df_c = df[df.index % 5 != 0].copy(deep=True)
df_v = df[df.index % 5 == 0].copy(deep=True)

t_X = df_c.loc[:, ~(df_c.columns).isin(['Rape_binary'])]
t_Y = df_c['Rape_binary']

v_X = df_v.loc[:, ~(df_v.columns).isin(['Rape_binary'])]
v_Y = df_v['Rape_binary']
```

From this point on, each algorithm differs in its syntax and whether or not it can run cross_val.  (Apparently, vanilla logistical regression cannot... but I guess I wrote a manual version of that somewhere..., which for time constraints I will refrain from implementing)

# Vanilla Logical Regression
```python
# Declare predictors.
X_statsmod = t_X[['Population', 'Violent_crime', 'Murder', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft', 'Motor_vehicle_theft']]

# The Statsmodels formulation requires a column with constant value 1 that
# will act as the intercept.
X_statsmod['intercept'] = 1

# Declare and fit the model.
logit = sm.Logit(t_Y, X_statsmod)
#result = logit.fit(method='bfgs')
result = logit.fit(method='nm')

# Lots of information about the model and its coefficients, but the
# accuracy rate for predictions is missing.
print(result.summary())

# Calculate accuracy. First, get probability that each row will be admitted.
pred_statsmod = result.predict(X_statsmod)

# Code admission as 1 if probability is greater than .5.
pred_y_statsmod = np.where(pred_statsmod < .5, 0, 1)

# Accuracy table.
table = pd.crosstab(t_Y, pred_y_statsmod)

print('\n Accuracy by admission status')
print(table)

#results:
Warning: Maximum number of iterations has been exceeded.
                           Logit Regression Results                           
==============================================================================
Dep. Variable:            Rape_binary   No. Observations:                  278
Model:                          Logit   Df Residuals:                      269
Method:                           MLE   Df Model:                            8
Date:                Wed, 11 Jul 2018   Pseudo R-squ.:                 0.06210
Time:                        16:03:56   Log-Likelihood:                -177.14
converged:                      False   LL-Null:                       -188.87
                                        LLR p-value:                  0.002825
=======================================================================================
                          coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------
Population           4.084e-06   1.62e-05      0.252      0.801   -2.77e-05    3.59e-05
Violent_crime       -8.471e-05      0.072     -0.001      0.999      -0.142       0.141
Murder              -4.715e-06      0.285  -1.66e-05      1.000      -0.558       0.558
Robbery                 0.0001      0.072      0.001      0.999      -0.142       0.142
Aggrevated_assault  -1.501e-05      0.079     -0.000      1.000      -0.154       0.154
Property_crime          0.0006    2.6e+04   2.26e-08      1.000    -5.1e+04     5.1e+04
Burglary                0.0003    2.6e+04   9.72e-09      1.000    -5.1e+04     5.1e+04
Larceny_theft           0.0004    2.6e+04   1.58e-08      1.000    -5.1e+04     5.1e+04
Motor_vehicle_theft    -0.0006    2.6e+04  -2.41e-08      1.000    -5.1e+04     5.1e+04
intercept              -0.0003      0.166     -0.002      0.999      -0.325       0.324
=======================================================================================

 Accuracy by admission status
col_0          1
Rape_binary     
0            162
1            116
```

The accuracy was exact.  I recalled this logistic regression will not throw out rows, and count everything.  I was curious as to whether or not the outlier NYC would influence the accuracy.  

As it turns out running the above yields the same accurate response.

```python
Warning: Maximum number of iterations has been exceeded.
                           Logit Regression Results                           
==============================================================================
Dep. Variable:            Rape_binary   No. Observations:                  277
Model:                          Logit   Df Residuals:                      268
Method:                           MLE   Df Model:                            8
Date:                Wed, 11 Jul 2018   Pseudo R-squ.:                 0.05772
Time:                        15:40:29   Log-Likelihood:                -177.14
converged:                      False   LL-Null:                       -188.00
                                        LLR p-value:                  0.005496
=======================================================================================
                          coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------
Population           4.084e-06   1.62e-05      0.252      0.801   -2.77e-05    3.59e-05
Violent_crime       -8.471e-05      0.072     -0.001      0.999      -0.142       0.141
Murder              -4.715e-06      0.285  -1.66e-05      1.000      -0.558       0.558
Robbery                 0.0001      0.072      0.001      0.999      -0.142       0.142
Aggrevated_assault  -1.501e-05      0.079     -0.000      1.000      -0.154       0.154
Property_crime          0.0006   2.62e+04   2.25e-08      1.000   -5.14e+04    5.14e+04
Burglary                0.0003   2.62e+04   9.65e-09      1.000   -5.14e+04    5.14e+04
Larceny_theft           0.0004   2.62e+04   1.57e-08      1.000   -5.14e+04    5.14e+04
Motor_vehicle_theft    -0.0006   2.62e+04  -2.39e-08      1.000   -5.14e+04    5.14e+04
intercept              -0.0003      0.166     -0.002      0.999      -0.325       0.324
=======================================================================================

 Accuracy by admission status
col_0          1
Rape_binary     
0            162
1            115
```

This is expected because this data is actually easy to predict logically.  When I was processing this data before with numeric regression, drawing a fit line was actually pretty difficult because the outlier NY would determine a strong numeric regression that would be inaccurate for the values around the origin.  

What makes logical regression easier is that there is a hard cut.  Since rape, like all crime, is more likely at increases in population, the data would suggest a threshold for when rape switches truth value.

For this reason, vanilla logicistic regression should be very accurate.  Changes in an outlier like NYC would not effect the data at all, but from the predictions you can see there is a single difference in the true value for rape, which would be NYC.

I also see the coefficients are all pretty much the same, perhaps because the threshold between true and false is so consistent.  Most of the numeric data seems to have the same standard deviation.  I don't know how this is calculated but I suppose it reflects the strongly correlated data, since when one crime is done, so is another. So these crimes must have very similar patterns.

First thing we notice is that the results are only 100% predicting positives, so it must not be very accurate.  Additionally, this is only from the test data.  When we run it on the validation data on a limited set of columns, say, Population, Murder and Violent_crime we get:

```python
array([[ 0, 42],
       [ 0, 28]])
```

Which is still a prediction of all positives.  Compared with the actual data, the % true should only be 40%.  But when we run only Murder and Violent_crime we should get improved results, since Vanilla Logistic regression should not get confused with the wildly varying population data.

Below is the code

```python
# Declare predictors.
X_statsmod = t_X[['Violent_crime', 'Murder']]
X_statstest = v_X[['Violent_crime', 'Murder']]
X_statstest['intercept'] = 1

# The Statsmodels formulation requires a column with constant value 1 that
# will act as the intercept.
X_statsmod['intercept'] = 1

# Declare and fit the model.
logit = sm.Logit(t_Y, X_statsmod)
#result = logit.fit(method='bfgs')
result = logit.fit(method='nm')

# Lots of information about the model and its coefficients, but the
# accuracy rate for predictions is missing.
print(result.summary())

# Calculate accuracy. First, get probability that each row will be admitted.
pred_statsmod = result.predict(X_statstest)

# Code admission as 1 if probability is greater than .5.
pred_y_statsmod = np.where(pred_statsmod < .5, 0, 1)

# Accuracy table.
plt.hist(v_Y, alpha=.5)
plt.hist(pred_y_statsmod, alpha=.5)
print(np.mean(pred_y_statsmod))
print(np.mean(v_Y))
#print(np.mean(cross_val_score(result, v_X, v_Y, cv=5)  ))
confusion_matrix(v_Y, pred_y_statsmod, labels=None, sample_weight=None)

#results
Warning: Maximum number of iterations has been exceeded.
                           Logit Regression Results                           
==============================================================================
Dep. Variable:            Rape_binary   No. Observations:                  278
Model:                          Logit   Df Residuals:                      275
Method:                           MLE   Df Model:                            2
Date:                Wed, 11 Jul 2018   Pseudo R-squ.:                  0.1252
Time:                        21:53:14   Log-Likelihood:                -165.22
converged:                      False   LL-Null:                       -188.87
                                        LLR p-value:                 5.370e-11
=================================================================================
                    coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------
Violent_crime     0.0427      0.012      3.614      0.000       0.020       0.066
Murder            0.0054      0.443      0.012      0.990      -0.863       0.874
intercept        -0.0416      0.163     -0.255      0.798      -0.361       0.278
=================================================================================
0.8428571428571429
0.4

#results for confusion matrix
array([[11, 31],
       [ 0, 28]])
```

Again, the % true should be 40% but we get 84.28571428571429%, so there is overfitting happening.  We can see that with this chart, showing that the prediction is twice what it should be for true.

```python
plt.hist(v_Y, alpha=.5, label='Actual')
plt.hist(pred_y_statsmod, alpha=.5, label='Predicted')
plt.xticks([0,1])
plt.xlabel('Truth Value')
plt.ylabel('Number of Predictions')
plt.title('Vanilla Ridge Regression on Validation Data')
plt.legend()
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Vanilla.png)

Recall that Murder and Violent_crime were the most correlated with Population.  What would be the appropriate features to predict rape?

We can correlate all the rows to the values of there having been rape.

```python
df.groupby('Rape_binary').mean()

Population	Violent_crime	Murder	Robbery	Aggrevated_assault	Property_crime	Burglary	Larceny_theft	Motor_vehicle_theft
Rape_binary									
0	7063.004902	4.828431	0.044118	1.308824	3.47549	103.274510	14.617647	86.421569	2.235294
1	86751.687500	480.347222	3.722222	174.326389	288.12500	1769.159722	268.527778	1417.027778	83.604167
```

Since these numbers are all over the place, we should normalize them in order to compare.

```python
from sklearn import preprocessing

x = ny.values #returns a numpy array
min_max_scaler = preprocessing.MinMaxScaler()
x_scaled = min_max_scaler.fit_transform(x)
ny_norm = pd.DataFrame(x_scaled, columns=ny.columns)

ny_norm.groupby('Rape_binary').mean()
#results
Population	Violent_crime	Murder	Robbery	Aggrevated_assault	Property_crime	Burglary	Larceny_theft	Motor_vehicle_theft
Rape_binary									
0.0	0.025311	0.001486	0.000939	0.000990	0.002003	0.008268	0.004227	0.010701	0.002336
1.0	0.108874	0.036129	0.029906	0.031384	0.039189	0.063144	0.044615	0.074572	0.033650
```

From this it looks like the predictors of the presence of rape are related to Property_crime and Larceny_theft.  Running the code above yields

```python
Warning: Maximum number of iterations has been exceeded.
                           Logit Regression Results                           
==============================================================================
Dep. Variable:            Rape_binary   No. Observations:                  278
Model:                          Logit   Df Residuals:                      275
Method:                           MLE   Df Model:                            2
Date:                Wed, 11 Jul 2018   Pseudo R-squ.:                 0.08838
Time:                        22:58:17   Log-Likelihood:                -172.18
converged:                      False   LL-Null:                       -188.87
                                        LLR p-value:                 5.629e-08
=================================================================================
                    coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------
Burglary          0.0178      0.007      2.536      0.011       0.004       0.032
Larceny_theft    -0.0008      0.001     -0.792      0.428      -0.003       0.001
intercept        -0.0092      0.162     -0.057      0.954      -0.326       0.307
=================================================================================
0.9285714285714286
0.4

#confusion matrix
array([[ 5, 37],
       [ 0, 28]])
```

So this is even worse at 90.9285714285714286%.  There might be overlap between these variables since I do not know if a crime is classified under one category or under multiple.  Given that the Murder and Violent_crimes came up as the most efficient way to describe Population, perhaps that these two variables carry the most different information.  But to find the best the most assured way would be to go through all the combinations.

At present, 84% is twice the predictions there should be.

# Ridge Regression
```python
alpha = 0
score = []
best_score = 0
params = []
for i in range(0, 1000):
    alpha1 = i / 1000
    ridgeregr = linear_model.Ridge(alpha= alpha1, fit_intercept=False, max_iter = 2000) 
    small_ridge = ridgeregr.fit(t_X, t_Y)
    this_score = np.mean(cross_val_score(small_ridge, v_X, v_Y, cv=5))
    origparams = small_ridge.coef_[0]
    params.append(origparams)
    score.append(this_score)
    if (this_score < best_score):
            alpha = i
            best_score = this_score
```

Since we can run cross val, we can compare whether or not NYC will make a difference on the results.  I guess this data set is good because its rigidity and predictability with a strong correlation of its features allows for comparision in how all three algorithms act.  In some sense, making any of the numeric variables binary will depend on what cut is made (for instance, Murder can be true if > 5000 and false if < 5001).

What I would expect though is that because NYC is an outlier, it will not have much influence since ridge regression will not count NYC's values so much since it is so much farther from all other cities in all values.

```python
print(str(best_score) + " " + str(alpha / 1000) + " " + str(params[alpha]))

#results with NYC
-5.413995662982459 0.001 1.595467579240204e-05

#results with NO NYC
-5.413995662982459 0.001 1.5968821457806508e-05
```

So you see that the values are negatively correlated.  And perhaps because all the values except NYC are so close together, we see that the values are very similar with small differences reflecting NY's influence.

I have no idea why the cross validation mean is instead of being between 0 and 1.  So I chart the accuracy of the cross validation mean to see if a change in alpha will do anything, for including NYC.

```python
#with NYC 
plt.plot(score)
plt.title('Ridge Regression /w NYC')
plt.ylabel('Accuracy')
plt.xlabel('Varying Alpha')
plt.xticks([1, 250, 500, 750, 1000], ['0.0', '.25', '0.5', '.75', '1.0'])
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Ridge%20Regression_ny.png)

It looks like ridge regression at extreme alpha is prone to overfitting, either it does not allow enough variance or it is too biased.  I am not sure if the cross validation is doing anything funky or if the model is getting very confused between the multicolinear features.  Also true to ridge regression, the outlier for NY doesn't seem to effect the curve very much.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Ridge%20Regression_wo_ny.png)

For comparison there doesn't seem much difference, except that this algorithm doesn't seem able to be able to make sense of the multicolinearity.

In order to make this a successful exercise, and since it is very open in terms of what results I am supposed to predict, just for fun I decided to try ridge regression with only three variables and then two variables, first population, murder and violent crime and then murder and violent crime.

I get these charts: 

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Ridge%20Regression_ny_limited3.png)

The accuracy is really dismal.  I have no idea why it is so off.  But even with the weighted penalty, Ridge Regression still shows a wider range for the population difference (which is a greater variance than murder or violent crime).  Without population, Ridge Regression shows a smaller variation, reflecting what the data has.

I am wondering if perhaps the lower threshold of values is what is throwing off the model, that some small towns have a rape and some do not.

To test this I produce another Ridge Regression model, this time to show the binary value as being true if the population is above 19999 and false if the population is below 20000.

I get these results: -3.1119450919991425 0.0 0.019921551049755872 so the accuracy is still very low, but it is basically the least squares since alpha is 0.0.  Without population, the other multicolinear features have equal weight.

Either way Ridge Regression does not seem to be the algorithm to use since it cannot sort out the multicolinearity.

# Lasso Regression

Lasso should get us to at least the relevant features.

I run the following code twice to see what if the outlier NYC does anything.

```python
alpha = 0
score = []
best_score = 0
params = []
for i in range(0, 1000):
    alpha1 = i / 1000
    ridgeregr = linear_model.Ridge(alpha= alpha1, fit_intercept=False, max_iter = 2000) 
    small_ridge = ridgeregr.fit(t_X, t_Y)
    this_score = np.mean(cross_val_score(small_ridge, v_X, v_Y, cv=5))
    origparams = small_ridge.coef_[0]
    params.append(origparams)
    score.append(this_score)
    if (this_score < best_score):
            alpha = i
            best_score = this_score

print(str(best_score) + " " + str(alpha / 1000) + " " + str(params[alpha]))

#results with NYC
0.20906407544022257 0.39 [ 2.11687171e-06 -8.53149056e-04 -0.00000000e+00 -3.82319675e-04
  1.66300527e-04  3.93701465e-04  7.30387633e-04 -8.86288158e-05
 -3.74875993e-03  3.04770320e-01]

#results w/o NYC
0.2090640754402225 0.39 [ 2.11687171e-06 -8.53149056e-04 -0.00000000e+00 -3.82319675e-04
  1.66300527e-04  3.93701465e-04  7.30387633e-04 -8.86288158e-05
 -3.74875993e-03  3.04770320e-01]
```

Lasso seems to have ignored NYC completely.  When I chart the two means of the cross evaluations across lambda values, they overlap so as to be indistinguishable.

```python
plt.hist(bigscore1, label='w/ NYC', alpha=.5)
plt.hist(bigscore3, label='w/o NYC', alpha=.5)
plt.legend()
plt.title('Lasso Regression with varying lambda values')
plt.xlabel('Varying Accuracy Values')
plt.ylabel('Number of hits')
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Lasso%20overlap%20all%2C%20no-nycv2.png)

It turns out that the distribution is pretty much exactly the same as well, so we can show just one.

```python
plt.plot(bigscore1)
plt.title('Lasso Regression Plot')
plt.xlabel('Varying Lambda Values')
plt.ylabel('Accuracy')
plt.xticks([1, 250, 500, 750, 1000], ['0.0', '.25', '0.5', '.75', '1.0'])
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Lasso%20distribution.png)

To Lasso's credit, it is able to get rid of the multicolinear features with a stricter lambda value, in order to have a higher accuracy.

When I try restricting the features Lasso has to work with to Murder and Violent crime, its accuracy only gets worse because it starts off optimized.  The accuracy is inverted because it is negatively correlated.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Lasso%20distribution%202%20var.png)

# Conclusion

At this point it looks like Lasso Regression beats Ridge Regression because Ridge Regression's weighted outliers don't seem to be able to combat the complexity of multicolinearity.

Lasso also beats Vanilla Logistic Regression.  Again, avoiding the confusion in the multicolinearity seems to be key.
