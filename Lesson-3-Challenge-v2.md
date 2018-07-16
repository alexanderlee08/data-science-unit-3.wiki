I try all three algorithms again, this time trying to cross validate

#Vanilla Regression
Here is a sample of the code.

```python
from sklearn import linear_model

alpha = 0
score = []
params = []
tolerance = 0
scoring = 'neg_log_loss'
best_score = 0
this = 0
    
for k in range(1, 100):
    tol = 0.005 * k
    kfold = model_selection.KFold(n_splits=10, random_state=7)
    model = LogisticRegression(tol = tol)
    #scoring = 'roc_auc'
    results = model_selection.cross_val_score(model, X_statsmod, t_Y, cv=kfold, scoring=scoring)
    #print("Logloss: " + str((np.mean(results))) + ", " + str(np.std(results)))
    this_score = np.mean(results)
    score.append(np.mean(results))
    if (this_score < best_score):
        best_score = this_score
        this = k - 1
```
I tried this with two different evaluation critiera.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Vanilla_neg_log.png)

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L3%20Challenge%20Vanilla_roc.png)

It looks as though roc auc gives the best accuracy at .002 tolerance.


# Ridge Regression
```python
from sklearn import linear_model

alpha = 0
score = []
params = []
tolerance = 0
scoring = 'roc_auc'
for i in range(0, 100):
    alpha1 = i / 100
    score.append(list())
    for k in range(0, 100):
        tol = k / 100
        small_ridge = linear_model.Ridge(alpha= alpha1, tol = tol).fit(t_X, t_Y)
        this_score = cross_val_score(small_ridge, v_X, v_Y, cv=5, scoring = scoring)
        origparams = small_ridge.coef_[0]
        params.append(origparams)
        score[i].append(this_score)
        if (abs(np.mean(this_score)) > best_score):
            alpha = i
            tolerance = k
            best_score = abs(np.mean(this_score))

#print(str(np.mean(score[alpha])) + " " + str(np.std(score[alpha])) + " alpha: " + str(alpha / 1000) + ", tolerance: " + str(tolerance) + " " + str(params[alpha]))
```

This incorrectly yields me a tolerance of zero.
0.8206802721088435 0.11682366818378553 alpha: 0.0, tolerance: 0.0 8.334059085659646e-06

The same happens for lasso.

```python
from sklearn import linear_model

best_score3 = 0
alpha3 = 0
bigscore3 = []
params1 = []
tolerance = 0
scoring = 'roc_auc'
for i in range(0, 100):
    alpha1 = i / 100
    bigscore3.append(list())
    for k in range(0, 100):
        tol = k / 100
        lass = linear_model.Lasso(alpha = alpha, max_iter = 1000, tol = tol)
        lassfit = lass.fit(t_X, t_Y)
        origparams = np.append(lassfit.coef_, lassfit.intercept_)
        this_score = cross_val_score(lassfit, v_X, v_Y, cv=5)
        bigscore3[i].append(this_score)
        params1.append(origparams)
        if (abs(np.mean(this_score)) > best_score3):
                alpha3 = i
                best_score3 = abs(np.mean(this_score))
                tolerance = k

```

This also yields me a lambda of zero but a tolerance of .39

0.24390894149208542 0.20514483013022447 alpha: 0.0, tolerance: 0.33 [ 2.59607432e-06 -8.35201392e-04 -5.76175962e-02  5.45951936e-04
  3.25756845e-04  4.26850056e-04  1.70274973e-03 -2.54655773e-04
 -5.06547272e-03  2.95913800e-01]

I feel like I am misunderstanding something.  Can I get some feedback please?

