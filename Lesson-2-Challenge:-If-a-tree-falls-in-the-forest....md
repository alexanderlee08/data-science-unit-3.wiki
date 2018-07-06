Since the project is to make the best random forest and a decision tree model of the same thing and compare, I figure, since I already have a good random forest from the previous exercise, I would make a decision tree of the same data.  This way all that time spent on the previous lesson goes into this one as well.

Below is the code I wrote for making a good decision tree.  I correlate all the rows and then run through the rows, saving the best configuration.  

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
from sklearn import ensemble
from sklearn.model_selection import cross_val_score
from sklearn import tree

# Replace the path with the correct path for your data.
y2015 = pd.read_csv(
    'https://www.dropbox.com/s/0so14yudedjmm5m/LoanStats3d.csv?dl=1',
    skipinitialspace=True,
    header=1
)

# Convert ID and Interest Rate to numeric.
y2015['id'] = pd.to_numeric(y2015['id'], errors='coerce')
y2015['int_rate'] = pd.to_numeric(y2015['int_rate'].str.strip('%'), errors='coerce')

# Drop other columns with many unique variables
y2015.drop(['url', 'emp_title', 'zip_code', 'earliest_cr_line', 'revol_util',
            'sub_grade', 'addr_state', 'desc'], 1, inplace=True)

y2015 = y2015[:-2]

import math

y2015.fillna(0)
srows = []
yrows = []
for i, row in enumerate(y2015.columns):
    xrows = []
    if (y2015[row].dtype != object):
#Here, we know that this row is numeric, so we go ahead and construct a mean correlated value.
        for i2, row2 in enumerate(y2015.columns):
            if ((row2 != row) & (y2015[row2].dtype != object)):
                notnan = y2015[row].corr(y2015[row2])
                if (not math.isnan(notnan)):
                    xrows.append(notnan)
        yrows.append([np.mean(xrows), row])
    else:
#If it is a string, we want to know how many unique values are in it.
        srows.append([len(y2015[row].unique()), row])

results2 = [i[1] for i in sorted(yrows)]
results3 = [i[1] for i in sorted(srows)]

#with these results we can recombine them.
results4 = results2 + results3

t = y2015[y2015.index % 5 != 0].copy(deep=True)
v = y2015[y2015.index % 5 == 0].copy(deep=True) 

t_X = t.drop('loan_status', 1)
t_Y = t['loan_status']

v_X = v.drop('loan_status', 1)
v_Y = v['loan_status']

t_X = pd.get_dummies(t_X)
t_X2 = t_X.dropna(axis=1)

v_X = pd.get_dummies(v_X)
v_X2 = v_X.dropna(axis=1)

score = []
best_depth = []
column_list = []
string = ""
results4 = t_X2.columns
print(len(results4))
for i in np.arange(len(results4)):
    best_score = 0
    depth = 0
    for j in np.arange(4, 25, 1):
        d = j
        this_tree = tree.DecisionTreeClassifier(criterion='entropy', max_features=1, max_depth=j)
        this_tree.fit(t_X2, t_Y)
        this_score = np.mean(cross_val_score(this_tree, t_X2, t_Y, cv=5))
        if (this_score > best_score):
            depth = j
            best_score = this_score
    #decision_tree = tree.DecisionTreeClassifier(criterion='entropy', max_features=1, max_depth=best_score)
    #decision_tree.fit(t_X2, t_Y)
    #best_depth.append(depth)
    best_depth.append(depth)
    score.append(best_score)
    #t_X3 = t_X2.drop(results4[i], axis=1) 
    #score.append(np.mean(cross_val_score(decision_tree, t_X2, t_Y, cv=5)))
    print(str(len(t_X2.columns)) + " " + results4[i] + " " + str(score[i]) + " depth: " + str(depth))
    #column_list.append(t_X2.columns)
    t_X2 = t_X2.drop(results4[i], axis=1)
    if string != "":
        string += ", " + results4[i]
    else:
        string = results4[i]
    column_list.append(string)
```

It turns out that the last 42 of the highest data correlated columns had the best results at 0.9207870391061281.

Also, it turns out this result is highly variable, with accuracy as low as 74%.

```python
best_tree = tree.DecisionTreeClassifier(criterion='entropy', max_features=1, max_depth=24)
best_tree.fit(e_X2, t_Y)
best_score = np.mean(cross_val_score(best_tree, v_X2, v_Y, cv=5))
print(best_score)
#results
0.7354863668221389
```

This is not too important.  This exercise is about the time difference.  Here is the time it takes to run this model:

```python
import time
start_time = time.time()
best_tree = tree.DecisionTreeClassifier(criterion='entropy', max_features=1, max_depth=24)
best_tree.fit(e_X2, t_Y)
best_score = np.mean(cross_val_score(best_tree, v_X2, v_Y, cv=5))
print("--- %s seconds ---" % (time.time() - start_time))

#results
--- 3.0701937675476074 seconds ---
```

Comparing this to the best model of random forest...

```python
import time
start_time = time.time()
rfc = ensemble.RandomForestClassifier()
np.mean(cross_val_score(rfc, X2, Y, cv=10))
print("--- %s seconds ---" % (time.time() - start_time))

#results
--- 17.15786623954773 seconds ---
```

Clearly random forest takes much longer, but it does not variate in results at all.