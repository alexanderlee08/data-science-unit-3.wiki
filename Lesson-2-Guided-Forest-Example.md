Since the point of this drill is to get rid of as much data as possible.... pcas might be of consideration but finding them might be difficult... especially since they could be at a variety of correlations, and testing them would be arduous.  It would be easier to just throw out columns.  Since there is a threshold for a loop, it seems that the best would be to go through each column and throw it out and see if the correlation drops to below 90.

It's difficult to see the interrelation between so many columns.  So I decided to rank them based on their mean correlation.  From there, it would be easier to start throwing out less correlated columns first since they contain (potentially) the least information about the arrangement of all the values.

Now it's also arguable that a column that is highly correlated with too many columns contains redundant information.  But honestly, since it doesn't matter which column(s) are removed as long as we get rid of the redundant data, since our objective is to get rid of as much data as possible, let's start getting rid of the branches containing uncompressed difference first, rather than the columns that compress many branchs' information.  The branches that are uncompressed will take up more informational "space" than the trunk.

Of course, you can only run correlation between numbers.  (If the target column was numbers, I could also use a T-test instead of correlation (after normalizing everything) since t-test is for comparing how well one curve can describe another.)  So I separate out the row names into numbers and strings.

From this list, I then filter out the rows that contain numbers that are the least correlated.  Then I filter out the strings also, one by one to see when the cross valuation yields an accuracy that is as close as I can get to 90%.  I will sort the strings by least to most, and then see how close I can get to 90%.

Here is the code:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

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
```

From here we get to the custom code.

```python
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

X = y2015.drop('loan_status', 1)
Y = y2015['loan_status']
X = pd.get_dummies(X)
X2 = X.dropna(axis=1)

results4 = X2.columns
for i in np.arange(len(results4)):
    rfc = ensemble.RandomForestClassifier()
    #print(results[i])
    X3 = X2.drop(results4[i], axis=1) 
    score = np.mean(cross_val_score(rfc, X3, Y, cv=10))
    print(str(len(X2.columns)) + " " + results4[i] + " " + str(score))
    if (np.mean(score) < .9):
        print("pass on " + str(i))
        pass
    else: 
        X2 = X2.drop(results4[i], axis=1)
        column_list2 = X2.columns
```

This runs through the entire range of rows from 230 down to 4.

```python
print(X2.columns)
#Index(['last_pymnt_d_Sep-2016', 'next_pymnt_d_Feb-2017',
       'next_pymnt_d_Jan-2017', 'last_credit_pull_d_Oct-2016'],
      dtype='object')
```

With a mean of 

```python
np.mean(cross_val_score(rfc, X2, Y, cv=10))
#results
0.9053565327955401
```

This entire thing took me a long time to do because I had to debug the initial idea.  Running this test took maybe 3-4 hours.  I am not sure because I fell asleep last night.