Essentially we want to create a line that will best fit the data at the borders.

Like with the previous exercises, I do not know what the parameters that will yield the best results are.  So I make a loop that will cycle through a variety of the parameters.  

```python
import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
%matplotlib inline

music = pd.DataFrame()
music['duration'] = [184, 134, 243, 186, 122, 197, 294, 382, 102, 264, 
                     205, 110, 307, 110, 397, 153, 190, 192, 210, 403,
                     164, 198, 204, 253, 234, 190, 182, 401, 376, 102]
music['loudness'] = [18, 34, 43, 36, 22, 9, 29, 22, 10, 24, 
                     20, 10, 17, 51, 7, 13, 19, 12, 21, 22,
                     16, 18, 4, 23, 34, 19, 14, 11, 37, 42]
music['bpm'] = [ 105, 90, 78, 75, 120, 110, 80, 100, 105, 60,
                  70, 105, 95, 70, 90, 105, 70, 75, 102, 100,
                  100, 95, 90, 80, 90, 80, 100, 105, 70, 65]

from sklearn import neighbors
X = pd.DataFrame(music.loudness)
Y = music.bpm

nw = list()
nw_mean = list()
n = list()
n_mean = list()
st_w = list()
st_ = list()
for i in range(1,15,1):
    k = neighbors.KNeighborsRegressor(n_neighbors=i).fit(X, Y)
    kw = neighbors.KNeighborsRegressor(n_neighbors=i, weights='distance').fit(X, Y)
    c = cross_val_score(k, X, Y, cv=5)
    cw = cross_val_score(kw, X, Y, cv=5)
    nw_mean.append(np.mean(cw))
    st_w.append(cw.std() * 2)
    st_.append(c.std() * 2)
    n_mean.append(np.mean(c))
    nw.append(cw)
    n.append(c)

fig, ax = plt.subplots(nrows=2,ncols=2, figsize=(10,5))
fig.subplots_adjust(hspace=.5)
plt.setp(ax, xticks=np.arange(1, 14, 1))
plt.subplot(2,2,1)
plt.plot(nw_mean)
plt.title("weighted mean")
plt.xlabel("neighbors")

plt.subplot(2,2,2)
plt.plot(st_w)
plt.title("weighted standard deviation")
plt.xlabel("neighbors")

plt.subplot(2,2,3)
plt.plot(n_mean)
plt.title("unweighted mean")
plt.xlabel("neighbors")

plt.subplot(2,2,4)
plt.plot(st_)
plt.title("unweighted standard deviation")
plt.xlabel("neighbors")
plt.yticks(np.arange(1,6))
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/kregression_weighted_subplotsv2.png)

From these charts we can see that there is a wide fluctuation in weighted and unweighed k regression along with the variance in standard deviation.  It's clear that weighted k values make the standard deviation more "weighted" so that it varies more.

```python
#The maximum weighted k is at 3.
print(max(nw_mean))
#0.16767917386506964

#The maximum unweighted k is at 6.
print(max(n_mean))
#0.06702344588937836

st_[2]
#0.6819550448892909

st_w[5]
#0.823858575291086
```

When we compare these values to the exercise baseline:
Unweighted Accuracy: -0.18 (+/- 0.66)
Weighted Accuracy: 0.11 (+/- 0.94)

We have:
Unweighted Accuracy: 0.07 (+/- 0.68)
Weighted Accuracy: 0.17 (+/- 0.82)

So it looks like we were able to fit the regression lines better to the data with these values: weighted, at 6 neighbors and unweighted at 3 neighbors.

When we add in the second feature as well with this line (all other code remains the same):

```python
X = music[['loudness', 'duration']]
```
The charts that are generated are:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/L1%20KNN%20regressionv2.png)

The results are:
```python
#The maximum weighted k is at 13.
print(max(nw_mean))
#-0.23239601235703283

#The maximum unweighted k is at 13.
print(max(n_mean))
#-0.3404098282003282

print(st_[13])
#0.7519014061220699

print(st_w[13])
#0.6665699812456222
```

So it appears that with two features this is even worse.

