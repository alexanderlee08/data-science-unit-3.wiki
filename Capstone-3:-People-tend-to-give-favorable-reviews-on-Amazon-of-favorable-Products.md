The conclusion of this study is the title.

I took a data set of Amazon reviews from here. http://jmcauley.ucsd.edu/data/amazon/

From here, I looked at Musical Instruments.  I took the 5-core reviews of which there were (10,261 reviews).  5 core means that each of the users and items have 5 reviews each.

This data had the following structure.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/Screen%20Shot%202018-08-12%20at%2021.41.16.png)

The data available had the following features:

reviewerID: The unique ID of the reviewer
asin: The unique ID of the Amazon product
reviewerName: The username of the reviewer
helpful: A ratio of the number of people who thought this review was helpful vs the number of people who rated this review.
reviewText: The text of the review
overall: The overall rating of the product.
summary: A summary of the review.
unixReviewTime: A UNIX time stamp of when the review was made.  A unix time stamp is a unique date and time since 1900 used universally for all modern computers.
reviewTime: The month, day and year when the review was made.

There are a variety of questions possible. At first I had considered a data set, the larger Amazon Instant Video	5-core (37,126 reviews) which is 3x as big.  This proved too difficult due to the fact that I am still learning how to use these algorithms and I need to modify them as I played with them.  But unsupervised machine learning takes a long time to run. I thought my computer would be sufficient.  I have an 3GHz i7 MacBook Pro with 16 gigs of ram.  Unfortunately this proved not to be true as in playing with supervised machine learning took on the order of days to run.

I had thought at first to translate the ratings of the review itself into a ratio between 0 and 1 and then determine which key words would be most relevant to rating of the review.  But then I decided that instead of a Regression problem, I it might be easier to do a binary regression as to whether the review was helpful or not.  This changed to become whether the review was helpful.   continued to simplify my hypothesis. I then took to trying to see if reviews that had more than 3 people thinking them helpful.  My mentor helpfully noticed that I was having too much trouble running algorithms due to how long they took and the number of mistakes I was making.  He suggested instead I try to find out if overall ratings of the product about 3 had key words.  He rightly pointed out that whether a review was helpful or not due to key word was essentially random as a helpful review could spell out that a product as bad as good.  Thus, the two models of words describing good and bad were of mixed judgement.

It might have been a good problem to see if longer reviews were helpful.  But I ended up following his suggestion as to seeing if a product had a higher rating due to the reviews.

It is unclear whether or not higher rated products spurred better reviews or if better reviews gave people favorable impressions of products.  Since we value products on their use, I would have to assume that higher ratings and higher overall products correlated.  This would suggest that atleast when products are higher rated, that people are essentially truthfully in rating it -- or at least that most basically agree with each other as to what constitutes a better rated product.

# Data Engineering
To analyze the data, I first had to read the data and then scrub it of non-linguistic features.  Since I was doing text mining, I first had to standardize what the data is.  With some help from my mentor I went ahead to remove all the numbers, make the text lower case, remove the stop words which have less assessment of judgement, remove punctuations, transform all the words into their stem, and then assess their frequency.

The code for all this is below:
```python
import pandas as pd
import gzip
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
from sklearn import ensemble
from sklearn import datasets
from sklearn import linear_model
from sklearn.model_selection import cross_val_score
import re
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('wordnet')

def parse(path):
  g = gzip.open(path, 'rb')
  for l in g:
    yield eval(l)

def getDF(path):
  i = 0
  df = {}
  for d in parse(path):
    df[i] = d
    i += 1
  return pd.DataFrame.from_dict(df, orient='index')

df = getDF('Google Drive/Python/reviews_Musical_Instruments_5.json.gz')
df.fillna(0)

df['reviewText'] = df['reviewText'].str.replace('\d+', '')
df['reviewText'] = df['reviewText'].str.lower().str.split()

from stop_words import get_stop_words
from nltk.corpus import stopwords

stop_words = get_stop_words('en')         #About 900 stopwords
nltk_stop = stopwords.words('english')    #About 150 stopwords
stop_words.extend(nltk_stop)
df['reviewText'] = df['reviewText'].apply(lambda x: [item for item in x if item not in stop_words])

import string

def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    return text

df['reviewText'] = df['reviewText'].apply(lambda x: [remove_punctuations(y) for y in x])

from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english")
df['reviewText_snowball'] = df['reviewText'].apply(lambda x: [stemmer.stem(y) for y in x])

#Snowball Stemmer is more expansive.
#lemmatizer = nltk.stem.WordNetLemmatizer()
#df['reviewText_lema'] = df['reviewText'].apply(lambda x: [lemmatizer.lemmatize(y) for y in x])

from collections import Counter

words = list()

df['reviewText_snowball'].apply(lambda x: words.extend(x))

wordnumber = Counter(words)
```

This leaves us with 22,415 words, which would mean more features than we have rows (at 10,261).  A dataset of this size 22415 x 10261 leaves us with 230,000,315 data points for there to have relationships between.  This is too many.

From here, the next step is to filter common or un-useful words that appear too infrequently to mean much to the dataset.  To do this we need to count the number of words as they appear, which we have under the dictionary wordnumber.  Words that are common to this dataset are also likely to not have judgement (like guitar, since this is about musical instruments).  Since I don't know what that threshold is, I have to experiment with both the maximum and minimum thresholds. 

Since the maximum threshold is done through a human assessing content I need to go through the wordnumber dictionary and print words that show up often above a certain amount and have in my judgement very little content (this is the supervised part of the machine learning!)

As it turns out the most common words show up more than 35% but less than 40%.  No words show up more than 40% of the time.  Here is the code that prints out words that show up more than 35% of the time (but we want to keep these!)

```python
for key, value in filtered_wordnumber.items():
    if (value > (len(df) *0.35)):
        print(key)

#results:
great
good
pedal
```

For words that show up too infrequently and thus could confuse the algorithm, I run a simple logistic regression at different thresholds of commonality (such as more than once or twice) and see how accurate the logistic regression is.  I discover that the threshold is at 3.  This is the code for the threshold at 1, with results for 2 and 3.

```python
#value > 1 -- this only shows words that show up more than once.
#add cross validation and different forms of accuracy logloss or area under 
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(C=1e9)

# Fit the model.
fit = lr.fit(t_X, t_Y.values.ravel())

print('\n Percentage accuracy for 1')
print(lr.score(v_X, v_Y.values.ravel()))

pred_y_sklearn = lr.predict(v_X)
print(log_loss(v_Y.values.ravel(), pred_y_sklearn))
print(roc_auc_score(v_Y.values.ravel(), pred_y_sklearn))

#results:
Percentage accuracy for 1 #more than once

 Accuracy by helpfulness
col_0  False  True 
row_0              
False    329    411
True     339    974

Accuracy: 0.6346809547004384
Loss: 12.617804851296565
ROC: 0.5978820337664021
 
For 2 #more than twice

 Accuracy by helpfulness
col_0  False  True 
row_0              
False     26     54
True      74   1899

Accuracy: 0.9376522162688748
Loss: 2.153444982347006
ROC: 0.6161751152073732

For 3 #more than thrice

 Accuracy by helpfulness
col_0  False  True 
row_0              
False     95    195
True     153   1610

Accuracy: 0.8304919629810034
Loss: 5.8546597778060105
ROC: 0.6375156375659012

For 4 #more than four times

Accuracy by helpfulness
col_0  False  True 
row_0              
False    329    411
True     339    974

Accuracy: 0.6346809547004384
Loss: 12.617804851296565
ROC: 0.5978820337664021

```
You can see a chart of this data here: 

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/comparison%20of%20data.png)

Apparently the accuracy for words three and more times is about .4% greater than only including words that show up four times or more.

So we run the algorithms with this dataset of words.  This leaves us with 6x120 words.  At 10,261 x 6,120 this is a more manageable 62,797,320 dataset which is by a factor of about one quarter, which for gradient boosting trees can be exponentially less because each data point doesn't need to be considered in terms of all the data points.

This is not bad.  Since logistic regression is the simplest algorithm in this case, we should try to beat it with more impressive algorithms. 83% is the accuracy to beat.

From here we do the process of exploring all the different algorithms. 

To prepare the data for the last part of feature engineering, I need to provide binary features that spell out whether or not a word shows up in a review.  I also need to split it into testing and training data. 
 Here is the code.

```python
df2 = df.copy(deep=True)
rawY = df2['overall'].apply(lambda x: x > 3.0)

for key in wordfilter:
    df2[str(key)] = df2['reviewText_snowball'].apply(lambda x: (key in x))
    
test = df2.copy(deep=True)
test2 = test.drop(['reviewerID', 'asin', 'reviewerName', 'helpful', 'overall', 'reviewText', 'summary', 'unixReviewTime', 'reviewTime', 'reviewText_snowball', 'reviewText_lema'], axis=1).copy(deep=True)

df_h = pd.DataFrame(np.array(rawY))

t_X = test2[test2.index % 5 != 0].copy(deep=True)
t_Y = df_h[df_h.index % 5 != 0].copy(deep=True)

v_X = test2[test2.index % 5 == 0].copy(deep=True)
v_Y = df_h[df_h.index % 5 == 0].copy(deep=True)
```

This leaves us with a nice split of training data and validation data.

A sample of the training data looks like this:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/Screen%20Shot%202018-08-12%20at%2022.47.45.png)

Additionally this is what the same training data result target looks like:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/Screen%20Shot%202018-08-12%20at%2022.49.10.png)

Now we can get to the algorithm evaluation.

# Model

Since I do not know what the best solution will be I try a variety of settings aimed at finding better accuracy.  The goal here is to do feature selection and get the best features.  From there I will test to see if these features do in fact clear up the "noise" of unnecessary features.