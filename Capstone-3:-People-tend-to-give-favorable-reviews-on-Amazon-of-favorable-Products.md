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
        text = text.replace(punctuation, '').replace('\n', ' ').replace('\r', '')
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

For words that show up too infrequently and thus could confuse the algorithm, I run a simple logistic regression at different thresholds of commonality (such as more than once or twice) and see how accurate the logistic regression is. 

Here is a distribution of the words that appear in the reviews.
###
![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/dist_words.png)

The question asked is to find which words in the reviews can predict the overall rating of the product.  To find out specifically the threshold for what product we can use, we thought to use a simple logistic regression at various thresholds.  However this doesn't actually get rid of all the words with semantic meaning.  Instead, it is better to simply go through the list and manually decide what to keep.

```python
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
Percentage accuracy for 1 

 Accuracy by helpfulness
col_0  False  True 
row_0              
False     10     21
True      42   1980

Accuracy: 0.9693132001948368
Loss: 12.617804851296565
ROC: 0.5978820337664021
 
For 2 

 Accuracy by helpfulness
col_0  False  True 
row_0              
False     26     54
True      74   1899

Accuracy: 0.9376522162688748
Loss: 2.153444982347006
ROC: 0.6161751152073732

For 3

 Accuracy by helpfulness
col_0  False  True 
row_0              
False     95    195
True     153   1610

Accuracy: 0.8304919629810034
Loss: 5.8546597778060105
ROC: 0.6375156375659012

For 4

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

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/comparison%20of%20datav2.png)

From here we can see that different thresholds present different loads.  As we increase the threshold we should expect to see more true negatives appearing.  For lower thresholds, there would be too many true positives, so that true negatives are under represented.  Plotting the ratio of false to negative:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/threshold%20.png)

When comparing log loss and area under the curve, you can see that a change in threshold creates a curve that is reflected with log loss.  So log loss appears to be the most accurate loss function we should use when creating our model.

For a business case of finding good products we end up with 6,120 unique words.  At 10,261 x 6,120 this is a more manageable 62,797,320 dataset which is by a factor of about one quarter, which for gradient boosting trees can be exponentially less because each data point doesn't need to be considered in terms of all the data points.

From here we do the process of exploring all the different algorithms. 

To prepare the data for the last part of feature engineering, I need to provide binary features that spell out whether or not a word shows up in a review.  I also need to split it into testing and training data. 
 Here is the code.

```python
df2 = df.copy(deep=True)
df2['rawY'] = df2['overall'].apply(lambda x: x > 3.0)
df2 = df2.drop(['reviewerID', 'asin', 'reviewerName', 'overall', 'reviewText', 'summary', 'unixReviewTime', 'reviewTime', 'helpful'], axis=1)
 
for key in wordfilter:
    df2[str(key)] = df['reviewText_snowball'].apply(lambda x: (key in x))

df2 = df2.drop(['reviewText_snowball'], axis=1)
    
#we are only going to keep the columns that have words that seem to have general semantic meaning.  When initially running the tests, words like 'must' and 'it' made it through the filter and continued to be an influence in the predictive results.

columns = ['rawY', 'like', 'great', 'good', 'well', 'price', 'realli', 'littl', 'much', 'nice', 'time', 'qualiti', 'better', 'easi', 'recommend', 'love', 'high', 'perfect', 'best', 'enough', 'purchas', 'small', 'long', 'new', 'cheap', 'pretti', 'clean', 'fine', 'expect', 'solid', 'low', 'batteri', 'less', 'money', 'star', 'quit', 'worth', 'easili', 'cost', 'big', 'design', 'heavi', 'howev', 'help', 'old', 'expens', 'simpl', 'brand', 'definit', 'happi', 'bad', 'excel', 'sever', 'extra', 'amaz', 'gain', 'compar', 'break', 'prefer', 'bright', 'standard', 'delay', 'deal', 'care', 'featur', 'slight', 'classic', 'clear', 'longer', 'real', 'overdr', 'posit', 'easier', 'accur', 'comfort', 'wrong', 'drop', 'thick', 'valu', 'fair', 'short', 'least', 'boost', 'experi', 'inexpens', 'surpris', 'super', 'pay', 'cool', 'awesom', 'loud', 'decent', 'basic', 'simpli', 'strong', 'fast', 'pleas', 'larg', 'save', 'although', 'usual', 'origin', 'spend', 'plus', 'soft', 'secur', 'complaint', 'smooth', 'ok', 'regular', 'impress', 'requir', 'favorit', 'certain', 'smaller', 'lower', 'thin', 'improv', 'higher', 'hope', 'cheaper', 'thank', 'extrem', 'complet', 'worri', 'afford', 'proper', 'rate', 'true', 'disappoint', 'dollar', 'normal', 'flexibl', 'amount', 'plenti', 'matter', 'offer', 'lead', 'larger', 'unless', 'free', 'glad', 'beauti', 'portabl', 'balanc', 'wide', 'quiet', 'fun', 'damag', 'anyway', 'pitch', 'particular', 'steel', 'local', 'difficult', 'warm', 'avail', 'fantast', 'handi', 'support', 'condens', 'fix', 'suggest', 'budget', 'shape', 'loos', 'versatil', 'huge', 'tend', 'heavier', 'sell', 'upgrad', 'correct', 'lose', 'updat', 'paid', 'sweet', 'stabl', 'serious', 'reliabl', 'sensit', 'complain', 'limit', 'concern', 'market', 'stiff', 'round', 'instruct', 'fail', 'separ', 'miss', 'conveni', 'varieti', 'special', 'honest', 'satisfi', 'fuzz', 'broke', 'tini', 'deliv', 'bigger', 'tighten', 'enjoy', 'apart', 'sharp', 'advertis', 'annoy', 'lighter', 'fan', 'combin', 'unlik', 'otherwis', 'compact', 'mess', 'realiz', 'lost', 'older', 'appli', 'crank', 'perhap', 'cleaner', 'rich', 'imagin', 'monster', 'dynam', 'increas', 'abil', 'search', 'oper', 'hate', 'noisi', 'broken', 'wait', 'wow', 'deep', 'spent', 'pure', 'negat', 'shock', 'okay', 'invest', 'troubl', 'gold', 'comparison', 'minor', 'trust', 'poor', 'reduc', 'thicker', 'solut', 'sold', 'rough', 'interest', 'incred', 'hot', 'lightweight', 'brighter', 'altern', 'tough', 'speed', 'dead', 'signific', 'grab', 'playabl', 'safe', 'doubt', 'behind', 'seller', 'dirti', 'dark', 'suck', 'alon', 'equal', 'rare', 'unfortun', 'indic', 'bother', 'pass', 'suit', 'delux', 'truli', 'hesit', 'clariti', 'dirt', 'sent', 'adequ', 'shine', 'block', 'averag', 'harmon', 'appreci', 'precis', 'experienc', 'extens', 'china', 'tradit', 'smell', 'avoid', 'firm', 'nicer', 'subtl', 'squeez', 'regret', 'weak', 'necessari', 'faster', 'ideal', 'humid', 'bargain', 'mellow', 'weird', 'despit', 'flawless', 'thinner', 'minim', 'ultim', 'harder', 'hurt', 'fault', 'depth', 'detail', 'engag', 'wider', 'pleasant', 'loss', 'crack', 'agre', 'accuraci', 'warranti', 'wors', 'crap', 'crazi', 'modern', 'useless', 'terribl', 'gentl', 'stuck', 'superior', 'outstand', 'lifetim', 'interfer', 'excess', 'attract', 'stack', 'bonus', 'dull', 'late', 'transpar', 'sale', 'downsid', 'awkward', 'uniqu', 'pain', 'warn', 'hercul', 'shorter', 'happier', 'mistak', 'recogn', 'popular', 'plain', 'ahead', 'common', 'isol', 'wireless', 'closer', 'known', 'desir', 'max', 'besid', 'beyond', 'softer', 'flaw', 'usabl', 'remain', 'junk', 'hassl', 'anymor', 'accept', 'odd', 'respond', 'die', 'contain', 'dust', 'fat', 'wise', 'retain', 'pound', 'confid', 'strength', 'jump', 'busi', 'narrow', 'spec', 'benefit', 'resist', 'advantag', 'smoother', 'tall', 'ident', 'confus', 'blow', 'fool', 'horribl', 'slow', 'recomend', 'maintain', 'neat', 'student', 'stud', 'primari', 'enhanc', 'favor', 'exceed', 'bill', 'appar', 'potenti', 'kill', 'stabil', 'critic', 'pros', 'fab', 'suspect', 'regardless', 'lean', 'latenc', 'asid', 'fanci', 'imposs', 'overdriven', 'exp', 'fuse', 'fortun', 'primarili', 'harsh', 'dreadnought', 'decad', 'repair', 'decis', 'captur', 'rid', 'perman', 'chines', 'truss', 'flex', 'achiev', 'charg', 'respect', 'fragil', 'drawback', 'excit', 'difficulti', 'tighter', 'oppos', 'uncomfort', 'weigh', 'darker', 'biggest', 'famili', 'risk', 'substanti', 'dedic', 'ensur', 'superb', 'suffici', 'promis', 'distinct', 'skill', 'age', 'ridicul', 'hell', 'yeah', 'newer', 'aggress', 'sad', 'bent', 'reput', 'profil', 'stronger', 'lol', 'reli', 'skeptic', 'charm', 'group', 'belt', 'frustrat', 'unwant', 'compens', 'squeak', 'greater', 'latest', 'amateur', 'articul', 'starter', 'refund', 'unus', 'reissu', 'hybrid', 'prone', 'rogu', 'daisi', 'swell', 'static', 'effici', 'neither', 'easiest', 'restr', 'bet', 'unbeliev', 'passiv', 'lie', 'warmer', 'lowest', 'win', 'magic', 'compliment', 'rust', 'date', 'dream', 'sticki', 'cheapli', 'wellmad', 'compromis', 'casual', 'pricey', 'satur', 'multi', 'accident', 'familiar', 'cheapest', 'wet', 'winner', 'error', 'robust', 'warmth', 'slowli', 'silent', 'guarante', 'harm', 'relief', 'justifi', 'overpr', 'dramat', 'clearer', 'focus', 'novic', 'expert', 'minimum', 'judg', 'genuin', 'challeng', 'grant', 'fabric', 'highest', 'collaps', 'crash', 'authent', 'art', 'greatest', 'advanc', 'deserv', 'endless', 'young', 'terrif', 'accomplish', 'unbalanc', 'econom', 'suitabl', 'encount', 'lever', 'corrod', 'silk', 'stainless', 'sign', 'smart', 'ampeg', 'sparkl', 'effortless', 'creativ', 'cheer', 'success', 'intuit', 'surviv', 'worst', 'brilliant', 'cheapo', 'encourag', 'progress', 'famous', 'compet', 'delight', 'deeper', 'complex', 'knowledg', 'quieter', 'stubbi', 'tricki', 'ruin', 'delic', 'scream', 'realiti', 'quicker', 'accid', 'heavili', 'lubric', 'suffer', 'sooner', 'pleasur', 'simplic', 'blame', 'fuss', 'trash', 'damn', 'worthi', 'reccomend', 'impact', 'appropri', 'nobrain', 'dislik', 'occas', 'intelli', 'wherea', 'argu', 'opportun', 'hidden', 'thrill', 'insan', 'death', 'mild', 'cute', 'afraid', 'rigid', 'exclus', 'assort', 'hype', 'taller', 'realist', 'terror', 'intellitouch', 'harmoni', 'inspir', 'contrast', 'garbag', 'breakup', 'crunchi', 'destroy', 'drastic', 'hollow', 'determin', 'pricei', 'simpler', 'disturb', 'depress', 'fuzzi', 'strict', 'inconveni', 'ignor', 'sweati', 'curious', 'debat', 'newbi', 'worthless', 'minus', 'unexpect', 'optim', 'replic', 'unnecessari', 'lucki', 'crush', 'vice', 'prolong', 'intens', 'blind', 'percuss', 'fake', 'ill', 'massiv', 'goodi', 'degrad', 'discern', 'evalu', 'cheapi', 'miracl', 'unbeat', 'failur', 'incorrect', 'notabl', 'longest', 'greati', 'worthwhil', 'cramp', 'ordinari', 'inferior', 'stolen', 'countless', 'influenc', 'richer', 'beater', 'proud', 'upset', 'bomb', 'mighti', 'tradeoff', 'endors', 'dumb', 'bold', 'slightest', 'sick', 'unsur', 'dissapoint', 'sucker', 'lazi', 'disagre', 'flavor', 'brighten', 'valuabl', 'damp', 'problemat', 'lightn', 'complement', 'enthusiast', 'qualityi', 'generous', 'refus', 'precious', 'reject', 'discount', 'caveat', 'unlimit', 'nich', 'addon', 'dang', 'supris', 'idiot', 'shaft', 'albeit', 'smile', 'workabl', 'sacrific', 'inevit', 'welcom', 'indent', 'unpleas', 'shallow', 'indispens', 'nervous', 'wild', 'mediocr', 'fatten', 'looser', 'sharper', 'prize', 'finest', 'safer', 'lube', 'patienc', 'satisfact', 'loyal', 'surpass', 'intrigu', 'stink', 'stroke', 'messi', 'happili', 'deterior', 'godsend', 'cancel', 'reamer', 'ugli', 'suffic', 'substitut', 'clever', 'applaus', 'expans', 'insul', 'decreas', 'shortest', 'exagger', 'uneven', 'embarrass', 'malfunct', 'caution', 'deaden', 'freeli', 'eleg', 'muscl', 'earni', 'sexi', 'innov', 'fabul', 'inadvert', 'fatigu', 'humbl', 'unstabl', 'belov', 'genius', 'quirk', 'rigor', 'broad', 'admir', 'prematur', 'cheep', 'confess', 'rusti', 'shortcom', 'grace', 'boast', 'upward', 'disadvantag', 'tougher', 'consequ', 'tedious', 'reluct', 'flatten', 'lifeless', 'goodsound', 'struck', 'patient', 'sophist', 'nevertheless', 'award', 'priceth', 'priceless', 'unabl', 'wellbuilt', 'unfair', 'pedalit', 'noisey', 'problemi', 'wellknown', 'cooler', 'lightmedium', 'ancient', 'brillianc', 'brutal', 'largest', 'optimum', 'inexperienc', 'coolest', 'invalu', 'emphasi', 'exhibit', 'irrelev', 'intellig', 'concret', 'neutral', 'fewer', 'agil', 'relax', 'hardest', 'defeat', 'unsatisfi', 'downgrad', 'handsom', 'outweigh', 'mistaken', 'dispens', 'weaker', 'hazard', 'broader', 'dump', 'magnifi', 'jerk', 'grung', 'simplest', 'prici', 'trivial', 'ellipt', 'disast', 'merit', 'mesh', 'dissatisfi', 'conserv', 'exhaust', 'sweeter', 'lowpric', 'rougher', 'tortur', 'bulkier', 'miser', 'brightest', 'honesti', 'refurbish', 'lowcost', 'onehand', 'simplifi', 'illustr', 'increment', 'midgain', 'redund', 'crumbl', 'ingeni', 'fatal', 'obligatori', 'kudo', 'hero', 'discourag', 'butteri', 'lightest', 'confort', 'disabl', 'proprietari', 'subtleti', 'nonsens', 'notori', 'recom', 'reward', 'perfectlyi', 'ordinarili', 'compliant', 'unwrap', 'profici', 'inabl', 'dismiss', 'whilst', 'disapoint', 'unaccept', 'cleanest', 'unbear', 'sweetest', 'unnatur', 'squeaki', 'loyalti', 'conscious', 'hyper', 'highlight', 'meanwhil', 'obscur', 'liketh', 'lighten', 'contemporari', 'pointless', 'reliev', 'behold', 'unreli', 'nuisanc', 'noisei', 'thomastik', 'conspicu', 'cheat', 'simplei', 'descent', 'dissappoint', 'qualityth', 'occupi', 'slower', 'limitless', 'overlap', 'arguabl', 'convieni', 'affordablei', 'useful', 'throughth', 'liabil', 'abnorm', 'improp', 'disbelief', 'incent', 'punish', 'pleasent', 'unfamiliar', 'healthi', 'foolish', 'decept', 'lover', 'legend', 'youngster', 'suspici', 'imperfect', 'clearest', 'lessexpens', 'unlucki', 'magnific', 'secondhand', 'professionallook', 'purchasei', 'insult', 'errat', 'likei', 'grungi', 'astound', 'approv', 'elementari', 'bestsel', 'fastest', 'inconsist', 'discard', 'moneyi', 'complimentari', 'wellbalanc', 'sovereign', 'indistinguish', 'pricewhat', 'legibl', 'surpriz', 'enthusiasm', 'recognit']

df3 = pd.DataFrame(df2, columns=columns)

df_h = pd.DataFrame(np.array(df3['rawY']))
df_h.columns = ['overall_grade']
df3 = df3.drop(['rawY'], axis=1)

t_X = df3[df3.index % 5 != 0].copy(deep=True)
t_Y = df_h[df_h.index % 5 != 0].copy(deep=True)

v_X = df3[df3.index % 5 == 0].copy(deep=True)
v_Y = df_h[df_h.index % 5 == 0].copy(deep=True)
```

This leaves us with a nice split of training data and validation data.

A sample of the training data looks like this:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/Screen%20Shot%202018-08-12%20at%2022.47.45.png)

Additionally this is what the same training data result target looks like:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/Screen%20Shot%202018-08-12%20at%2022.49.10.png)

Since I do not know what the best solution will be I try a variety of settings aimed at finding better accuracy.  The goal here is to do feature selection and get the best features.  From there I will test to see if these features do in fact clear up the "noise" of unnecessary features.

One additional consideration:  The resulting targets are imbalanced.

```python
Counter(rawY)
#Counter({False: 1239, True: 9022})
```

The ratio of neg to pos is 0.137330969.  All the initial runs of the training data resulted in features with a positive correlation being present, when in reality words that are both good and bad together should have accountability in determining which reviews are related to products that have a good rating overall.  Thus, we will run all our algorithms with a balancing algorithm.

A sample list resulting from an earlier iteration is below.

```python
['great', 'also', 'love', 'it', 'perfect', 'pick', 'take', 'play', 'high', 'differ', 'realli', 'amaz', 'come', 'easi', 'well', 'acoust', 'chang', 'need', 'recommend', 'say', 'awesom', 'year', 'simpl', 'alway', 'qualiti', 'mani', 'excel', 'beauti', 'tuner', 'best', 'too', 'sturdi', 'buy', 'time', 'tool', 'fantast', 'banjo', 'new', 'made', 'order', 'happi', 'put', 'drop', 'loud', 'exact', 'look', 'smooth', 'durabl', 'everyth', 'plenti', 'pleas', 'nice', 'do', 'thank', 'these', 'far', 'enjoy', 'cabl', 'babi', 'rod', 'beat', 'fast', 'them', 'ever', 'right', 'channel', 'favorit', 'accur', 'glad', 'pack', 'solid', 'guy', 'instal', 'comfort', 'easili', 'tune', 'box', 'five', 'music', 'effect', 'power', 'touch', 'wonder', 'origin', 'drive', 'fender', 'long', 'everi', 'surpris', 'along', 'hand', 'local', 'ad', 'color', 'worth', 'add', 'free', 'super', 'believ', 'extrem', 'mix', 'without', 'brand', 'natur', 'the', 'tube', 'gain', 'space', 'black', 'on', 'player', 'overdr', 'allow', 'valu', 'electr']
```


# Model Construction

We already ran a logistic regression with log loss above.  The values are a an accuracy of 83% and a log loss of 5.8546597778060105.

## Lasso
Since log loss penalizes incorrect results, we could use log loss with lasso in order to try and select features.

```python
from sklearn import model_selection
#from sklearn.linear_model import LogisticRegression

# Lasso
alphalass = 0
best_scorelass = 100
bigscorelass = []
paramslass = []
# Large number of parameters.
i=0
for i in range(0, 7):
    if ((i % 2) == 1):
        j = float(int(i / 2)) + .7
    else: 
        j = float(i / 2)
    alpha = (10 ** j) / 1000   
    print(alpha)
    kfold = model_selection.KFold(n_splits=5, random_state=7)
    model = LogisticRegression(penalty='l1', C = alpha)
    scoring = 'neg_log_loss'
    results = model_selection.cross_val_score(model, t_X, t_Y.values.ravel(), cv=kfold, scoring=scoring)
    print(str(np.mean(results)) + " " + str(np.std(results)))
    if (abs(np.mean(results)) < best_scorelass):
            alphalass = alpha
            best_scorelass = abs(np.mean(results))
print(alphalass)
print(best_scorelass)

#results
0.001
-0.4372705224855082 0.00855157523654758
0.005011872336272722
-0.372471169618546 0.01814304991475398
0.01
-0.36648479421695723 0.019681601761146722
0.05011872336272722
-0.34216513359076106 0.019321846221314224
0.1
-0.33026724935874313 0.018214218187093453
0.5011872336272725
-0.3141801438035274 0.021782038100687576
1.0
-0.3255538260967967 0.027250155758358575
0.5011872336272725
0.3141801438035274
```

The plot is here: 

#![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/lasso%20accuracy.png)

Looking at this plot we see a steep dip in accuracy.  Since the load is off, this could be due to the algorithm not producing much results.  Looking more closely, it appears that Lasso can't help us since it rates all the predictions at .0005 to be true.  This is probably because the algorithm labels everything as being true, giving it a high accuracy at 87% (since 87% of the results are true).

Lasso can't help us.

## Random Forest and Support Vector Machines

Neither of these two algorithms worked with the data either.

```python
rfc = ensemble.RandomForestClassifier()
rfc.fit(t_X, t_Y.values.ravel())
rfc_score = cross_val_score(rfc, v_X, v_Y, cv=5, scoring='neg_log_loss')
print(np.mean(rfc_score))

#result
-1.3538331940032484

from sklearn.svm import SVR
svr = SVR()
svr.fit(t_X,t_Y.values.ravel())
svr_score = cross_val_score(svr, v_X, v_Y.values.ravel(), cv=5, scoring='neg_log_loss')
print(np.mean(svr_score))

#result
0.3673992901180021
```

Neither of these preforms significantly better.  Let's move onto gradient boosting.

## Gradient Boosting

Gradient Boosting presents a much better result.  Given the results above, it's likely that none of these words are strong indicators that a product will be good or bad.  For instance, "not good" could be in a review but since we are only examining single words, the presence of the word "good" does not necessary signify that a review of a product is positive (although it's often likely that a reviewer would simply write "bad" instead of "not good").  All the same, we will examine our features with Gradient Boosting.

We will use XGBClassifier since it will perform significantly better on my single laptop.

```python
from sklearn.model_selection import KFold
from xgboost import XGBClassifier

bestX = 0
best_estX = 0
best_depthX = 0
scoreX = list()
falseX = list()
accX = list()

for j in range(0, 2):
    maxi = (j + 1) * 3
    scoreX.append(list())
    falseX.append(list())
    accX.append(list())
    for i in range(0, 6):
        esti = (i + 1) * 350
        # k-fold cross validation evaluation of xgboost model
        #2-8 for max depth
        #shrinkage learning rate
        xlf = XGBClassifier(max_depth=maxi,
                           min_child_weight=1,
                           learning_rate=0.1,
                           n_estimators=esti,
                           silent=True,
                           objective='binary:logistic',
                           gamma=0,
                           max_delta_step=0,
                           subsample=1,
                           colsample_bytree=1,
                           colsample_bylevel=1,
                           reg_alpha=0,
                           reg_lambda=0,
                           scale_pos_weight=1,
                           seed=1,
                           missing=None)
        
        kfold = KFold(n_splits=5, random_state=7)
        
        this_score = cross_val_score(xlf, t_X, t_Y.values.ravel(), cv=kfold, scoring='neg_log_loss')
        scoreX[j].append(this_score)
            
        xlf.fit(t_X, t_Y.values.ravel())
        pred2 = xlf.predict(v_X)

        cm = pd.crosstab(pred2, v_Y.values.ravel())
        accX[j].append((cm[0][1] + cm[1][0]) / (cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]))
        falseX[j].append(cm[0][1] + cm[1][0])
        
        print(str(maxi) + " " + str(esti) + " " + str(abs(np.mean(this_score))) + " " + str(cm[0][1] + cm[1][0]))

#results
3 350 0.3067791602182198 238
3 700 0.30804305657204634 233
3 1050 0.3145565127064766 232
3 1400 0.32635847729240586 235
3 1750 0.3391167721442285 241
3 2100 0.35244821752758126 244
6 350 0.3146639870843905 235
6 700 0.3436926002348458 239
6 1050 0.37332913893698394 240
6 1400 0.40571516287116915 245
6 1750 0.42921612964314715 243
6 2100 0.45140907582834994 246
```

Here we can see that the best accuracy comes from a max depth of 3 with a sample size of 1050 even though it does not have the worst log loss.