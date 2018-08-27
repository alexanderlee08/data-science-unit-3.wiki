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

There are a variety of questions possible. At first I had considered a data set, the larger Amazon Instant Video	5-core (37,126 reviews) which is 3x as big.  This proved too difficult due to the fact that I am still learning how to use these algorithms and I need to modify them as I played with them.  Unsupervised machine learning takes a long time to run. I thought my computer would be sufficient.  I have an 3GHz i7 MacBook Pro with 16 gigs of ram.  Unfortunately this proved not to be true as in playing with supervised machine learning took on the order of days maybe even a week to run.

I had thought at first to translate the ratings of the review itself into a ratio between 0 and 1 and then determine which key words based on frequency would be most relevant to rating of the review.  But then I decided that instead of a regression problem, it might be easier to do a logistic regression as to whether the review was helpful or not.  My mentor helpfully noticed that I was having too much trouble running algorithms due to how long they took and the number of mistakes I was making.  He suggested instead I try to find out if overall ratings of the product about 3 had key words.  He rightly pointed out that whether a review was helpful or not due to key word was essentially random as a helpful review could spell out that a product as bad as good.  Thus, the two models of words describing good and bad were of mixed judgement. So my hypothesis changed to become whether the words in the review could predict whether or not the overall product review was above average (greater than 3 out of 5). 

It might have been a good problem to see if longer reviews were helpful.  But I ended up following his suggestion as to seeing if a product had a higher rating due to the reviews.

It is unclear whether or not higher rated products spurred better reviews or if better reviews gave people favorable impressions of products.  Since we tend to value products on their use, I would have to assume that higher ratings and better language correlated.  But could the language choice reflect people's meaning in the criteria by which they agree which instruments are good?  If the language (word choice) is correlated this would suggest that when products are rated higher, that people are truthfully in their ratings and that people basically agree with each other as to what constitutes a better rated product.

# Data Engineering
To analyze the data, I first had to read the data and then scrub it of non-linguistic features.  Since I was doing text mining, I first had to standardize what the data is so the algorithms can read it.  With some help from my mentor I went ahead to remove all the numbers, make the text lower case, remove the stop words which have less assessment of judgement, remove punctuations, transform all the words into their stem, and then assess their frequency.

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

#function to read the file
def parse(path):
  g = gzip.open(path, 'rb')
  for l in g:
    yield eval(l)

#function to return a dataframe
def getDF(path):
  i = 0
  df = {}
  for d in parse(path):
    df[i] = d
    i += 1
  return pd.DataFrame.from_dict(df, orient='index')

df = getDF('Google Drive/Python/reviews_Musical_Instruments_5.json.gz')

#here we get rid of bad data (blanks), remove numbers and make everything lower case
df.fillna(0)
df['reviewText'] = df['reviewText'].str.replace('\d+', '')
df['reviewText'] = df['reviewText'].str.lower().str.split()

#here we standardize the words so that prefix and suffixes don't confuse the algorithms
from stop_words import get_stop_words
from nltk.corpus import stopwords

stop_words = get_stop_words('en')         #About 900 stopwords
nltk_stop = stopwords.words('english')    #About 150 stopwords
stop_words.extend(nltk_stop)
df['reviewText'] = df['reviewText'].apply(lambda x: [item for item in x if item not in stop_words])

import string

#now we remove the punctuation and line breaks.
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

#now we separate each word out, and count the number of unique words.
df['reviewText_snowball'].apply(lambda x: words.extend(x))

wordnumber = Counter(words)
```

This leaves us with 22,415 words, which would mean more features than we have rows (at 10,261).  A dataset of this size 22415 x 10261 leaves us with 230,000,315 data points for there to have relationships between.  This is too many.

From here, the next step is to filter common or un-useful words that appear too infrequently to mean much to the dataset.  To do this we need to count the number of words as they appear, which we have under the dictionary wordnumber.  Words that are common to this dataset are also likely to not have judgement (like guitar, since this is about musical instruments).  Since I don't know what that threshold is, I will have to experiment with both the maximum and minimum thresholds. 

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

The question asked is to find which words in the reviews can predict an overall above average rating of the product.  To find out specifically the threshold for what product we can use, we thought to use a simple logistic regression at various thresholds.  However this doesn't actually get rid of all the words with semantic meaning.  My mentor helped out here again.  This time he suggested to simply go through the list and manually decide what to keep (more on that in a bit).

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

This would suggest to throw out words that appear less than 3 times.

When comparing log loss and area under the curve, you can see that a change in threshold creates a curve that is reflected with log loss.  So log loss appears to be the most accurate loss function we should use when creating our model.

For a business case of finding good products with this method we end up with 6,120 unique words.  At 10,261 x 6,120 this is a more manageable 62,797,320 dataset which is by a factor of about one quarter, which for gradient boosting trees can be exponentially less because each data point doesn't need to be considered in terms of all the data points.

Initially I had thought this would limit enough words, but the dataset is very specialized, as it deals with reviews of musical instruments.  So in order to better parse down the text, this has to be done by hand since words that are common in musical genres (like jazz, guitar, chord) need to be removed since those words do not add any semantic content to our feature set.

But as it turns out there is another way to do feature selection.  It's not exactly precise but that method would be to limit our potential features to be words that appear only within our target reviews. 

To prepare the data for the last part of feature engineering, I need to provide binary features that spell out whether or not a word shows up in a review.  I also need to split it into testing and training data. 
 Here is the code.

```python
#Here I drop the irrelevant columns, add the target result column as "rawY" and add all the needed logistical features as columns showing "True" if that word shows up in this row, otherwise it is "False".
df2 = df.copy(deep=True)
df2['rawY'] = df2['overall'].apply(lambda x: x > 3.0)
df2 = df2.drop(['reviewerID', 'asin', 'reviewerName', 'overall', 'reviewText', 'summary', 'unixReviewTime', 'reviewTime', 'helpful'], axis=1)
 
for key in wordfilter:
    df2[str(key)] = df['reviewText_snowball'].apply(lambda x: (key in x))

df2 = df2.drop(['reviewText_snowball'], axis=1)
    
#we are only going to keep the columns that have words that seem to have general semantic meaning.  When initially running the tests, words like 'must' and 'it' made it through the filter and continued to be an influence in the predictive results.  Also, as mentioned before, words common to our dataset have been removed including the stop word set.  Editing this feature set by hand drops the feature count by 1/6 (from 6122 columns to 997, making it even more manageable for my notebook)

columns = ['rawY', 'like', 'great', 'good', 'well', 'price', 'realli', 'littl', 'much', 'nice', 'time', 'qualiti', 'better', 'easi', 'recommend', 'love', 'high', 'perfect', 'best', 'enough', 'purchas', 'small', 'long', 'new', 'cheap', 'pretti', 'clean', 'fine', 'expect', 'solid', 'low', 'batteri', 'less', 'money', 'star', 'quit', 'worth', 'easili', 'cost', 'big', 'design', 'heavi', 'howev', 'help', 'old', 'expens', 'simpl', 'brand', 'definit', 'happi', 'bad', 'excel', 'sever', 'extra', 'amaz', 'gain', 'compar', 'break', 'prefer', 'bright', 'standard', 'delay', 'deal', 'care', 'featur', 'slight', 'classic', 'clear', 'longer', 'real', 'overdr', 'posit', 'easier', 'accur', 'comfort', 'wrong', 'drop', 'thick', 'valu', 'fair', 'short', 'least', 'boost', 'experi', 'inexpens', 'surpris', 'super', 'pay', 'cool', 'awesom', 'loud', 'decent', 'basic', 'simpli', 'strong', 'fast', 'pleas', 'larg', 'save', 'although', 'usual', 'origin', 'spend', 'plus', 'soft', 'secur', 'complaint', 'smooth', 'ok', 'regular', 'impress', 'requir', 'favorit', 'certain', 'smaller', 'lower', 'thin', 'improv', 'higher', 'hope', 'cheaper', 'thank', 'extrem', 'complet', 'worri', 'afford', 'proper', 'rate', 'true', 'disappoint', 'dollar', 'normal', 'flexibl', 'amount', 'plenti', 'matter', 'offer', 'lead', 'larger', 'unless', 'free', 'glad', 'beauti', 'portabl', 'balanc', 'wide', 'quiet', 'fun', 'damag', 'anyway', 'pitch', 'particular', 'steel', 'local', 'difficult', 'warm', 'avail', 'fantast', 'handi', 'support', 'condens', 'fix', 'suggest', 'budget', 'shape', 'loos', 'versatil', 'huge', 'tend', 'heavier', 'sell', 'upgrad', 'correct', 'lose', 'updat', 'paid', 'sweet', 'stabl', 'serious', 'reliabl', 'sensit', 'complain', 'limit', 'concern', 'market', 'stiff', 'round', 'instruct', 'fail', 'separ', 'miss', 'conveni', 'varieti', 'special', 'honest', 'satisfi', 'fuzz', 'broke', 'tini', 'deliv', 'bigger', 'tighten', 'enjoy', 'apart', 'sharp', 'advertis', 'annoy', 'lighter', 'fan', 'combin', 'unlik', 'otherwis', 'compact', 'mess', 'realiz', 'lost', 'older', 'appli', 'crank', 'perhap', 'cleaner', 'rich', 'imagin', 'monster', 'dynam', 'increas', 'abil', 'search', 'oper', 'hate', 'noisi', 'broken', 'wait', 'wow', 'deep', 'spent', 'pure', 'negat', 'shock', 'okay', 'invest', 'troubl', 'gold', 'comparison', 'minor', 'trust', 'poor', 'reduc', 'thicker', 'solut', 'sold', 'rough', 'interest', 'incred', 'hot', 'lightweight', 'brighter', 'altern', 'tough', 'speed', 'dead', 'signific', 'grab', 'playabl', 'safe', 'doubt', 'behind', 'seller', 'dirti', 'dark', 'suck', 'alon', 'equal', 'rare', 'unfortun', 'indic', 'bother', 'pass', 'suit', 'delux', 'truli', 'hesit', 'clariti', 'dirt', 'sent', 'adequ', 'shine', 'block', 'averag', 'harmon', 'appreci', 'precis', 'experienc', 'extens', 'china', 'tradit', 'smell', 'avoid', 'firm', 'nicer', 'subtl', 'squeez', 'regret', 'weak', 'necessari', 'faster', 'ideal', 'humid', 'bargain', 'mellow', 'weird', 'despit', 'flawless', 'thinner', 'minim', 'ultim', 'harder', 'hurt', 'fault', 'depth', 'detail', 'engag', 'wider', 'pleasant', 'loss', 'crack', 'agre', 'accuraci', 'warranti', 'wors', 'crap', 'crazi', 'modern', 'useless', 'terribl', 'gentl', 'stuck', 'superior', 'outstand', 'lifetim', 'interfer', 'excess', 'attract', 'stack', 'bonus', 'dull', 'late', 'transpar', 'sale', 'downsid', 'awkward', 'uniqu', 'pain', 'warn', 'hercul', 'shorter', 'happier', 'mistak', 'recogn', 'popular', 'plain', 'ahead', 'common', 'isol', 'wireless', 'closer', 'known', 'desir', 'max', 'besid', 'beyond', 'softer', 'flaw', 'usabl', 'remain', 'junk', 'hassl', 'anymor', 'accept', 'odd', 'respond', 'die', 'contain', 'dust', 'fat', 'wise', 'retain', 'pound', 'confid', 'strength', 'jump', 'busi', 'narrow', 'spec', 'benefit', 'resist', 'advantag', 'smoother', 'tall', 'ident', 'confus', 'blow', 'fool', 'horribl', 'slow', 'recomend', 'maintain', 'neat', 'student', 'stud', 'primari', 'enhanc', 'favor', 'exceed', 'bill', 'appar', 'potenti', 'kill', 'stabil', 'critic', 'pros', 'fab', 'suspect', 'regardless', 'lean', 'latenc', 'asid', 'fanci', 'imposs', 'overdriven', 'exp', 'fuse', 'fortun', 'primarili', 'harsh', 'dreadnought', 'decad', 'repair', 'decis', 'captur', 'rid', 'perman', 'chines', 'truss', 'flex', 'achiev', 'charg', 'respect', 'fragil', 'drawback', 'excit', 'difficulti', 'tighter', 'oppos', 'uncomfort', 'weigh', 'darker', 'biggest', 'famili', 'risk', 'substanti', 'dedic', 'ensur', 'superb', 'suffici', 'promis', 'distinct', 'skill', 'age', 'ridicul', 'hell', 'yeah', 'newer', 'aggress', 'sad', 'bent', 'reput', 'profil', 'stronger', 'lol', 'reli', 'skeptic', 'charm', 'group', 'belt', 'frustrat', 'unwant', 'compens', 'squeak', 'greater', 'latest', 'amateur', 'articul', 'starter', 'refund', 'unus', 'reissu', 'hybrid', 'prone', 'rogu', 'daisi', 'swell', 'static', 'effici', 'neither', 'easiest', 'restr', 'bet', 'unbeliev', 'passiv', 'lie', 'warmer', 'lowest', 'win', 'magic', 'compliment', 'rust', 'date', 'dream', 'sticki', 'cheapli', 'wellmad', 'compromis', 'casual', 'pricey', 'satur', 'multi', 'accident', 'familiar', 'cheapest', 'wet', 'winner', 'error', 'robust', 'warmth', 'slowli', 'silent', 'guarante', 'harm', 'relief', 'justifi', 'overpr', 'dramat', 'clearer', 'focus', 'novic', 'expert', 'minimum', 'judg', 'genuin', 'challeng', 'grant', 'fabric', 'highest', 'collaps', 'crash', 'authent', 'art', 'greatest', 'advanc', 'deserv', 'endless', 'young', 'terrif', 'accomplish', 'unbalanc', 'econom', 'suitabl', 'encount', 'lever', 'corrod', 'silk', 'stainless', 'sign', 'smart', 'ampeg', 'sparkl', 'effortless', 'creativ', 'cheer', 'success', 'intuit', 'surviv', 'worst', 'brilliant', 'cheapo', 'encourag', 'progress', 'famous', 'compet', 'delight', 'deeper', 'complex', 'knowledg', 'quieter', 'stubbi', 'tricki', 'ruin', 'delic', 'scream', 'realiti', 'quicker', 'accid', 'heavili', 'lubric', 'suffer', 'sooner', 'pleasur', 'simplic', 'blame', 'fuss', 'trash', 'damn', 'worthi', 'reccomend', 'impact', 'appropri', 'nobrain', 'dislik', 'occas', 'intelli', 'wherea', 'argu', 'opportun', 'hidden', 'thrill', 'insan', 'death', 'mild', 'cute', 'afraid', 'rigid', 'exclus', 'assort', 'hype', 'taller', 'realist', 'terror', 'intellitouch', 'harmoni', 'inspir', 'contrast', 'garbag', 'breakup', 'crunchi', 'destroy', 'drastic', 'hollow', 'determin', 'pricei', 'simpler', 'disturb', 'depress', 'fuzzi', 'strict', 'inconveni', 'ignor', 'sweati', 'curious', 'debat', 'newbi', 'worthless', 'minus', 'unexpect', 'optim', 'replic', 'unnecessari', 'lucki', 'crush', 'vice', 'prolong', 'intens', 'blind', 'percuss', 'fake', 'ill', 'massiv', 'goodi', 'degrad', 'discern', 'evalu', 'cheapi', 'miracl', 'unbeat', 'failur', 'incorrect', 'notabl', 'longest', 'greati', 'worthwhil', 'cramp', 'ordinari', 'inferior', 'stolen', 'countless', 'influenc', 'richer', 'beater', 'proud', 'upset', 'bomb', 'mighti', 'tradeoff', 'endors', 'dumb', 'bold', 'slightest', 'sick', 'unsur', 'dissapoint', 'sucker', 'lazi', 'disagre', 'flavor', 'brighten', 'valuabl', 'damp', 'problemat', 'lightn', 'complement', 'enthusiast', 'qualityi', 'generous', 'refus', 'precious', 'reject', 'discount', 'caveat', 'unlimit', 'nich', 'addon', 'dang', 'supris', 'idiot', 'shaft', 'albeit', 'smile', 'workabl', 'sacrific', 'inevit', 'welcom', 'indent', 'unpleas', 'shallow', 'indispens', 'nervous', 'wild', 'mediocr', 'fatten', 'looser', 'sharper', 'prize', 'finest', 'safer', 'lube', 'patienc', 'satisfact', 'loyal', 'surpass', 'intrigu', 'stink', 'stroke', 'messi', 'happili', 'deterior', 'godsend', 'cancel', 'reamer', 'ugli', 'suffic', 'substitut', 'clever', 'applaus', 'expans', 'insul', 'decreas', 'shortest', 'exagger', 'uneven', 'embarrass', 'malfunct', 'caution', 'deaden', 'freeli', 'eleg', 'muscl', 'earni', 'sexi', 'innov', 'fabul', 'inadvert', 'fatigu', 'humbl', 'unstabl', 'belov', 'genius', 'quirk', 'rigor', 'broad', 'admir', 'prematur', 'cheep', 'confess', 'rusti', 'shortcom', 'grace', 'boast', 'upward', 'disadvantag', 'tougher', 'consequ', 'tedious', 'reluct', 'flatten', 'lifeless', 'goodsound', 'struck', 'patient', 'sophist', 'nevertheless', 'award', 'priceth', 'priceless', 'unabl', 'wellbuilt', 'unfair', 'pedalit', 'noisey', 'problemi', 'wellknown', 'cooler', 'lightmedium', 'ancient', 'brillianc', 'brutal', 'largest', 'optimum', 'inexperienc', 'coolest', 'invalu', 'emphasi', 'exhibit', 'irrelev', 'intellig', 'concret', 'neutral', 'fewer', 'agil', 'relax', 'hardest', 'defeat', 'unsatisfi', 'downgrad', 'handsom', 'outweigh', 'mistaken', 'dispens', 'weaker', 'hazard', 'broader', 'dump', 'magnifi', 'jerk', 'grung', 'simplest', 'prici', 'trivial', 'ellipt', 'disast', 'merit', 'mesh', 'dissatisfi', 'conserv', 'exhaust', 'sweeter', 'lowpric', 'rougher', 'tortur', 'bulkier', 'miser', 'brightest', 'honesti', 'refurbish', 'lowcost', 'onehand', 'simplifi', 'illustr', 'increment', 'midgain', 'redund', 'crumbl', 'ingeni', 'fatal', 'obligatori', 'kudo', 'hero', 'discourag', 'butteri', 'lightest', 'confort', 'disabl', 'proprietari', 'subtleti', 'nonsens', 'notori', 'recom', 'reward', 'perfectlyi', 'ordinarili', 'compliant', 'unwrap', 'profici', 'inabl', 'dismiss', 'whilst', 'disapoint', 'unaccept', 'cleanest', 'unbear', 'sweetest', 'unnatur', 'squeaki', 'loyalti', 'conscious', 'hyper', 'highlight', 'meanwhil', 'obscur', 'liketh', 'lighten', 'contemporari', 'pointless', 'reliev', 'behold', 'unreli', 'nuisanc', 'noisei', 'thomastik', 'conspicu', 'cheat', 'simplei', 'descent', 'dissappoint', 'qualityth', 'occupi', 'slower', 'limitless', 'overlap', 'arguabl', 'convieni', 'affordablei', 'useful', 'throughth', 'liabil', 'abnorm', 'improp', 'disbelief', 'incent', 'punish', 'pleasent', 'unfamiliar', 'healthi', 'foolish', 'decept', 'lover', 'legend', 'youngster', 'suspici', 'imperfect', 'clearest', 'lessexpens', 'unlucki', 'magnific', 'secondhand', 'professionallook', 'purchasei', 'insult', 'errat', 'likei', 'grungi', 'astound', 'approv', 'elementari', 'bestsel', 'fastest', 'inconsist', 'discard', 'moneyi', 'complimentari', 'wellbalanc', 'sovereign', 'indistinguish', 'pricewhat', 'legibl', 'surpriz', 'enthusiasm', 'recognit']

#Here I create the cross validation sets for training and validation.  The training set is roughly 4/5 of the total data.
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

One additional consideration:  The resulting targets are imbalanced with False being 13% of the total dataset.  Since the majority class is True, this will push estimators to over fit the majority class.  Over fitting will also be validated by the scoring since simply labeling all rows as True will yield an accuracy rate of 87%.  I hope to create a model that is at least more accurate than 87%.

```python
Counter(rawY)
#Counter({False: 1239, True: 9022})
```

The ratio of neg to pos is 0.137330969.  All the initial runs of the training data resulted in features with a positive correlation being present, when in reality words that are both good and bad together should have accountability in determining which reviews are related to products that have a good rating overall.  Thus, we will run all our algorithms with a balancing parameter.


# Model Construction

As a baseline, we are going to run a simple logistic regression and see how the algorithm performs with logloss as the scorer.  Since there is no balancing parameter for this, I would expect a low specificity score.

```python
#add cross validation and different forms of accuracy logloss or area under 
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(C=1e9)

# Fit the model.
fit = lr.fit(t_X, t_Y.values.ravel())

# Display.
#print('Coefficients')
#print(fit.coef_)
#print(fit.intercept_)
pred_y_sklearn = lr.predict(v_X)

print('\n Cross Tab')
print(pd.crosstab(pred_y_sklearn, v_Y.values.ravel()))

print('\n Percentage accuracy')
print(lr.score(v_X, v_Y.values.ravel()))
#print(pred_y_sklearn)
from sklearn.metrics import log_loss
#pred_y_sklearn = lr.predict(v_X)
print('\n Log loss')
print(log_loss(v_Y.values.ravel(), pred_y_sklearn))

#results
Cross Tab
col_0  False  True 
row_0              
False     67    114
True     181   1691

 Percentage accuracy
0.8563078421821725

 Log loss
4.963021804010481
```

From this, the prediction to beat is at 85%.  From the confusion matrix, we see that simple logistic regression yields an over estimation of True, with a low specificity.  The number of false positives is 3x specificity. 

We can expect this as False values are under represented.  This may be due to the load imbalancing or it could be due to some of the features providing too much noise.

First let's address the features since that is central to the model.

## Lasso
Since log loss penalizes incorrect results, we could use log loss with lasso in order to try and select features.  I am not doing any load balancing so I would assume that specificity again will be misrepresented.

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

#![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/lasso%20accuracy%20v2.png)

Looking at this plot we see an increasing dip in accuracy.  Since the load is off, this could be due to the algorithm overfitting the majority class.  Looking more closely, it appears that Lasso can't help us since it does overfit the majority class.

When we pick the best alpha parameter...

```python
lr = LogisticRegression(penalty='l1' , C=alphalass)

# Fit the model.
fit = lr.fit(t_X, t_Y.values.ravel())

# Display.
pred_y_sklearn = lr.predict(v_X)

print('\n Accuracy by helpfulness')
print(pd.crosstab(pred_y_sklearn, v_Y.values.ravel()))

print('\n Percentage accuracy')
print(lr.score(v_X, v_Y.values.ravel()))

print('\n Log loss')
print(log_loss(v_Y.values.ravel(), pred_y_sklearn))

#results
Accuracy by helpfulness
col_0  False  True 
row_0              
False     36     32
True     212   1773

 Percentage accuracy
0.8811495372625426

 Log loss
4.105032126163375
```

The number of total predictions with a result of False is about 1/3 the total of for logistic regression.  (Compare 68 to 181.) This is probably because the algorithm found that simply labeling something as being true is more than likely correct (that is, 87% more correct).  Compared with simple logistic regression, we have an increase of roughly 17% for false positives.  (Compare 212 to 181).

Although the accuracy is slightly above 87%, with the overfitting of True results, lasso can't help us narrow the feature selection.

Let us move on to more sophisticated algorithms that are nonlinear.

## Random Forest and Support Vector Machines

Neither of these two algorithms worked with the data either.

First we look at random forest.

```python
rfc = ensemble.RandomForestClassifier()
rfc.fit(t_X, t_Y.values.ravel())
rfc_score = cross_val_score(rfc, v_X, v_Y, cv=5, scoring='neg_log_loss')
print(np.mean(rfc_score))

#result
-1.3538331940032484

col_0  False  True 
row_0              
False     22     36
True     226   1769

 Percentage accuracy
0.8723818801753531

 Log loss
4.4078617264909035
```

Random forest gives us 87% but the results are very similar to lasso with a low prediction of false values relative to real false values -- that is there are 170 less predictions of reviews that are above average false than there are actual products with reviews above average with 266 inaccurate predictions with only 22 predictions that are actually correct.  That is not good with a specificity of 22/248 -- at about 9%.

We could play with random forest's settings but most likely this will not yield a good result as there are many features and a flat decision tree, as we already know that extra sensitivity (as with lasso) doesn't really help.  There are many ways to say the same thing with language and none of the words appear with obvious frequency -- in fact even if words did, they aren't likely to be isolated in only reviews of products with overall above average scores.  

For this reason, I would expect that support vector machines does not do any better.

Since SVR does not have predict_proba() to have a neg_log_loss scorer, I need to create my own scorer.

```python
def my_scorer(estimator, x, y):
    yPred = estimator.predict(x)
    return log_loss(y, yPred)

from sklearn.svm import SVR

svr = SVR()
svr.fit(t_X,t_Y.values.ravel())
svr_score = cross_val_score(svr, v_X, v_Y.values.ravel(), cv=5, scoring=my_scorer)
print(np.mean(svr_score))

#result
0.36662048568622707
```

While this is a low neg_log_loss svr does not yield a high accuracy.

```python
svrPred = svr.predict(v_X)

print('\n Percentage accuracy')
print(svr.score(v_X, v_Y.values.ravel()))

print('\n Log loss')
print(log_loss(v_Y.values.ravel(), svrPred))

#result
Percentage accuracy
0.007565421092232905

Log loss
0.36411716521520787
```

Since svr does not yield labels for prediction, we have to do so manually.  I first try the mean of all the predicted coefficients of the features.

```python
print(np.mean(svrPred)) #0.9028851080016651

sPred = list()
for i in range(len(svrPred)):
    sPred.append(svrPred[i] > np.mean(svrPred))

#result
 Percentage accuracy
col_0  False  True 
row_0              
False    203    801
True      45   1004
```

This gives many inaccurate predictions although it seems to do much better than Random Forest with false -- it over estimates false with 801 false positives.  I suspect that the load imbalance between false and true might be the cause.  So I look at the validation data, and out of curiousity I decide to make roughly 13% of the one side of the predictions to be false, thinking that if support vector machines accurately captures the distribution than 13% of the predictions should be false, either with a high or low coefficient -- I don't know which.  

I example the predictions.

```python
#first I sort the predictions in order to separate out 13%.  Either the bottom 13% or the top 13%. Since SVR works by multiplying dimensions until a straight curve can fit the false and positive predictions, let us see if a generic SVR can work well.

sorted_svr = sorted(svrPred, key=float)
len(svrPred) #2053

#With 2053 predictions, I need to find the % cut-off for the negative and positive ratios.  I can do this because the sorted SVR predictions has a total of 2053 items.  13% of it will be one side of the list of sorted SVR, but I am not sure which distribution.

Counter(v_Y.values.ravel()) #Counter({False: 248, True: 1805})
248/1805 #0.13739612188365652
2053 * (1-.14) #1765.58

print(sorted_svr[1766]) #0.9087630738727625 -- the top 13% has this value as a cut off
print(sorted_svr[287]) #0.8980533663858364 -- the bottom 13% has this value as a cut off
print(max(sorted_svr)) #for comparison, the top prediction is at 0.938655601811706
print(min(sorted_svr)) #for comparison, the bottom prediction is at 0.8550017834062431
```

As I am not sure which tail is more accurate I try both.  Since we are storing a negative value, either we see which values are not greater than the threshold, or we see which values are less than the threshold.

```python
sPred = list()
for i in range(len(svrPred)):
    sPred.append(svrPred[i] > sorted_svr[287])
    
print('\n Percentage accuracy')
print(pd.crosstab(np.array(sPred, dtype=object), v_Y.values.ravel()))

 Percentage accuracy
col_0  False  True 
row_0              
False     22    266
True     226   1539

sPred = list()
for i in range(len(svrPred)):
    sPred.append(~(svrPred[i] > sorted_svr[1766]))
    
print('\n Percentage accuracy')
print(pd.crosstab(np.array(sPred, dtype=object), v_Y.values.ravel()))
 Percentage accuracy
col_0  False  True 
row_0              
False     42    244
True     206   1561
```

The predictions are very similar.  288 and 286 false predictions with 1765 and 1767 true predictions.  The overall inaccurate predictions are 496 and 450 which are better than random forest but not by too much.  Since making everything true yields an 87% accuracy, both of these are at 14.0282513% and 13.9308329% accuracy, not much better.

It doesn't seem work playing with these simply to fine tune the parameters.

Neither of these preforms significantly better.  Let's move onto gradient boosting.

## Gradient Boosting

Gradient Boosting presents a much better result.  Given the results above, it's likely that none of these features are strong indicators that a product will be good or bad.  For instance, "not good" could be in a review but since we are only examining single words, the presence of the word "good" does not necessary signify that a review of a product is positive (although it's often likely that a reviewer would simply write "bad" instead of "not good").  All the same, we will examine our features with Gradient Boosting, while balancing the load.

The key line for load balancing is scale_pos_weight= 0.137330969 which is the ratio of sum(negative) / sum(positive).

We will use XGBClassifier since it will perform significantly better on my single laptop.  I choose a step in sample size of 350 just to get an over all estimation of accuracy.  The point of this capstone is to show that I understand what I am doing.  So yes, a better model can be made with more time devoted.

```python
from sklearn.model_selection import KFold
from xgboost import XGBClassifier

bestX = 0
best_estX = 0
best_depthX = 0
scoreX = list()
falseX = list()
accX = list()

#initial runs show that a tree depth of 12 actually yields better results than 9 and 6 and 3.  With the initial trials without load balancing, because 87% accuracy was gained with all true, smaller samples of the tree were needed since initial forays into other kinds of assignment would yield worse results than simply guessing true.  As it turns out with the rare cases of false, larger sample sizes yield better results since more examples are gained to balance the load.
for j in range(0, 4):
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
                           scale_pos_weight=0.137330969,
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

#results -- some of the results.  See chart below.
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

To compare two criteria, we have a logloss score and an accuracy score.  Since the denominator of the validation set remains constant, we can chart the curve as simply the sum of false negatives and positives.

First, the logloss score:

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_logloss%20v2.png)

Here we see that XGB gets more penalties as the depth increases.  With more complex trees, the penalty increases much quicker with 12 overtaking 6 and 9 and 9 overtaking 6, and all three overtaking 3 much later.

Yet accuracy is what we are after.  So this is a chart of the accuracy.

!()[https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_false.png] 

Here it is very apparent that there is a nice separation between accuracies of all depths, although it is also apparent that at higher depths we attain greater accuracy.

To refine the feature set, more time would be required.  But I think the examination so far suffices to demonstrate my knowledge.  What follows is an analysis and then a conclusion.

# Data Analysis

The best scorcer, for arguement's sake is at a depth of 12 with a sample size of 1750.  I assume that greater sample sizes are desired by XGB since the load balancing at 13% for sum(neg)/sum(pos) is so skewed.  For many real world considerations, imbalanced data is prevalent as machine learning is used to try and predict rare occurances.

The result of 12 @ 1750 is

col_0  False  True 
row_0     
False     98    202
True     150   1603

Although we can get a charge to compare these two.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_depth_12.png)

We see the prediction of positives increasing as the depth increases, which means that despite the parameter for load balancing, the algorithm is overestimating positives at higher same sizes with false positives increasing as true negatives are being predicted for being positive.

This is consistent with general practice in which larger sample sizes overfit.  Despite the overall accuracy being highest at 1750, you can see that 1750 is part of a general trend of trading true negatives with false positives with a noticable increase in rate at 1750.

Despite these results at 1750, let us continue with the analysis at 1750.

At this point we will take a look at which features XGB believes is important, compare this with the initial findings and see what kind of general considerations might be going on in people who review above average products.

While I will make suggestions on how to improve the model, I am not going to test them as I am only demonstrating the general method to creating better models.

```python
xgb_fea = pd.DataFrame(xlf_f.feature_importances_,
                                   index = t_X.columns,
                                    columns=['importance']).sort_values('importance', ascending=False)
fea = xgb_fea[xgb_fea['importance'] > 0]['importance']
len(fea) #375
```

Let's look at the distribution before we look more indepth as to which words are more important.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_importance_dist.png)

We see a steep drop in importance, with none of the features being too important.  The most statistically significant features that are above 2 standard deviations ((0.0011074197195791804 + 0.0016249872029690518 + 0.0016249872029690518)) are importances greater than 0.004357394125517284.  These include:

```python
good          0.101029
well          0.038510
great         0.030358
price         0.027641
realli        0.027032
much          0.024425
littl         0.023732
better        0.019352
time          0.017938
qualiti       0.013225
recommend     0.008595
money         0.007098
love          0.007098
cheap         0.007070
secur         0.006903
nice          0.006820
fine          0.006793
howev         0.006737
high          0.006404
star          0.006349
fair          0.005961
pretti        0.005684
otherwis      0.005600
afford        0.005489
regular       0.005462
enough        0.005268
extra         0.005129
impress       0.005129
fail          0.005101
decent        0.004990
expect        0.004963
okay          0.004907
standard      0.004880
long          0.004852
smaller       0.004852
thick         0.004824
purchas       0.004796
small         0.004741
perfect       0.004713
sever         0.004658
ok            0.004630
comfort       0.004630
basic         0.004519
solid         0.004436
budget        0.004436
worth         0.004408
unless        0.004408
disappoint    0.004380
```

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_top_coef.png)

There is a steep drop in significance here, as the size of the importance is not that high, even if it is relatively high.  In consideration of which words, we see that first and foremost people like and approve of the product (good, well, great, quality, nice, fine, love).  After that, they either emphasize some aspect of the product (great, really, much, little) although price is a consideration.  This reliance on positive words is most likely due to the majority class being positive.  In the list of statistically significant words above, we do have some words with negative connotations like fail and disappoint (and two versions of ok, OKAY and OK).  So this is a limitation of what we can do with this dataset.

But well do these words correlate with our target?

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_top20_ratio.png)

From these results, we see that only 30% of the occurrences of the target occurs in correlation with the word great, which isn't much.  This is more than the other words, probably because great can be both an intensifier and a statement of approval.  This is perhaps expected since the importance of each of these features is not that high.

Yet how often do these words show up in the target?

As it turns out the most important words show up as the most frequent among the important words as well, although when we get towards the right there are discrepancies where the order changes and words like perfect, best and enough aren't considered as being important... perhaps because perfect can also be "not perfect" and best can be something other than the rated product. 

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_top20_freq.png)

This begs the question, how good is our model?

# Model Analysis

Looking all the words, used, we can ask a two questions. 

## Question 1:  Top words in the target but decided by XGB as being not important. 

To find this we can go through the importance given by XGB as 0, and then select those words in the target words.

This yields us 623 results where the word 'like' is the most frequent by far at 3630 occurrences.  The next is dynamic which is at 93.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/XGB_not_selected_v2.png)

Most likely this is reasonable as like can be "I like" as a form of approval or it can be an adverb or a preposition.  XGB can't decide what like is on its own, so it shows up as noise.  The rest of the words show up relatively infrequently but have very little indication of judgement.

## Question 2: What are the top words in all the reviews but are not already considered as features?

This goes back to adding more of the words we restricted before running our algorithms.

![](https://github.com/alexanderlee08/data-science-unit-3/blob/master/words_.png)

This analysis nicely segues into the end of this presentation.  Here we see many words like work, guitar, sound, string, amp and pick are related to musical instruments.  Since within the context of this dataset, these are neutral words, we don't really need to look at them.  If we were looking at reviews non-musical instruments, the word "use" probably wouldn't appear as frequently (people wouldn't talk about movies or books in terms of use).  So given our inquiry; if we were building a general alogrithm for looking at all reviews, we might question the use of such a limited dataset.  If this dataset was all we had to work with, we might consider taking these words out (which we did do) as they are noise.  If we had to use this algorithm for non-musical instruments we might consider de-emphasizing them.

## Additional Considerations

One other consideration:  Word combinations.  Combinations of words will predict better which reviews correlate to above average products since more of the semantic meaning is preserved.  But this is beyond the scope of my current experience and it is beyond the necessity of how I need to demonstrate my understanding since the focus isn't on data engineering -- the focus is on the use and limitations of various algorithms.

This concludes this capstone for unit 3.