Predict the running times of prospective Olympic sprinters using data from the last 20 Olympics.
-Ridge regression.  From the different features, we want to find the model that predicts, so we should weigh the features 

You have more features (columns) than rows in your dataset.
-Support vector?  To generate more features.

-Identify the most important characteristic predicting likelihood of being jailed before age 20.
Lasso to find the relevant features.

Implement a filter to “highlight” emails that might be important to the recipient
-Random forest with boosting.  Let the user behavior create each step of the filter.  For instance, if it is from certain people, we accept it, if it is from certain people with certain words we don't accept it.

You have 1000+ features.
-Random forest with bagging

Predict whether someone who adds items to their cart on a website will purchase the items.
-Random forest because there are too many combinations of items and behaviors.  So we want to only consider specific cases with bagging.

Your dataset dimensions are 982400 x 500
-Random forest perhaps after lasso to limit the number of features

Identify faces in an image.
-random forest with boosting to build up features that can be used later on.

Predict which of three flavors of ice cream will be most popular with boys vs girls.
-ridge regression or lasso.  either we want to consider all the features with one model which would be ridge.  or we want to only consider which some features for each boys and girls, which would be lasso.