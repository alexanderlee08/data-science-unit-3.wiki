This exercise could be done by also arranging the data's rows in a list by order of least correlated to most correlated.

Then that dataframe could be iterated by that list with the model run at each less row and cross validation stored.

At the end we would have a list of cross validation scores from which we could find the maximum.  That would tell us what model gives the greatest accuracy, with the least number of features.