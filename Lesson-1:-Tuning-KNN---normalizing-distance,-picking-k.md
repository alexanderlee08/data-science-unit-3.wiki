Let's say we work at a credit card company and we're trying to figure out if people are going to pay their bills on time. We have everyone's purchases, split into four main categories: groceries, dining out, utilities, and entertainment. What are some ways you might use KNN to create this model? What aspects of KNN would be useful? Write up your thoughts in submit a link below.

You could make a 4 dimensional plot, with each of the 4 categories as a dimension.  You could then see if people pay or not pay their bills based on if their neighbors pay their bills.

People who are more like those who pay more into one or the other category may be like those who over spend, or underspend.  This might be useful if people who run out of money tend to spend too much in one way but not enough in another (such as overspending in dining out or in utilities).

Depending on how obvious ("loud") the pattern is, we may want to pick more or less k neighbors.