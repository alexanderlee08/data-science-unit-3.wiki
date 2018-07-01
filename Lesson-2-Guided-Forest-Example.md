Since the point of this drill is to get rid of as much data as possible, that suggests that while pcas could work; finding them might be difficult... especially since they could be at a variety of correlations, and testing them would be arduous, it would be easier to just throw out columns.  Since there is a threshold for a loop, it seems that the best would be to go through each column and throw it out and see if the correlation drops to below 90.

# Method 1
It's difficult to see the interrelation between so many columns.  So I decided to rank them based on their mean correlation.  From there, it would be easier to start throwing out less correlated columns first since they contain (potentially) the least information about the arrangement of all the values.

Now it's also arguable that a column that is highly correlated with too many columns contains redundant information.  But honestly, since it doesn't matter which column(s) are removed as long as we get rid of the redundant data, since our objective is to get rid of as much data as possible, let's start getting rid of the branches containing difference first, rather than the columns that compress the branch's information.  The branches will take up more informational "space" than the trunk.

Of course, you can only run correlation between numbers.  So I separate out the row names into numbers and strings.

From this list, I then filter out the rows that contain numbers that are the least correlated.  Then I filter out the strings also, one by one to see when the cross valuation yields an accuracy that is as close as I can get to 90%.  I will sort the strings by least to most, and then see how close I can get to 90%.

# Method 2
Another way to do the sorting would be to make a module that calculates the cross value accuracy for each column missing from the entire dataset.  And then to remove the column that has the least impact.  From there, the module would run itself again and again until the accuracy reaches as close to possible as 90%.

To decide what which column to subtract, it we could order it by the T-value.  We would remove all the columns with the highest Y value when compared to, 'loan_status'.  After removing that T-value we should recalculate and order the T-values of the remaining columns, again removing the column with the lowest T-value.