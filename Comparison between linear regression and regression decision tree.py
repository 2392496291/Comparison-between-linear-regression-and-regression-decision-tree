'''
Cart (Classification And Regression Tree) can be used for both classification 
and regression. Generally, Gini value is used for classification, 
while squared loss, similar to least squares, is used for regression.
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor   
from sklearn.linear_model import LinearRegression   
'''reshape is used to transform data into a format of n rows and 1 column,
where -1 indicates that the number of rows is uncertain and will be 
automatically calculated by the system'''
x_train = np.array(list(range(1, 11))).reshape(-1, 1)
'''The fixed-value data is fabricated by myself, primarily for demonstrating 
the difference between linear regression and regression decision tree.'''
y_train = np.array([5.56, 5.7, 5.91, 6.4, 6.8, 7.05, 8.9, 8.7, 9, 9.05])
#test
# print(x_train)
# print(y_train)
'''No data preprocessing or feature engineering is needed here 
because there is little data and no features. Just train the model directly.'''
estimator1 = LinearRegression()   
'''The deeper the tree, the more complex the model''' 
'''Regression decision tree, with a maximum tree depth of 1'''         
estimator2 = DecisionTreeRegressor(max_depth=1)    
'''Regression decision tree, with a maximum tree depth of 3''' 
estimator3 = DecisionTreeRegressor(max_depth=3)    
#train model
estimator1.fit(x_train, y_train)
estimator2.fit(x_train, y_train)
estimator3.fit(x_train, y_train)
'''range() is a built-in function in Python, which does not support decimal numbers.'''
# x_test = np.array(list(range(0.0, 10.0, 0.1))).reshape(-1, 1)  
'''Continue to modify, using numpy's arange() function, which supports decimals'''
x_test = np.arange(0, 10, 0.1).reshape(-1, 1)
# print(x_test)
y_pred1 = estimator1.predict(x_test)
y_pred2 = estimator2.predict(x_test)
y_pred3 = estimator3.predict(x_test)
# print(f'预测结果1(线性回归): {y_pred1}')
# print(f'预测结果2(回归决策树, 最大树深度为1): {y_pred2}')
plt.scatter(x_train, y_train, c='gray')
plt.plot(x_test, y_pred1, c='pink', label='linear regression')
plt.plot(x_test, y_pred2, c='blue', label='max depth=1')
plt.plot(x_test, y_pred3, c='green', label='max depth=3')
plt.legend()
plt.xlabel('data')
plt.ylabel('target')
plt.title('Decision Tree Regression')
plt.show()
