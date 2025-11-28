from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from Perceptron import Perceptron

data,target=load_breast_cancer(return_X_y=True)

x_train,x_test,y_train,y_test=train_test_split(data,target,train_size=0.8,random_state=0)

clf=Perceptron()
clf.fit(x_train,y_train)
predictions=clf.predict(x_test)
print(clf.score(y_test,predictions))