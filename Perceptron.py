import numpy as np

class Perceptron:
    def __init__(self,learning_rate=0.01,max_iter=1000):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.activation_function=self._unit_step_function
        self.weights=None
        self.bias=None

    def _unit_step_function(self,x):
        return np.where(x>=0,1,0)

    def fit(self,x_train,y_train):
        n_samples, n_features = x_train.shape

        self.weights=np.zeros(n_features)
        self.bias=0

        adjusted_y_train=np.array([1 if i>0 else 0 for i in y_train])

        for _ in range(self.max_iter):
            for i,x in enumerate(x_train):
                linear_input=np.dot(x,self.weights)+self.bias
                y_predicted=self.activation_function(linear_input)

                update=self.learning_rate*(adjusted_y_train[i]-y_predicted)
                self.weights+=update*x
                self.bias+=update


    def predict(self,x_test):
        linear_input=np.dot(x_test,self.weights)+self.bias
        y_predicted=self.activation_function(linear_input)
        return y_predicted

    def score(self,y_test,y_predicted):
        accuracy=np.sum((y_test==y_predicted)/len(y_test))
        return accuracy