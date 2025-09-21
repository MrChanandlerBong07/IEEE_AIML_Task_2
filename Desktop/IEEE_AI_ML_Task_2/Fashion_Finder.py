import os, numpy as np, matplotlib.pyplot as plt
folder = "./final/" 

#Image Loading

def load_data(X, y):
    for f in os.listdir(folder):
        for file in os.listdir(f"{folder}/{f}"):
            img = plt.imread(f"{folder}/{f}/{file}")
            X.append(img)

            '''[Q1] Why is label an array of 10 elements?
            # Because we are using one-hot encoding.Each NUmber from 0 to 9
            is reprersented as a vector in an array of 10 elements'''
            

            label = [0] * 10
            label[int(f)] = 1  
            y.append(label)
            
        print(f"Loaded {f} class")

X, y = [], []
load_data(X, y)

'''[Q2] Why convert to numpy array?
    Because Using Numpy Arrays we use vector multiplication and complex
    Matrix methods easily'''
X, y = np.array(X), np.array(y)

X = X[:, :,:, 0] 
'''[Q3] Why slicing [:,:,:,0]?
    To Get only the channel with grayscale and not the others'''

X = X.reshape(X.shape[0], X.shape[1]*X.shape[2]) 
'''[Q4] Why reshaping?
    To Convert the 28 x 28 pixels into a flattened vector as neural networks use it'''
print("After reshaping")
print(X.shape, y.shape)
print(X[0], y[0])

class NN:
    def __init__(self, input_neurons, hidden_neurons, output_neurons, learning_rate, epochs):
        '''
        [Q5] What is learning rate?
        Size of steps taken to minimise cost function
        i.e how much change made to weights and biases in response to error'''

        self.input_neurons = input_neurons
        self.hidden_neurons = hidden_neurons
        self.output_neurons = output_neurons
        self.epochs = epochs
        self.lr = learning_rate

        '''
        [Q6] Why these dimensions for weights & biases?
        Each Hidden Neuron gets one input from every neuron in previous layer
        and gives out oneoutput which give the weight for it thats why wih and who are used
        each neuron also gets 1 bias from the previous layer hence the Bias vector'''
        
        '''Q7] What is broadcasting?
               Similar to how typecasting changes data type to ensure no error
               NumPy also changes dimensions of matrix in order to prevent errors
               from happening '''
        '''[Q8] np.random.randn?
            Generates random samples from standard normal distribution
            we are using it here to randomly initialise biases and weights
            centered around so that model learns properly '''
        self.wih = np.random.randn(hidden_neurons, input_neurons) * np.sqrt(2/input_neurons)
        self.bih = np.zeros((hidden_neurons, 1))

        self.who = np.random.randn(output_neurons, hidden_neurons) * np.sqrt(2/hidden_neurons)
        self.bho = np.zeros((output_neurons, 1))

    '''[Q9] What are activation functions?
        Functions that bring in complex relations between input and output
        instead of a plain linear function so that model learns'''

    def relu(self, z):
        return z * (z > 0)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def relu_derivative(self, z):
        return 1 * (z > 0)

    def sigmoid_derivative(self, z):
        return z * (1 - z)

    '''[Q10] Softmax?
    Converts raw logits into probabilities that sum to 1. Needed for multi-class classification'''
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z)) # for numerical stability
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)

    def softmax_derivative(self, z):
        return z * (1 - z)

    '''[Q11] Loss functions?
    They measure the difference between predicted and actual values'''

    def mean_squared_error(self, y, y_hat):
        return np.mean((y - y_hat) ** 2, axis=0)

    def cross_entropy_loss(self, y, y_hat):
        """
        Cross Entropy Loss = -Σ y * log(y_hat)
        """
        m = y.shape[1]
        return -np.sum(y * np.log(y_hat + 1e-9)) / m

    def mean_squared_error_derivative(self, y, y_hat):
        return y_hat - y

    def cross_entropy_derivative(self, y, y_hat):
        """
        Derivative wrt softmax input = y_hat - y
        """
        return y_hat - y

    # Forward propagation
    def forward(self, input_list):
        """
        [Q12] Why output array of 10?
        There are 10 classes ,  output is probability of each.
        """
        inputs = np.array(input_list, ndmin=2).T
        inputs = inputs - np.mean(inputs)
        '''[Q13] Why subtract mean?
        Normalise images , make sure the images are centered
        so that its easier for the machine to read patterns and avoid bias shift'''

        # Hidden layer
        hidden_inputs = np.dot(self.wih, inputs) + self.bih
        hidden_outputs = self.relu(hidden_inputs)

        # Output layer
        final_inputs = np.dot(self.who, hidden_outputs) + self.bho
        final_outputs = self.softmax(final_inputs)

        '''[Q14] Why softmax here?
        Convert the scores from previous rows and ensure their sum add up to 1 as they are probabilities'''
        return final_outputs

    # Back propagation
    def backprop(self, inputs_list, targets_list):
        '''
        [Q15] Why forward pass again here?
        We need the values of previous weights and biases to backpropagate
        and since we havent stored the values we run forward again to just get the value
        '''
        inputs = np.array(inputs_list, ndmin=2).T 
        inputs = inputs - np.mean(inputs)
        tj = np.array(targets_list, ndmin=2).T 

        hidden_inputs = np.dot(self.wih, inputs) + self.bih
        hidden_outputs = self.relu(hidden_inputs)

        final_inputs = np.dot(self.who, hidden_outputs) + self.bho
        yj = self.softmax(final_inputs)

        # Cross Entropy Loss
        loss = self.cross_entropy_loss(tj, yj)

        # Gradients
        dE_dzo = self.cross_entropy_derivative(tj, yj) 
        dE_dwho = np.dot(dE_dzo, hidden_outputs.T) / hidden_outputs.shape[1] 
        dE_dbho = np.mean(dE_dzo, axis=1, keepdims=True) 
        
        self.who -= self.lr * dE_dwho
        self.bho -= self.lr * dE_dbho

        dE_dah = np.dot(self.who.T, dE_dzo) 
        dE_dzh = dE_dah * self.relu_derivative(hidden_inputs)
        dE_dwih = np.dot(dE_dzh, inputs.T) / inputs.shape[1]
        dE_dbih = np.mean(dE_dzh, axis=1, keepdims=True)

        self.wih -= self.lr * dE_dwih
        self.bih -= self.lr * dE_dbih

        return loss

    def fit(self, inputs_list, targets_list,validation_data, validation_labels):
        """
        [Q16] Validation set & generalization?
        -> Validation set is unseen data used during training to check if model generalizes.
           Generalization means performing well on new data .
        """
        train_loss = []
        val_loss = []
        for epoch in range(self.epochs):
            loss = self.backprop(inputs_list, targets_list)
            train_loss.append(loss)
            vloss = self.cross_entropy_loss(validation_labels.T, self.forward(validation_data))
            val_loss.append(vloss) 
            print(f"Epoch: {epoch}, Loss: {loss}, Val Loss: {val_loss[-1]}")

        return train_loss[1:], val_loss[:-1] 

    def predict(self, X):
        outputs = self.forward(X).T
        return outputs

''' [Q17] Model parameters
input_neurons =  784 ( 28 x 28)
hidden_neurons → number of hidden layer nodes
output_neurons = 10
learning_rate : step size for updates
epochs : number of full training passes'''

fashion_mnist = NN(784, 180, 10, 0.02, 150)
p = np.random.permutation(len(X))
X, y = X[p], y[p]

# Splitting 70:20:10
X_train, y_train = X[:int(0.7*len(X))], y[:int(0.7*len(X))]
X_val, y_val = X[int(0.7*len(X)):int(0.9*len(X))], y[int(0.7*len(X)):int(0.9*len(X))]
X_test, y_test = X[int(0.9*len(X)):], y[int(0.9*len(X)):]

# Training
train_loss,val_loss = fashion_mnist.fit(X_train, y_train,X_val,y_val)

plt.plot(train_loss,label='train')
plt.plot(val_loss,label='val')
plt.legend()
plt.show()

y_pred = fashion_mnist.predict(X_test)

# [Q18] Why argmax?
# Because model outputs probabilities for each of 10 classes.
# Argmax picks the index (class) with the highest probability → final predicted label.
y_pred = np.argmax(y_pred, axis=1)  
y_test = np.argmax(y_test, axis=1)
print(f"Accuracy: {np.mean(y_pred == y_test)}")
