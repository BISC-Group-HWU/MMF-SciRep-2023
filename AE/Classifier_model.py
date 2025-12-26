import tensorflow as tf
import tensorflow.keras.layers as layers
from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Flatten, Dropout
from tensorflow.keras import Model
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class Classifier(Model):
    def __init__(self, latent_dims = 256, target_shape = None):
        super(Classifier, self).__init__()

        self.x_features_0 = Conv2D(filters = 1,  kernel_size = 3, strides = 1, padding='same')
        self.batchnormalization_0 = BatchNormalization()
        self.x_features_1 = Conv2D(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.batchnormalization_1 = BatchNormalization()
        self.x_features_2 = Conv2D(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.batchnormalization_2 = BatchNormalization()
        self.flatten_1 = Flatten()

        self.y_dense = Dense(1024)
        self.do1 = Dropout(rate=0.2)
        self.logits = Dense(target_shape, name='logits')
    
    def call(self,x, training=False):

        x_features = tf.reshape(x,[-1,64,64,1]) 
        x_features = self.x_features_0(x)
        x_features = self.batchnormalization_0(x_features,training=training)
        x_features = tf.nn.relu(x_features)
        x_features = self.x_features_1(x_features)
        x_features = self.batchnormalization_1(x_features,training=training)
        x_features = tf.nn.relu(x_features) #self.relu_1(x_features)
        x_features = self.x_features_2(x_features)
        x_features = self.batchnormalization_2(x_features,training=training)
        x_features = tf.nn.relu(x_features) #self.relu_2(x_features)
        x_features = self.flatten_1(x_features)

        outy = self.y_dense(x_features)
        outy = tf.nn.relu(x_features)
        outy = self.do1(outy,training=training)
        logits = self.logits(outy)

        return logits