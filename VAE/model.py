import tensorflow as tf
# import keras
import tensorflow.keras.layers as layers
# from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Flatten, Dropout
# from tensorflow.keras import Model
import os
from tensorflow.keras.layers import BatchNormalization, ReLU
from tensorflow.keras.layers import Input, Dense, Dropout, Activation, Flatten, Convolution2D, MaxPooling2D, UpSampling2D, Concatenate
from tensorflow.keras.layers import Conv2D, Reshape, Conv2DTranspose
from tensorflow.keras.models import Sequential, Model, model_from_json, load_model
from tensorflow.keras.regularizers import l2
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class Sampling(layers.Layer):
    def call(self, inputs):
        mean, var = inputs
        noise = tf.random.normal(tf.shape(mean), mean=0, stddev=1, dtype=tf.float32)
        z = mean + tf.sqrt(var + 1e-6) * noise
        return z

class Gumbel_softmax(layers.Layer):
    def call(self, logits, temperature):
        U = tf.random.uniform(tf.shape(logits), minval=0, maxval=1)
        sample = -tf.math.log(-tf.math.log(U + 1e-6) + 1e-6)
        gumbel_softmax_sample = logits + sample
        y = tf.nn.softmax(gumbel_softmax_sample / temperature)
        return y

class Encoder(layers.Layer): #change tf.reshape(shape=[64,64,1]), tf.nn.relu(), tf.concat(axis=1), tf.nn.sigmoid()
    def __init__(self, latent_dims, y_size):
        super(Encoder, self).__init__()
        self.latent_dims = latent_dims
        self.x_features_0 = Conv2D(filters = 1,  kernel_size = 3, strides = 1, padding='same') #Conv2DTranspose
        self.batchnormalization_0 = BatchNormalization()
        self.x_features_1 = Conv2D(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.batchnormalization_1 = BatchNormalization()
        self.x_features_2 = Conv2D(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.batchnormalization_2 = BatchNormalization()
        self.flatten_1 = Flatten()

        self.y_dense = Dense(1024)
        self.do1 = Dropout(rate=0.2)
        self.logits = Dense(y_size, name='logits')
        self.gumbel_softmax = Gumbel_softmax()

        self.z_prior_mean = Dense(latent_dims, name='z_prior_mean')
        self.z_prior_sig = Dense(latent_dims, activation='softplus', name='z_prior_sig') # kernel_initializer=tf.initializers.TruncatedNormal(),bias_initializer=tf.keras.initializers.constant(1))

        self.do2 = Dropout(rate=0.2)
        self.z_mean = Dense(latent_dims)
        self.z_sig = Dense(latent_dims,activation='softplus') 
        self.sampling = Sampling()

    def call(self,x, tau, training=False):

        x_features = tf.reshape(x,[-1,64,64,1]) #self.reshape_1(x)
        x_features = self.x_features_0(x_features)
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
        categorial = self.gumbel_softmax(logits,tau)

        z_prior_mean = self.z_prior_mean(categorial)
        z_prior_sig = self.z_prior_sig(categorial)

        x_features_do = self.do2(x_features,training=training)
        out = tf.concat([x_features_do,categorial],axis=1)
        z_mean = self.z_mean(out)
        z_sig = self.z_sig(out)
        z = self.sampling((z_mean,z_sig))

        return z, z_mean, z_sig, categorial, logits, z_prior_mean, z_prior_sig


class Decoder(layers.Layer):
    def __init__(self):
        super(Decoder, self).__init__()

        self.d1 = Dense(4096)
        self.c1 = Conv2DTranspose(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.b1 = BatchNormalization()
        self.c2 = Conv2DTranspose(filters = 16, kernel_size = 3, strides = 2, padding='same')
        self.b2 = BatchNormalization()
        self.c3 = Conv2DTranspose(filters = 1,  kernel_size = 3, strides = 1, padding='same')
        self.b3 = BatchNormalization()

        self.d2 = Dense(4096)

    def call(self, x, training=False):

        out = self.d1(x)
        out = tf.reshape(out, [-1,16,16,16]) 
        out = self.c1(out)
        out = self.b1(out,training=training)
        out = tf.nn.relu(out)
        out = self.c2(out)
        out = self.b2(out,training=training)
        out = tf.nn.relu(out) 
        out = self.c3(out)
        out = self.b3(out,training=training)
        out = tf.nn.relu(out) 

        out = out = tf.reshape(out, [-1,4096]) 
        out = self.d2(out)
        reconstructed = tf.nn.sigmoid(out) 

        return out, reconstructed

class GMVae(Model):
    def __init__(self, global_latent_dims, y_size):
        super(GMVae, self).__init__()
        self.global_latent_dims = global_latent_dims
        self.y_size = y_size
        self.encoder_x = Encoder(latent_dims=global_latent_dims, y_size=y_size)
        self.decoder_x = Decoder()
    
    def call(self, x, tau=0.5, training=False):
        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = self.encoder_x(x,tau)
        out, reconstructed = self.decoder_x(z_x)
        return out, reconstructed, z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig

    def encode(self, x, tau=0.5):
        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = self.encoder_x(x, tau)
        return z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig

    def decode(self, z):
        out, reconstructed = self.decoder_x(z)
        return out, reconstructed