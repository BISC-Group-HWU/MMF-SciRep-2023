# autopep8 -i main_mnist.py

import os
import sys
from matplotlib.pyplot import axis, colorbar

# os.chdir(os.path.dirname(os.getcwd()))
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Consider also the parent directory for the module lookup
sys.path.append('../')

import tensorflow as tf
import argparse
from utils import dotdict
from model import GMVae
import trainer
import data
import os
from augmentation import Augmentator

import tensorflow as tf

from matplotlib import pyplot as plt
import tkinter
import matplotlib
matplotlib.use('TkAgg')

import numpy as np

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# export CUDA_VISIBLE_DEVICES=0,1   #The magic
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# sess = tf.compat.v1.Session(
#     config=tf.compat.v1.ConfigProto(log_device_placement=True))

parser = argparse.ArgumentParser()
parser.add_argument('-viz', action='store_true',
                    default=True)  # visualize results
parser.add_argument('--global_latent_dims', type=int, nargs='?', default=10)
parser.add_argument('--local_latent_dims', type=int, nargs='?', default=10)
parser.add_argument('--learning_rate', type=float, nargs='?', default=1e-4)
parser.add_argument('--beta', type=float, nargs='?', default=1)
parser.add_argument('--dataset', type=str, nargs='?', default='mnist')
parser.add_argument('--training_steps', type=int, nargs='?', default=50000)
parser.add_argument('--batch_size', type=int, nargs='?', default=100)
parser.add_argument('--patch_size', type=int, nargs='?', default=1)
parser.add_argument('--augmentation', type=str, nargs='?', default='scramble')
parser.add_argument('-no_label', action='store_true')
parser.add_argument('--model', type=str, nargs='?', default='gmvae')
parser.add_argument('--y_size', type=int, nargs='?', default=10)
parser.add_argument('--tau', type=float, nargs='?', default=0.4)
parser.add_argument('--alpha', type=float, nargs='?', default=1)
parser.add_argument('-allow_growth', action='store_true', default=True)

args = parser.parse_args()

if args.allow_growth:
    from tensorflow.compat.v1 import ConfigProto
    from tensorflow.compat.v1 import InteractiveSession
    config = ConfigProto()
    config.gpu_options.allow_growth = True
    session = InteractiveSession(config=config)

BATCH_SIZE = args.batch_size
AUTOTUNE = tf.data.experimental.AUTOTUNE

args_dict = vars(args)
config = dotdict(args_dict)
config.label = not config.no_label


print('Config:', config)

# augmentor = Augmentator(type=config.augmentation, size=config.patch_size)
x_train, y_train1, z_train, x_test, y_test1, z_test, train_dataset, test_dataset, input_shape = data.get_dataset(
    dataset=args.dataset, get_label=config.label)
if config.label:
    # train_dataset = train_dataset.shuffle(1000).repeat().map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    # test_dataset = test_dataset.map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    train_dataset = train_dataset.shuffle(1000).repeat().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
else:
    train_dataset = train_dataset.shuffle(20000).repeat().map(augmentor.augment, num_parallel_calls=8).batch(
        BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    test_dataset = test_dataset.shuffle(20000).map(augmentor.augment, num_parallel_calls=8).batch(
        BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

if args.model == 'gmvae':
    lr_schedule = tf.optimizers.schedules.ExponentialDecay(
        config.learning_rate, decay_steps=1000000, decay_rate=0.4, staircase=True)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    model = GMVae(global_latent_dims=config.global_latent_dims,
                  image_shape=input_shape, y_size=config.y_size, tau=config.tau)
model(tf.zeros([8, input_shape[1], input_shape[2], 2]))  # CHANGE HERE
model.summary()

print('Training local-global autoencoder')

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

trainer.train_local_global_autoencoder(
    model, optimizer, config.dataset, train_dataset, test_dataset, config=config)
# model.load_weights('models/split_vae_pos.h5')

print('Model loaded successfully!!!')

#=============== PLOT images from one class ===========================
z_x = model.encode(x_test)
x_recon = model.decode(z_x,True)

h = 32
w = 32
n = 10
canvas_x = np.empty((h*n, w*n))
for i in range(n):
    gt_class = x_test[y_test1 == i]
    pred_class = x_recon[y_test1 == i]
    for j in range(n):
        # canvas_x[i*h:i*h+h, j*w:(j+1)*w] = tf.squeeze(gt_class[j])
        canvas_x[i*h:i*h+h, j*w:(j+1)*w] = tf.squeeze(pred_class[j])

plt.figure(figsize=(2*n, 2))
plt.imshow(canvas_x)
plt.colorbar()
plt.show()

y, y_logits = model.get_y(x_test)
predicted_labels = tf.argmax(y, axis=1)

tmp = tf.make_tensor_proto(predicted_labels)
predicted_labels_ndarray = tf.make_ndarray(tmp)

classifier_cluster_acc = tf.keras.metrics.CategoricalAccuracy()
classifier_cluster_acc(y_test1, predicted_labels_ndarray)
print('Test acc: {:.4f}'.format(classifier_cluster_acc.result()))

# clustering accuracy after doing the linear assignment
# from trainer import linear_assignment
# cluster_pred = linear_assignment(y_test1,y)

# y_test1 = tf.squeeze(tf.one_hot(y_test, 10))
# labels_y_test = tf.argmax(y_test1, axis=1)

# labels = tf.argmax(labels_img, axis=1)
# cluster = tf.argmax(cluster_pred, axis=1)
# cluster_actual = tf.argmax(y_logits, axis=1)

# Reconstruction images from different classes
h, w = x_test.shape[1:3]
channel = 1
n = 10

canvas_x = np.empty((h*n, w*n))
for i in range(n):
    # gt_class = images[labels==i,:,:,0]
    pred_class = x_recon[cluster_actual == i]
    for j in range(n):
        canvas_x[i*h:i*h+h, j*w:(j+1)*w] = tf.squeeze(pred_class[i])
        # canvas_x[i*h:i*h+h, j*w:(j+1)*w] = gt_class[j]

plt.figure(figsize=(2*n, 2))
plt.imshow(canvas_x)
plt.colorbar()
plt.show()
# plt.savefig('output/x_rec_gmvae.png')


# Generate images from different classes
h, w = x_test.shape[1:3]
channel = 1
n = 10

canvas_x = np.empty((h*n, w*n))
for i in range(n):
    y = tf.reshape(tf.one_hot(3, depth=10, dtype=tf.float32), (1, 10))
    z_prior_mean, z_prior_sig = model.encode_y(y)
    z_g = tf.random.normal(
        shape=[10, model.global_latent_dims], mean=z_prior_mean, stddev=z_prior_sig)
    z_l = tf.random.normal(shape=[10, model.local_latent_dims])
    x_generated, _ = model.decode(z_g, z_l, True)
    for j in range(n):
        canvas_x[i*h:i*h+h, j*w:(j+1)*w] = tf.squeeze(x_generated[j])

plt.figure(figsize=(n, n))
plt.imshow(canvas_x)
plt.colorbar()
plt.show()


# classifier = Classifier(latent_dims = config.global_latent_dims, target_shape=10)
# classifier(tf.zeros([8,32,32,1])) #build model
# classifier.summary()
# classifier.load_weights('models/mnist_classifier_weights_POS.h5')
# pred = classifier((x_test+1)*0.5)
# test_acc = tf.keras.metrics.CategoricalAccuracy()
# test_acc(y_test,pred)
# print('Test acc gt: {:.4f}'.format(test_acc.result()))

# pred1 = classifier(x_recon)
# test_acc1 = tf.keras.metrics.CategoricalAccuracy()
# test_acc1(y_test,pred1)
# print('Test acc vae: {:.4f}'.format(test_acc1.result()))

# Plot reconstruction from random clusters
h, w = images.shape[1:3]
channel = 1
n = 10
canvas_x = np.empty((h*2, w*n, channel))
for i in range(n):
    canvas_x[0:h, i*w:(i+1)*w,	:] = x_recon[i].numpy().reshape((h, w, channel))
    canvas_x[h:h*2, i*w:(i+1)*w, :] = (images[i, :, :, :1]+1)*0.5
plt.figure(figsize=(2*n, 2))
plt.imshow(canvas_x)
plt.show()


# import visualizer
# visualizer.reconstruction_test_lg_vae(
# model, test_dataset, label=True, filename='test', filepath='output', n=10)


#=============== PLOT latent space ===========================

# x_test1 = x_test.reshape((x_test.shape[0], -1))
# print(x_test1.shape)

print("Computing t-SNE embedding...")
from sklearn import manifold
tsne = manifold.TSNE(n_components=2, init='pca', random_state=0)
X_tsne = tsne.fit_transform(z_x)

print("Plotting t-SNE visualization...")
plt.figure()
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_test, cmap='nipy_spectral')
plt.colorbar()
plt.show()
