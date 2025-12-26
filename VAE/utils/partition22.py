"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Util functions for partitioning input data

"""

import tkinter
import matplotlib
import matplotlib.pyplot as plt
import csv
import numpy as np
from fashion_mnist.utils.mnist_reader import load_mnist
from keras.datasets import mnist
from skimage.transform import resize
import tensorflow as tf


def read_dataset(dataset):
    if dataset == "mnist":
        print("Loading mnist dataset...")
        (x_train_, y_train_), (x_test_, y_test_) = mnist.load_data()
    elif dataset == "fashion-mnist":
        print("Loading fashion-mnist dataset...")
        x_train_, y_train_ = load_mnist(
            './fashion_mnist/data/fashion', kind='train')
        x_test_, y_test_ = load_mnist(
            './fashion_mnist/data/fashion', kind='t10k')

    x_train_ = x_train_.reshape((-1, 784))
    x_test_ = x_test_.reshape((-1, 784))

    return x_train_, y_train_, x_test_, y_test_


def split_dataset(x, y, digits_ind):

    x1, x2 = np.empty((0, 28*28)), np.empty((0, 28*28))
    y1, y2 = np.empty((0)), np.empty((0))

    num_classes = len(np.unique(y))
    count1 = 0
    count2 = 0
    for i in range(num_classes):
        if i in digits_ind:
            tmpx = x[y == i]
            x1 = np.append(x1, tmpx, axis=0)
            tmpy = [count1] * len(tmpx)
            y1 = np.append(y1, tmpy, axis=0)
            count1 += 1
        else:
            tmpx = x[y == i]
            x2 = np.append(x2, tmpx, axis=0)
            tmpy = [count2] * len(tmpx)
            y2 = np.append(y2, tmpy, axis=0)
            count2 += 1

    return x1, y1, x2, y2


def split_dataset_histology(x, y, digits_ind, num_data):

    n = x.shape[1]
    x1_train, x1_test = np.empty((0, n)), np.empty((0, n))
    x2_train, x2_test = np.empty((0, n)), np.empty((0, n))
    y1_train, y1_test = np.empty((0)), np.empty((0))
    y2_train, y2_test = np.empty((0)), np.empty((0))

    num_classes = len(np.unique(y))
    count1 = 0
    count2 = 0
    for i in range(num_classes):
        if i in digits_ind:
            tmpx = x[y == i]
            x1_train = np.append(x1_train, tmpx[:num_data], axis=0)
            x1_test = np.append(x1_test, tmpx[num_data:], axis=0)
            tmpy = [count1] * len(tmpx)
            y1_train = np.append(y1_train, tmpy[:num_data], axis=0)
            y1_test = np.append(y1_test, tmpy[num_data:], axis=0)
            count1 += 1
        else:
            tmpx = x[y == i]
            x2_train = np.append(x2_train, tmpx[:num_data], axis=0)
            x2_test = np.append(x2_test, tmpx[num_data:], axis=0)
            tmpy = [count2] * len(tmpx)
            y2_train = np.append(y2_train, tmpy[:num_data], axis=0)
            y2_test = np.append(y2_test, tmpy[num_data:], axis=0)
            count2 += 1

    return x1_train, y1_train, x1_test, y1_test, x2_train, y2_train, x2_test, y2_test


def readLabview(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4', count=2)
    return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))


def data2speckles(x_in, y_in, im_size, TM_ind, num_data, sig, s, normlisation_type, histo='24-28', shuffling=True):

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rotation_range=30, width_shift_range=3, height_shift_range=3, fill_mode="constant", cval=0)

    n = np.sqrt(x_in.shape[1]).astype('int32')
    num_digits = len(np.unique(y_in))
    x = np.empty((num_data*num_digits*len(TM_ind), im_size, im_size))
    z = np.empty((num_data*num_digits*len(TM_ind), im_size, im_size))
    y = np.empty((num_data*num_digits*len(TM_ind)))

    L = im_size*im_size
    count = 0
    for j in range(len(TM_ind)):
        print(j)

        x_ = [0] * num_digits
        y_ = [0] * num_digits

        num_clean = int(num_data/3)
        for i in range(num_digits):
            indices = np.where(y_in == i)[0]
            indices = np.random.permutation(indices)
            xtmp = x_in[indices[:num_data]]
            xtmp = xtmp.reshape((-1,28,28,1))
            # for i in range(0, 9):
            #     plt.subplot(330 + 1 + i)
            #     plt.imshow(xtmp[i].reshape(28, 28))
            #     plt.show()
	    
            for X_batch in datagen.flow(xtmp[num_clean:], batch_size=num_data-num_clean):
                # for i in range(0, 9):
                #     plt.subplot(330 + 1 + i)
                #     plt.imshow(X_batch[i].reshape(28, 28))
                #     plt.show()
                break

            xtmp2 = np.append(np.squeeze(xtmp[:num_clean]), np.squeeze(X_batch), axis=0)
            x_[i] = xtmp2.reshape((-1,784))
            y_[i] = y_in[indices[:num_data]]
        x1, y1 = np.vstack(x_), np.hstack(y_)

        TM = np.loadtxt(open('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Large_Bend_Raster/'+str(
            TM_ind[j]).zfill(2)+'/speckle_TM_'+str(TM_ind[j]).zfill(2)+'.csv', "rb"), delimiter=",").astype("float")
        W = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Large_Bend_Raster/' +
                        str(TM_ind[j]).zfill(2)+'/W.dat').astype("float32")
        B = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Large_Bend_Raster/' +
                        str(TM_ind[j]).zfill(2)+'/B.dat').astype("float32")

        if histo == '24-28':
            W = np.sum(W[:, 27:32], axis=1)  # for old dataset it was 24-28
            B = np.sum(B[:, 27:32], axis=1)
        if histo == 'SUM':
            W = np.sum(W, axis=1)
            B = np.sum(B, axis=1)
        if histo == 'MAX':
            W = np.max(W, axis=1)
            B = np.max(B, axis=1)

        for i in range(num_data*num_digits):
            y[count] = y1[i]

            x_tmp = resize(x1[i, :].reshape((n, n)), (im_size, im_size))
            x_tmp = x_tmp/np.max(np.abs(x_tmp))
            z[count, :, :] = x_tmp

            x_tmp = x_tmp.reshape((-1, 1))
            # np.dot = @ = matrix product, * = inner product
            speckle = np.dot(TM, x_tmp) + sig*np.random.randn(L, 1)

            if normlisation_type == 'BW':
                speckle = np.squeeze(speckle)/s
                speckle = (speckle-B) / (W-B)
            if normlisation_type == 'B':
                speckle = np.squeeze(speckle)/s - B

            speckle = speckle/np.max(np.abs(speckle))

            x[count, :, :] = speckle.reshape((im_size, im_size))

            count += 1

    # Set datatypes
    x = x.astype(np.float32)
    z = z.astype(np.float32)
    y = y.astype(np.int64)
    # x = np.expand_dims(x, -1).astype("float32")
    # z = np.expand_dims(z, -1).astype("float32")
    # y = y.astype(np.int32)

    # Flatten data
    x = flatten_array(x)
    z = flatten_array(z)

    # shuffle
    if shuffling:
        shuffler = np.random.permutation(len(x))
        x_out = x[shuffler]
        y_out = y[shuffler]
        z_out = z[shuffler]
        return x_out, y_out, z_out
    else:
        return x, y, z


def data2speckles_cos(x_in, y_in, im_size, TM_ind, num_data, sig, shuffling=True):

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rotation_range=30, width_shift_range=3, height_shift_range=3, fill_mode="constant", cval=0)


    n = np.sqrt(x_in.shape[1]).astype('int32')
    num_digits = len(np.unique(y_in))
    x = np.empty((num_data*num_digits*len(TM_ind), im_size, im_size))
    z = np.empty((num_data*num_digits*len(TM_ind), im_size, im_size))
    y = np.empty((num_data*num_digits*len(TM_ind)))

    L = im_size*im_size
    count = 0
    for j in range(len(TM_ind)):
        print(j)

        x_ = [0] * num_digits
        y_ = [0] * num_digits

        num_clean = int(num_data/3)
        for i in range(num_digits):
            indices = np.where(y_in == i)[0]
            indices = np.random.permutation(indices)
            xtmp = x_in[indices[:num_data]]
            xtmp = xtmp.reshape((-1,28,28,1))
            # for i in range(0, 9):
            #     plt.subplot(330 + 1 + i)
            #     plt.imshow(xtmp[i].reshape(28, 28))
            #     plt.show()
	    
            for X_batch in datagen.flow(xtmp[num_clean:], batch_size=num_data-num_clean):
                # for i in range(0, 9):
                #     plt.subplot(330 + 1 + i)
                #     plt.imshow(X_batch[i].reshape(28, 28))
                #     plt.show()
                break

            xtmp2 = np.append(np.squeeze(xtmp[:num_clean]), np.squeeze(X_batch), axis=0)
            x_[i] = xtmp2.reshape((-1,784))
            y_[i] = y_in[indices[:num_data]]
        x1, y1 = np.vstack(x_), np.hstack(y_)

        TM = np.loadtxt(open('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Large_Bend_Raster/'+str(
            TM_ind[j]).zfill(2)+'/speckle_TM_'+str(TM_ind[j]).zfill(2)+'.csv', "rb"), delimiter=",").astype("float")

        for i in range(num_data*num_digits):
            y[count] = y1[i]

            x_tmp = resize(x1[i, :].reshape((n, n)), (im_size, im_size))
            x_tmp = x_tmp/np.max(np.abs(x_tmp))
            z[count, :, :] = x_tmp

            x_tmp = x_tmp.reshape((-1, 1))
            # np.dot = @ = matrix product, * = inner product
            speckle = np.dot(TM, x_tmp) + sig*np.random.randn(L, 1)

            speckle = np.squeeze(speckle/np.max(np.abs(speckle)))
            for j in range(len(speckle)):
                speckle[j] += 0.01 * np.cos(2 * np.pi * j/2)
            speckle = speckle/np.max(np.abs(speckle))

            x[count, :, :] = speckle.reshape((im_size, im_size))

            count += 1

    # Set datatypes
    x = x.astype(np.float32)
    z = z.astype(np.float32)
    y = y.astype(np.int64)
    # x = np.expand_dims(x, -1).astype("float32")
    # z = np.expand_dims(z, -1).astype("float32")
    # y = y.astype(np.int32)

    # Flatten data
    x = flatten_array(x)
    z = flatten_array(z)

    # shuffle
    if shuffling:
        shuffler = np.random.permutation(len(x))
        x_out = x[shuffler]
        y_out = y[shuffler]
        z_out = z[shuffler]
        return x_out, y_out, z_out
    else:
        return x, y, z


def partition_train_val(x_train, y_train, z_train, proportion, num_classes, shuffle=True):
    """
    Partition data in train and validation

    Args:
        x_train: (array) corresponding array containing the input data
        y_train: (array) corresponding array containing the labels of the input data
        proportion: (float) proportion of examples to consider in the train dataset (0.0-1.0)
        num_classes: (int) number of labels

    Returns:
        train_data: (array) corresponding array containing partitioned train data
        train_labels: (array) corresponding array containing partitioned labels of train data
        val_data: (array) corresponding array containing partitioned validation data
        val_labels: (array) corresponding array containing partitioned labels of validation data
    """
    # initialize numpy arrays
    train_data_indices = np.array([], dtype=np.int32)
    val_data_indices = np.array([], dtype=np.int32)

    # iterate over the number of classes
    for i in range(0, num_classes):
        # get indices of a specific class
        subdata = np.where(y_train == i)[0]
        num_samples = subdata.shape[0]
        # randomly partition the indices based on specified proportion
        indices = np.random.permutation(num_samples)
        train_size = int(proportion * num_samples)
        train_indices, val_indices = indices[:train_size], indices[train_size:]
        # get partitioned indices
        train_subdata, val_subdata = subdata[train_indices], subdata[val_indices]
        # concatenate indices of all classes
        train_data_indices = np.hstack([train_data_indices, train_subdata])
        val_data_indices = np.hstack([val_data_indices, val_subdata])

    if shuffle:
        np.random.shuffle(train_data_indices)
        np.random.shuffle(val_data_indices)

    # get new data based on the partitioned proportions
    train_data, train_labels, train_z = x_train[train_data_indices], y_train[
        train_data_indices], z_train[train_data_indices]
    val_data, val_labels, val_z = x_train[val_data_indices], y_train[val_data_indices], z_train[val_data_indices]
    return train_data, train_labels, train_z, val_data, val_labels, val_z


def flatten_array(x):
    """
    Flatten to 2D array

    Args:
        x: (array) corresponding array containing data

    Returns:
        flatten: (array) corresponding array containing the flatten data
    """
    shape = np.prod(x.shape[1:])
    return x.reshape(-1, shape)
