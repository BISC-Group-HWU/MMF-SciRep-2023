"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Util functions for partitioning input data

"""

import tkinter
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('TkAgg')
import csv
import numpy as np
from fashion_mnist.utils.mnist_reader import load_mnist
from keras.datasets import mnist
from skimage.transform import resize
import time
import tensorflow as tf

def read_dataset(dataset):
    if dataset == "mnist":
        print("Loading mnist dataset...")
        (x_train_, y_train_), (x_test_, y_test_) = mnist.load_data()
    elif dataset == "fashion-mnist":   
        print("Loading fashion-mnist dataset...")
        x_train_, y_train_ = load_mnist('./fashion_mnist/data/fashion', kind='train')
        x_test_, y_test_ = load_mnist('./fashion_mnist/data/fashion', kind='t10k')

    x_train_ = x_train_.reshape((-1,784))
    x_test_ = x_test_.reshape((-1,784))

    return x_train_, y_train_, x_test_, y_test_


def split_dataset(x,y,digits_ind,num_data):

    x1, x2 = np.empty((0, 28*28)), np.empty((0, 28*28))
    y1, y2 = np.empty((0)), np.empty((0))

    num_classes = len(np.unique(y))
    count1 = 0
    count2 = 0
    for i in range(num_classes):
        if i in digits_ind:
            tmpx = x[y==i]
            tmpx = tmpx[:num_data]
            x1 = np.append(x1,tmpx,axis=0)
            tmpy = [count1] * len(tmpx)
            y1 = np.append(y1,tmpy,axis=0)
            count1 +=1
        else:
            tmpx = x[y==i]
            tmpx = tmpx[:num_data]
            x2 = np.append(x2,tmpx,axis=0)
            tmpy = [count2] * len(tmpx)
            y2 = np.append(y2,tmpy,axis=0)
            count2 +=1

    return x1,y1,x2,y2


def readLabview(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))

def data2speckles(x1, y1, im_size, TM_ind,sig,s,shuffling=True,roto_gen=False,num_clean=3000,norm_none=True,norm_bw=True,norm_cos=False):

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rotation_range=45, width_shift_range=5, height_shift_range=5, fill_mode="constant", cval=0)

    L = im_size*im_size
    x = np.empty((0, L))
    y = np.empty((0))
    z = np.empty((0, L))

    if x1.shape[-1] != 4096:
        im_size_old = int(np.sqrt(x1.shape[-1]))
        x1 = x1.reshape((-1,im_size_old,im_size_old))
        z1 = np.empty((len(x1), im_size,im_size))
        for i in range(len(x1)):
            z1[i] = resize(x1[i], (im_size, im_size))
    else:
        z1 = x1.copy()

    if roto_gen:
        for i, ind in enumerate(np.unique(y1)):
            # print(ind)
            indices = np.where(y1 == ind)[0]
            np.random.seed(0)
            indices = np.random.permutation(indices)
            z1_roto = z1[indices[num_clean:]]
            z1_roto = np.expand_dims(z1_roto, -1)
            for z1_roto in datagen.flow(z1_roto, batch_size=len(z1_roto)):
                break
            z1[indices[num_clean:]] = np.squeeze(z1_roto)

    # for i in range(0, 9):
    #     plt.subplot(330 + 1 + i)
    #     plt.imshow(z1[i].reshape(64, 64))
    #     plt.show()

    z1 = flatten_array(z1)
    z1 = z1 / np.max(z1,axis=1).reshape(-1,1)

    zt = z1.transpose()

    # plt.imshow(z1[0].reshape(64,64))
    # plt.colorbar()
    # plt.show()

    cos_s = np.empty((L,1))
    for j in range(L):
        cos_s[j] = 0.01 * np.cos(2* np.pi * j/2)


    for j in range(len(TM_ind)):
        print(j)

        TM = np.loadtxt(open('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind[j]).zfill(2)+'/speckle_TM_'+str(TM_ind[j]).zfill(2)+'.csv',"rb"), delimiter=",").astype("float")
        W = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind[j]).zfill(2)+'/W.dat').astype("float32")
        B = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind[j]).zfill(2)+'/B.dat').astype("float32")
        W = np.sum(W[:,27:32],axis=1).reshape(-1,1) #for old dataset it was 24-28
        B = np.sum(B[:,27:32],axis=1).reshape(-1,1)

        # xt = TM @ zt + sig*np.random.randn(L,len(z1))
        xt = TM @ zt

        if norm_none:
            xt0 = xt / np.max(xt,axis=0)
            np.random.seed(0)
            xt0 += sig*np.random.randn(L,len(z1))

            x = np.append(x,xt0.transpose(),axis=0)
            y = np.append(y,y1,axis=0)
            z = np.append(z,z1,axis=0)

        if norm_bw:
            xt1 = xt/s
            # xt1 = xt1-B
            xt1 = (xt1-B) / (W-B)
            xt1 /= np.max(xt1,axis=0)
            np.random.seed(0)
            xt1 += sig*np.random.randn(L,len(z1))

            x = np.append(x,xt1.transpose(),axis=0)
            y = np.append(y,y1,axis=0)
            z = np.append(z,z1,axis=0)

        if norm_cos:
            xt2 = xt / np.max(xt,axis=0)
            xt2 += cos_s
            xt2 /= np.max(xt2,axis=0)
            np.random.seed(0)
            xt2 += sig*np.random.randn(L,len(z1))

            x = np.append(x,xt2.transpose(),axis=0)
            y = np.append(y,y1,axis=0)
            z = np.append(z,z1,axis=0)

        # plt.imshow(xt1[0].reshape(64,64))
        # plt.colorbar()
        # plt.show()

    # Set datatypes
    x = x.astype(np.float32)
    z = z.astype(np.float32)
    y = y.astype(np.int64)

    # shuffle
    if shuffling:
        shuffler = np.random.permutation(len(x))
        x_out = x[shuffler]
        y_out = y[shuffler]
        z_out = z[shuffler]
        return x_out,y_out,z_out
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
    train_data, train_labels, train_z = x_train[train_data_indices], y_train[train_data_indices], z_train[train_data_indices]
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
    return x.reshape(-1,shape)
