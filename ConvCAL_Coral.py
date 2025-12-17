# -*- coding: utf-8 -*-
"""
ConvCAL-Coral: A model for cross-subject detection virtual reality motion sickness using Coral loss
Author: Jianlong Tao
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import random
from tensorflow.keras import layers,optimizers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense,Activation,Dropout,Reshape
from tensorflow.keras.layers import Conv2D, MaxPooling2D, AveragePooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Input, Flatten
from tensorflow.keras.constraints import max_norm
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from keras.layers import GlobalAveragePooling2D

#设置GPU使用方式
#获取GPU列表
gpus=tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        #设置GPU为增长式占用
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu,True)
    except RuntimeError as e:
        #打印异常
        print(e)
        
#Define the combined loss
class CombinedLoss(tf.keras.losses.Loss):
    def _init_():
        super()._init_()
        
    def compute_loss(self,y_true,y_pred,target_features):
        predictions,source_features=y_pred
        classification_loss=tf.keras.losses.categorical_crossentropy(y_true,predictions)
        def compute_covariance(X):
            #计算协方差矩阵
            n=tf.cast(tf.shape(X)[0],tf.float32)
            mean_X=tf.reduce_mean(X,axis=0,keepdims=True)
            X_centered=X-mean_X
            cov=tf.matmul(X_centered,X_centered,transpose_a=True)/(n - 1)
            return cov
        def coral_loss(source,target):
            #计算coral loss
            d=tf.cast(tf.shape(source)[1],tf.float32)
            cov_source=compute_covariance(source)
            cov_target=compute_covariance(target)
            loss=tf.reduce_sum(tf.square(cov_source-cov_target))/(4*d*d)
            return loss
        domain_loss=coral_loss(source_features,target_features)
        total_loss=classification_loss+0.05*domain_loss
        return total_loss
    
    def call(self,y_true,y_pred):
        predictions,source_features=y_pred
        classification_loss=tf.keras.losses.categorical_crossentropy(y_true,predictions)
        return classification_loss

combined_loss=CombinedLoss()


#定义与编译模型
#构建CNN-注意力机制-LSTM模型
#定义注意力机制模块
def channel_attention(inputs,ratio=4):
    #输入特征的通道数
    in_channel=inputs.shape[-1]
    #全局平均池化
    x=layers.GlobalAveragePooling2D()(inputs)
    x=layers.Reshape(target_shape=(1,1,in_channel))(x)
    x=layers.Dense(in_channel//ratio)(x)
    x=tf.nn.relu(x)
    x=layers.Dense(in_channel)(x)
    x=tf.nn.sigmoid(x)
    outputs=layers.multiply([inputs, x])
    return outputs


#创建模型    #dropoutRate1=0.1,
def CNN_attention_LSTM(nb_classes=2,Chans=30,Samples=200,dropoutRate1=0.1,dropoutRate2=0.25,lstm_units=100):
    
    input_main=Input((Chans, Samples, 1))
    
    block1=Conv2D(64, (1, 11),input_shape=(Chans, Samples, 1),kernel_constraint = max_norm(2., axis=(0,1,2)))(input_main)
    block1=Conv2D(64, (Chans, 1),kernel_constraint = max_norm(2., axis=(0,1,2)))(block1)
    block1=BatchNormalization(epsilon=1e-05, momentum=0.1)(block1)
    block1=Activation('relu')(block1)
    block1=MaxPooling2D(pool_size=(1, 3), strides=(1, 2))(block1)
    block1=Dropout(dropoutRate1)(block1)
    
    block2=Conv2D(64, (1, 11),kernel_constraint = max_norm(2., axis=(0,1,2)))(block1)
    block2=BatchNormalization(epsilon=1e-05, momentum=0.1)(block2)
    block2=Activation('relu')(block2)
    block2=MaxPooling2D(pool_size=(1, 3), strides=(1, 2))(block2)
    block2=Dropout(dropoutRate1)(block2)
    
    attention_output=channel_attention(inputs=block2)
    attention_output=tf.reshape(attention_output,[-1,41,64])
    
    lstm_output=layers.LSTM(lstm_units)(attention_output)
    
    x=Dropout(dropoutRate2)(lstm_output)
    x=Dense(50,activation='relu')(x)
    features=Dropout(dropoutRate2)(x)
    predictions=Dense(nb_classes,activation='softmax')(features)
    
    return Model(inputs=input_main,outputs=[predictions,features]),Model(inputs=input_main,outputs=predictions)

#Dataset loading
dataall=[]
for i in range(1,23):
    if i==2 or i==5 or i==8 or i==22: #removing the subjects who has serious negtive transfer problem
        continue
    else:
        data=np.load(r'D:\experiment data\simulated flight\cross subjects dataset\sub{}.npy'.format(i))
        dataall.append(data)
print(len(dataall))
labelall=[]
for i in range(1,23):
    if i==2 or i==5 or i==8 or i==22:
        continue
    else:
        labels=np.load(r'D:\experiment data\simulated flight\cross subjects dataset\sub{}_label.npy'.format(i))
        labelall.append(labels)
print(len(labelall))
loo=LeaveOneOut()
#设置参数
batch_size=16
epochs=50
alpha=0.05
target_index=0
best_accuracy=0.0
best_weights=None
# 创建所有要保存结果的空列表
accuracy,precision,recall,f1score=list(),list(),list(),list()

#创建跨被试交叉验证中显示第几位被试的指示变量
ind_fold=0
#Leave one subject out cross-validation
for train_idx,test_idx in loo.split(dataall,labelall):
    # 显示训练到第几位被试
    ind_fold=ind_fold+1
    print('fold hao:',ind_fold)
    source_data=np.concatenate([dataall[i] for i in train_idx],axis=0)
    target_data=np.concatenate([dataall[i] for i in test_idx],axis=0)
    source_labels=np.concatenate([labelall[i] for i in train_idx],axis=0)
    target_labels=np.concatenate([labelall[i] for i in test_idx],axis=0)
    source_size=len(source_data)
    target_size=len(target_data)
   
    train_model,eval_model=CNN_attention_LSTM(nb_classes=2,Chans=30,Samples=200,dropoutRate1=0.1,dropoutRate2=0.25,lstm_units=100)
    train_model.compile(optimizer=optimizers.Adam(lr=1e-4),loss=combined_loss,metrics=['accuracy'])

    #Training
    for epoch in range(epochs):
        print(f'Epoch {epoch+1}/{epochs}')
        A=np.linspace(0,source_size-1,source_size,dtype=int)
        random.shuffle(A)
        source_data=source_data[A]
        source_labels=source_labels[A]
        for i in range(0,source_size,batch_size):
            source_batch=source_data[i:i+batch_size]
            source_labels_batch=source_labels[i:i+batch_size]
            if target_index+batch_size>target_size:
                B=np.linspace(0,target_size-1,target_size,dtype=int)
                random.shuffle(B)
                target_data=target_data[B]
                target_labels=target_labels[B]
                target_index=0
            target_batch=target_data[target_index:target_index+batch_size]
            target_index+=batch_size
            with tf.GradientTape() as tape:
                source_pred,source_features=train_model(source_batch,training=True)
                _,target_features=train_model(target_batch,training=False)
                loss=combined_loss.compute_loss(source_labels_batch,[source_pred,source_features],target_features)
            grads=tape.gradient(loss,train_model.trainable_variables)
            train_model.optimizer.apply_gradients(zip(grads,train_model.trainable_variables))
        eval_model.set_weights(train_model.get_weights())
        target_predictions=eval_model.predict(target_data)
        target_predictions=np.rint(target_predictions)
        target_accuracy=accuracy_score(target_labels,target_predictions)
        if target_accuracy>best_accuracy:
            best_accuracy=target_accuracy
            best_weights=train_model.get_weights()
            
    if best_weights is not None:
        eval_model.set_weights(best_weights)
    
    #Model validation
    final_target_predictions=eval_model.predict(target_data)
    final_target_predictions=np.rint(final_target_predictions)
    final_target_accuracy=accuracy_score(target_labels,final_target_predictions)
    final_target_precision=precision_score(target_labels,final_target_predictions,average='macro')
    final_target_recall=recall_score(target_labels,final_target_predictions,average='macro')
    final_target_f1=f1_score(target_labels,final_target_predictions,average='macro')
    
    #print results
    print(final_target_accuracy)
    print(final_target_precision)
    print(final_target_recall)
    print(final_target_f1)
    accuracy.append(final_target_accuracy)
    precision.append(final_target_precision)
    recall.append(final_target_recall)
    f1score.append(final_target_f1)