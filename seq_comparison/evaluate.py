##
##  evaluate.py
##
##  Module with functions for evaluating models using bootstrap analysis
##  sampling tests datasets.
##
##  Auhtor 
##      Javier Montalvo-Arredondo.
##  Contact
##      Universidad Autónoma Agraria Antonio Narro
##      Departamento de Ciencias Básicas
##      844-411-0200. Email: buitrejma@gmail.com
##  Version
##      0.1.0
##

import tensorflow as tf
import numpy as np
import pandas as pd
import os

class Evaluate:
    """
        Statics methods for evaluating AI models
    """
    @staticmethod
    def bow_cnn2d_1s_eval(models_path, conf, sample_size, iterations):
        file_names = os.listdir(models_path)
        file_names = sorted(file_names)
        models = []
        print(file_names)
        for fidx in range(len(file_names)):
            models.append(tf.keras.models.load_model(f"{models_path}/{file_names[fidx]}"))
            print(f"{models_path}/{file_names[fidx]} was loaded")
        results = {k:[] for k in file_names}
        for midx in range(len(models)):
            for i in range(iterations):
                sample = np.random.choice(np.arange(conf['data']['datax'].shape[0]),\
                                          sample_size)
                results[file_names[midx]].append(models[midx].evaluate(\
                    conf['data']['datax'][sample], \
                    conf['data']['datay'][sample], verbose=0))

            print(f"{file_names[midx]} model evaluated")

        return results

    @staticmethod
    def bow_cnn2d_2s_eval(models_path, conf, sample_size, iterations):
        file_names = os.listdir(models_path)
        file_names = sorted(file_names)
        models = []
        print(file_names)
        for fidx in range(len(file_names)):
            models.append(tf.keras.models.load_model(f"{models_path}/{file_names[fidx]}"))
            print(f"{models_path}/{file_names[fidx]} was loaded")
        results = {k:[] for k in file_names}
        for midx in range(len(models)):
            for i in range(iterations):
                sample = np.random.choice(np.arange(conf['data']['datax']['inx1'].shape[0]), \
                                          sample_size)
                results[file_names[midx]].append(models[midx].evaluate(\
                    {'inx1':conf['data']['datax']['inx1'][sample], \
                    'inx2':conf['data']['datax']['inx2'][sample]}, \
                    conf['data']['datay'][sample], verbose = 0))
            
            print(f"{file_names[midx]} model evaluated")

        return results

    @staticmethod
    def bow_mlp_1s_eval(models_path, conf, sample_size, iterations):
        file_names = os.listdir(models_path)
        file_names = sorted(file_names)
        models = []
        print(file_names)
        for fidx in range(len(file_names)):
            models.append(tf.keras.models.load_model(f"{models_path}/{file_names[fidx]}"))
            print(f"{models_path}/{file_names[fidx]} was loaded")
        results = {k:[] for k in file_names}
        for midx in range(len(models)):
            for i in range(iterations):
                sample = np.random.choice(np.arange(conf['data']['datax']['inx1'].shape[0]),\
                                          sample_size)
                results[file_names[midx]].append(models[midx].evaluate(\
                    {'inx1':conf['data']['datax']['inx1'][sample],\
                    'inx2':conf['data']['datax']['inx2'][sample]},\
                    conf['data']['datay'][sample], verbose=0))

            print(f"{file_names[midx]} model evaluated")

        return results
            
    @staticmethod
    def bow_mlp_2s_eval(models_path, conf, sample_size, iterations):
        file_names = os.listdir(models_path)
        file_names = sorted(file_names)
        models = []
        print(file_names)
        for fidx in range(len(file_names)):
            models.append(tf.keras.models.load_model(f"{models_path}/{file_names[fidx]}"))
            print(f"{models_path}/{file_names[fidx]} was loaded")
        results = {k:[] for k in file_names}
        for midx in range(len(models)):
            for i in range(iterations):
                sample = np.random.choice(np.arange(conf['data']['datax']['inx1'].shape[0]), \
                                          sample_size)
                results[file_names[midx]].append(models[midx].evaluate(\
                    {'inx1':conf['data']['datax']['inx1'][sample], \
                    'inx2':conf['data']['datax']['inx2'][sample]}, \
                    conf['data']['datay'][sample], verbose = 0))
            
            print(f"{file_names[midx]} model evaluated")

        return results

    @staticmethod
    def tsmnv_cnn2d_2d_eval(models_path, conf, sample_size, iterations):
        file_names = os.listdir(models_path)
        file_names = sorted(file_names)
        models = []
        print(file_names)
        for fidx in range(len(file_names)):
            models.append(tf.keras.models.load_model(f"{models_path}/{file_names[fidx]}"))
            print(f"{models_path}/{file_names[fidx]} was loaded")
        results = {k:[] for k in file_names}
        for midx in range(len(models)):
            for i in range(iterations):
                sample = np.random.choice(np.arange(conf['data']['datax'].shape[0]), \
                                          sample_size)
                results[file_names[midx]].append(models[midx].evaluate(\
                    conf['data']['datax'][sample], \
                    conf['data']['datay'][sample], verbose = 0))
            
            print(f"{file_names[midx]} model evaluated")

        return results


class DataProcessing:
    """
        Static methods for data processing.
    """

    @staticmethod
    def pandify(res, calculate = True):
        """
            Pandify method to pandify data.
            res is a dictionary with the model name and the 30 data analysis
            performed with Evaluate static methods.
        """
        names = []
        for k in res.keys():
            names.extend([k for _ in range(len(res[k]))])

        df = pd.DataFrame()
        for k in res.keys():
            df = pd.concat([df, pd.DataFrame(res[k])], axis = 0)
        
        names = pd.DataFrame([n.split('-') for n in names])
        names.loc[:,6] = [".".join(n.split(".")[:-1]) for n in names[6]]

        df = df.reset_index()
        df = pd.concat([names, df], axis = 1)
        df = df.drop('index', axis = 1)
        df.columns = [i for i in range(len(df.iloc[1,:]))]
        if not calculate:
            return df

        accuracy = df.loc[:, [12, 14]].sum(axis = 1) / df.iloc[:, 12:16].sum(axis=1)
        qscore = df.loc[:, 12] / df.iloc[:, 12:14].sum(axis= 1)
        sen = df.loc[:, 12] / df.loc[:, [12, 15]].sum(axis=1)
        f1score = (2*qscore*sen) / (qscore + sen)
        df = pd.concat([df, accuracy, qscore, sen, f1score], axis = 1)
        df.columns = ['model', 'stream', 'input_type', 'act', 'rep', 'val_loss', 'train_loss', \
                'loss', 'bcross', 'baccu', 'f1s', 'recall', 'tp', 'fp', 'tn', 'fn', \
                'accuracy', 'qscore', 'sen', 'f1score']
        
        return df



