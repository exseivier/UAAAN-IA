#
#   datasets.py
#   Scripts for fetching datasets
#
#   Author:     Javier Montalvo-Arredondo.
#   Contact:    Universidad Autónoma Agraria Antonio Narro.
#               buitrejma@gmail.com
#   Version:    0.00
#

import numpy as np, pandas as pd
from modules import functions as fn
import os

class DataLoader:
    """
        Class for data loading.
    """
    __seqs_train = None
    __nvc_train = None
    __bow_train = None
    __gc_train = None
    __mfe_train = None
    __seqs_test = None
    __nvc_test = None
    __bow_test = None
    __gc_test = None
    __mfe_test = None

    __fcgr_train = None
    __fcgr_test = None

    __tsmnv_train = None
    __tsmnv_test = None

    __path_train = None
    __path_test = None
    __kmer = None
    __alphabet = None

    __mfe = None

    def __init__(self, path_train, path_test, mfe = False, mfe_file_train = None, mfe_file_test = None, kmer = 4, alphabet = ["A", "C", "G", "T"]):
        """
            DataLoader Init.
        """
        self.__mfe = mfe
        self.__path_train = path_train
        self.__path_test = path_test
        self.__kmer = kmer
        self.__alphabet = alphabet

        self.__seqs_train = fn.load_file(path_train)
        self.__gc_train = fn.pandify(fn.calculate_gcpc(self.__seqs_train))
        self.__seqs_test = fn.load_file(path_test)
        self.__gc_test = fn.pandify(fn.calculate_gcpc(self.__seqs_test))

        if mfe and mfe_file_train == None and mfe_file_test == None:
            #   Implementing calculate_mfe function for training dataset
            self.__mfe_train = fn.pandify(fn.calculate_mfe(self.__seqs_train))
            #   Implementing calculate_mfe function for testing dataset
            self.__mfe_test = fn.pandify(fn.calculate_mfe(self.__seqs_test))
        elif mfe and mfe_file_train != None and mfe_file_test != None:
            #   Implementing loading mfe function for training dataset
            self.__mfe_train = fn.pandify(fn.calculate_mfe(self.__seqs_train, mfe_file_train))
            #   Implementing loading mfe function for testing dataset
            self.__mfe_test = fn.pandify(fn.calculate_mfe(self.__seqs_test, mfe_file_test))
        else:
            print("Minimum free energies were not calculated")



    def get_train_data(self, jth=2):
        if self.__nvc_train == None:
            self.__nvc_train = fn.pandify(fn.natural_vector(self.__seqs_train, \
                                                            cov = True, \
                                                            norm = False, \
                                                            jth=jth))
        return (self.__nvc_train.loc[:,1:].to_numpy(), \
                self.__gc_train.loc[:,1:].to_numpy(), \
                self.__mfe_train.loc[:, 1:].to_numpy())

    def get_test_data(self, jth=2):
        if self.__nvc_test == None:
            self.__nvc_test = fn.pandify(fn.natural_vector(self.__seqs_test, \
                                                           cov = True, \
                                                           norm = False, \
                                                           jth=jth))
        return (self.__nvc_test.loc[:,1:].to_numpy(), \
                self.__gc_test.loc[:,1:].to_numpy(), \
                self.__mfe_test.loc[:,1:].to_numpy())

    def get_train_bow(self):
        if self.__bow_train == None:
            self.__bow_train = fn.pandify(fn.create_BoW(self.__seqs_train, \
                    k = self.__kmer, alph = self.__alphabet))

        if self.__mfe:
            return (self.__bow_train.loc[:,1:].to_numpy(), \
                    self.__gc_train.loc[:,1:].to_numpy(), \
                    self.__mfe_train.loc[:,1:].to_numpy())
        else:
             return (self.__bow_train.loc[:,1:].to_numpy(), \
                    self.__gc_train.loc[:,1:].to_numpy())
           

    def get_test_bow(self):
        if self.__bow_test == None:
            self.__bow_test = fn.pandify(fn.create_BoW(self.__seqs_test, \
                    k = self.__kmer, alph = self.__alphabet))
        if self.__mfe:
            return (self.__bow_test.loc[:,1:].to_numpy(), \
                    self.__gc_test.loc[:,1:].to_numpy(), \
                    self.__mfe_test.loc[:,1:].to_numpy())
        else:
            return (self.__bow_test.loc[:,1:].to_numpy(), \
                    self.__gc_test.loc[:,1:].to_numpy())


    def get_train_fcgr(self):
        if self.__fcgr_train == None:
            self.__fcgr_train = fn.frequency_CGR(fn.chaos_game_representation(self.__seqs_train))
        return (self.__fcgr_train, self.__gc_train.loc[:,1:].to_numpy(), self.__mfe_train.loc[:,1:].to_numpy())

    def get_test_fcgr(self):
        if self.__fcgr_test == None:
            self.__fcgr_test = fn.frequency_CGR(fn.chaos_game_representation(self.__seqs_test))
        return (self.__fcgr_test, self.__gc_test.loc[:,1:].to_numpy(), self.__mfe_test.loc[:,1:].to_numpy())

    def get_train_tsmnv(self, jth=2, remake = False):
        if not isinstance(self.__tsmnv_train, fn.pd.DataFrame) or remake:
            self.__tsmnv_train = fn.TSM_to_natural_vector(fn.three_sequence_method(self.__seqs_train), jth=jth)
        return(self.__tsmnv_train, self.__gc_train.loc[:,1:].to_numpy(), self.__mfe_train.loc[:,1:].to_numpy())

    def get_test_tsmnv(self, jth=2, remake = False):
        if not isinstance(self.__tsmnv_test, fn.pd.DataFrame) or remake:
            self.__tsmnv_test = fn.TSM_to_natural_vector(fn.three_sequence_method(self.__seqs_test), jth=jth)
        return(self.__tsmnv_test, self.__gc_test.loc[:,1:].to_numpy(), self.__mfe_test.loc[:,1:].to_numpy())




        
class DataLoader_for_pairs:
    """
        This class is for loading the table of sequence pairs
        and percentage of identity
    """
    __table_train_path  = None
    __table_test_path   = None
    __table_train       = None
    __table_test        = None
    __k                 = None
    __alph              = None

    __table_nv_cov_train= None
    __table_nv_cov_test = None

    __table_bow_train   = None
    __table_bow_test    = None

    __table_fcgr_train  = None
    __table_fcgr_test   = None

    __table_tsmnv_train = None
    __table_tsmnv_test  = None
    
    def __init__(self, table_train_path, table_test_path, kmer = 4, alph = ["A", "C", "G", "T"]):
        """
            Initializer.
        """
        self.__table_train_path = table_train_path
        self.__table_test_path = table_test_path
        self.__k = kmer
        self.__alph = alph
        
        self.__table_train = pd.read_csv(self.__table_train_path, sep = '\t')
        self.__table_test = pd.read_csv(self.__table_test_path, sep = '\t')

    def get_nv_cov_tables(self):
        """
            Creates the table with the two natural vectors corresponding to the two
            input sequences for every regestry of the table.
            Returns a table with the natural vectors and the percentage of identity.
        """
        return (self.__table_nv_cov_train, self.__table_nv_cov_test)

    def get_nv_cov_data(self):

        return (np.array(self.__table_nv_cov_train.iloc[:, 0].to_list()), \
                np.array(self.__table_nv_cov_train.iloc[:, 1].to_list()), \
                np.array(self.__table_nv_cov_test.iloc[:, 0].to_list()), \
                np.array(self.__table_nv_cov_test.iloc[:, 1].to_list()), \
                np.array(self.__table_nv_cov_train.iloc[:, 2].to_list()), \
                np.array(self.__table_nv_cov_test.iloc[:, 2].to_list()))

    def get_bow_data(self):

        return (np.array(self.__table_bow_train.iloc[:, 0].to_list()), \
                np.array(self.__table_bow_train.iloc[:, 1].to_list()), \
                np.array(self.__table_bow_test.iloc[:, 0].to_list()), \
                np.array(self.__table_bow_test.iloc[:, 1].to_list()), \
                np.array(self.__table_bow_train.iloc[:, 2].to_list()), \
                np.array(self.__table_bow_test.iloc[:, 2].to_list()))


    def get_fcgr_data(self):

        return (np.array(self.__table_fcgr_train.iloc[:, 0].to_list()), \
                np.array(self.__table_fcgr_train.iloc[:, 1].to_list()), \
                np.array(self.__table_fcgr_test.iloc[:, 0].to_list()), \
                np.array(self.__table_fcgr_test.iloc[:, 1].to_list()), \
                np.array(self.__table_fcgr_train.iloc[:, 2].to_list()), \
                np.array(self.__table_fcgr_test.iloc[:, 2].to_list()))


    def get_tsmnv_data(self):

        return (np.array(self.__table_tsmnv_train.iloc[:, 0].to_list()), \
                np.array(self.__table_tsmnv_train.iloc[:, 1].to_list()), \
                np.array(self.__table_tsmnv_test.iloc[:, 0].to_list()), \
                np.array(self.__table_tsmnv_test.iloc[:, 1].to_list()), \
                np.array(self.__table_tsmnv_train.iloc[:, 2].to_list()), \
                np.array(self.__table_tsmnv_test.iloc[:, 2].to_list()))



    #######################################################
    #######################################################
    ###                                                 ###
    ###   XXX    GENERATOR METHODS OF DATASETS   XXX    ###
    ###                                                 ###
    #######################################################
    #######################################################


    def generate_nv_cov_tables(self):
        """
            Creates the table with the two natural vectors corresponding to the two
            input sequences for every regestry of the table.
            Returns a table with the natural vectors and the percentage of identity.
        """
        s1, s2, pi, st1, st2, pti = self.__pandas_to_dict()   
        nv1 = fn.natural_vector(s1, cov = True, norm = False)
        nv2 = fn.natural_vector(s2, cov = True, norm = False)
        nvt1 = fn.natural_vector(st1, cov = True, norm = False)
        nvt2 = fn.natural_vector(st2, cov = True, norm = False)

        assert sum([i == j for i, j in zip(nv1.keys(), nv2.keys())]) == \
                self.__table_train.shape[0],\
                "Keys of nv1 and nv2 don't match on training table"
        assert sum([i == j for i, j in zip(nvt1.keys(), nvt2.keys())]) == \
                self.__table_test.shape[0],\
                "Keys of nv1 and nv2 don't match on testing table"

        self.__table_nv_cov_train = fn.pd.DataFrame({"nv_cov1" : nv1, \
                "nv_cov2" : nv2, "identity" : pi})
        self.__table_nv_cov_test = fn.pd.DataFrame({"nv_cov1" : nvt1, \
                "nv_cov2" : nvt2, "identity" : pti})


    def generate_bow_tables(self):
        """
            Generates pairs table with bow vectors
        """
        s1, s2, pi, st1, st2, pti = self.__pandas_to_dict()
        b1 = fn.create_BoW(s1, k = self.__k)
        b2 = fn.create_BoW(s2, k = self.__k)
        bt1 = fn.create_BoW(st1, k = self.__k)
        bt2 = fn.create_BoW(st2, k = self.__k)
        assert sum([i == j for i, j in zip(b1.keys(), b2.keys())]) == \
                self.__table_train.shape[0],\
                "Keys of b1 and b2 don't match on training table"
        assert sum([i == j for i, j in zip(bt1.keys(), bt2.keys())]) == \
                self.__table_test.shape[0],\
                "Keys of bt1 and bt2 don't match on testing table"

        self.__table_bow_train = fn.pd.DataFrame({"bow_train1" : b1, \
                "bow_train2" : b2, "identity" : pi})
        self.__table_bow_test = fn.pd.DataFrame({"bow_test1" : bt1, \
                "bow_test2" : bt2, "identity" : pti})



    def generate_fcgr_tables(self):
        """
            Generates pairs table with fcgr vectors
        """
        
        def reshape_here(data):
            return data.reshape(data.shape[0], data.shape[1]**2)

        s1, s2, pi, st1, st2, pti = self.__pandas_to_dict()
        f1 = fn.frequency_CGR((fn.chaos_game_representation(s1)))
        f2 = fn.frequency_CGR((fn.chaos_game_representation(s2)))
        ft1 = fn.frequency_CGR((fn.chaos_game_representation(st1)))
        ft2 = fn.frequency_CGR((fn.chaos_game_representation(st2)))
        assert sum([i == j for i, j in zip(f1[0], f2[0])]) == \
                self.__table_train.shape[0],\
                "Keys of f1 and f2 don't match on training table"
        assert sum([i == j for i, j in zip(ft1[0], ft2[0])]) == \
                self.__table_test.shape[0],\
                "Keys of ft1 and ft2 don't match on testing table"

        f1 = reshape_here(f1[1])
        f2 = reshape_here(f2[1])
        ft1 = reshape_here(ft1[1])
        ft2 = reshape_here(ft2[1])

        self.__table_fcgr_train = fn.pd.DataFrame({"fcgr_train1" : [i for i in f1], \
                "bow_train2" : [i for i in f2], "identity" : pi.values()})
        self.__table_fcgr_test = fn.pd.DataFrame({"fcgr_test1" : [i for i in ft1], \
                "bow_test2" : [i for i in ft2], "identity" : pti.values()})



    def generate_tsmnv_tables(self):
        """
            Generates pairs table with tsmnv vectors
        """
        s1, s2, pi, st1, st2, pti = self.__pandas_to_dict()
        pi = {str(k): v for k, v in pi.items()}
        pti = {str(k): v for k,v in pti.items()}
        t1 = fn.TSM_to_natural_vector(fn.three_sequence_method(s1))
        t2 = fn.TSM_to_natural_vector(fn.three_sequence_method(s2))
        tt1 = fn.TSM_to_natural_vector(fn.three_sequence_method(st1))
        tt2 = fn.TSM_to_natural_vector(fn.three_sequence_method(st2))

        assert sum([i == j for i, j in zip(t1.keys(), t2.keys())]) == \
                self.__table_train.shape[0],\
                "Keys of b1 and b2 don't match on training table"
        assert sum([i == j for i, j in zip(tt1.keys(), tt2.keys())]) == \
                self.__table_test.shape[0],\
                "Keys of bt1 and bt2 don't match on testing table"
        self.__table_tsmnv_train = fn.pd.DataFrame({"tsmnv_train1" : t1, \
                "tsmnv_train2" : t2, "identity" : pi})
        self.__table_tsmnv_test = fn.pd.DataFrame({"tsmnv_test1" : tt1, \
                "tsmnv_test2" : tt2, "identity" : pti})
   

    def __pandas_to_dict(self):

        return(self.__table_train.loc[:,"sequence1"].to_dict(), \
        self.__table_train.loc[:,"sequence2"].to_dict(), \
        self.__table_train.loc[:, "identity"].to_dict(), \
        self.__table_test.loc[:,"sequence1"].to_dict(), \
        self.__table_test.loc[:,"sequence2"].to_dict(), \
        self.__table_test.loc[:, "identity"].to_dict())



    def minmax_norm(self, data):
        for i in range(len(data)):
            mins = np.min(data[i], axis=1, keepdims=True)
            maxs = np.max(data[i], axis=1, keepdims=True)
            data[i] = (data[i] - mins)/(maxs - mins)


class DataLoader_for_categ:

    """
        DataLoader for categorical data
    """
    
    __kmer          = None
    __alph          = None
    __train_path    = None
    __train_files   = None
    __train_seqs    = None
    __train_labels  = None

    __test_path     = None
    __test_files    = None
    __test_seqs     = None
    __test_labels   = None

    __nvc_train     = None
    __nvc_test      = None
    __nvc32_train   = None
    __nvc32_test    = None
    __bow_train     = None
    __bow_test      = None
    __fcgr_train    = None
    __fcgr_test     = None
    __tsmnv_train   = None
    __tsmnv_test    = None

    __shuffle       = None

    def __init__(self, train_path, test_path, kmer = 4, alph = ["A", "C", "G", "T"], file_extension = 'fa', shuffle = True):
        """
            Initializer method
        """
        self.__shuffle = shuffle
        self.__kmer = kmer
        self.__alphabet = sorted(alph)
        self.__train_path = train_path
        self.__test_path = test_path

        self.__train_files = sorted([f'{self.__train_path}/{f}' \
                for f in os.listdir(self.__train_path) \
                if f.endswith(file_extension)])
        print("Order of the files")
        for i in range(len(self.__train_files)):
            print(f'{self.__train_files[i]} - {i}')

        self.__test_files = sorted([f'{self.__test_path}/{f}' \
                for f in os.listdir(self.__test_path) \
                if f.endswith(file_extension)])
        print("Order of the files")
        for i in range(len(self.__test_files)):
            print(f'{self.__test_files[i]} - {i}')

        self.__nvc_train    = None
        self.__nvc_test     = None

        self.__train_seqs = {}
        self.__test_seqs = {}
        self.__train_labels = np.zeros(0)
        self.__test_labels = np.zeros(0)
        for i in range(len(self.__train_files)):
            tmp_seqs = fn.load_file(self.__train_files[i])
            len_tmp_seqs = len(tmp_seqs)
            self.__train_seqs.update(tmp_seqs) #XXX: HERE IS THE BUG!!!
            print(len(self.__train_seqs))   #XXX: DEBUG
            self.__train_labels = np.concatenate([self.__train_labels, np.repeat(i, len_tmp_seqs)], axis = 0)

        print(len(self.__train_seqs))   #XXX: DEBUG
        print(len(self.__train_labels))        

        for i in range(len(self.__test_files)):
            tmp_seqs = fn.load_file(self.__test_files[i])
            len_tmp_seqs = len(tmp_seqs)
            self.__test_seqs.update(tmp_seqs)   # XXX: HERE IS THE BUG!!!
            print(len(self.__test_seqs))    #XXX: DEBUG
            self.__test_labels = np.concatenate([self.__test_labels, np.repeat(i, len_tmp_seqs)], axis = 0)

        print(len(self.__test_seqs))    # XXX: DEBUG
        print(len(self.__test_labels))

        self.__train_labels = self.__train_labels.astype(np.int64)
        self.__test_labels = self.__test_labels.astype(np.int64)

        del(tmp_seqs)
        del(len_tmp_seqs)

        ###XXX                              XXX###
        ###     DUMMY CODING FOR LABELS.    XXX###
        ###XXX                              XXX###
        
        self.__train_flatten_labels = self.__train_labels.copy()
        nrows = len(self.__train_labels)
        ncols = len(np.unique(self.__train_labels))
        mat = np.zeros((nrows, ncols))
        for i in np.arange(nrows):
            mat[i][self.__train_labels[i]] = 1
        self.__train_labels = mat
        
        self.__test_flatten_labels = self.__test_labels.copy()
        nrows = len(self.__test_labels)
        ncols = len(np.unique(self.__test_labels))
        mat = np.zeros((nrows, ncols))
        for i in np.arange(nrows):
            mat[i][self.__test_labels[i]] = 1
        self.__test_labels = mat


    
    def get_nv_data(self):
        """
            Retrieving natural vectors
        """

        indexes_train = list(np.arange(len(self.__nvc_train.loc[:,1:].to_numpy())))
        indexes_test = list(np.arange(len(self.__nvc_test.loc[:,1:].to_numpy())))

        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)
        
        if self.__shuffle:
            return (self.__nvc_train.loc[:,1:].to_numpy()[indexes_train], \
                    self.__nvc_test.loc[:,1:].to_numpy()[indexes_test], \
                    self.__train_labels[indexes_train], \
                    self.__test_labels[indexes_test], \
                    self.__train_flatten_labels[indexes_train], \
                    self.__test_flatten_labels[indexes_test])
        else:
            return (self.__nvc_train.loc[:,1:].to_numpy(), \
                    self.__nvc_test.loc[:,1:].to_numpy(), \
                    self.__train_labels, \
                    self.__test_labels, \
                    self.__train_flatten_labels, \
                    self.__test_flatten_labels)



    def get_nv32_data(self):
        """
            Retrieves natural vectors of 32 dimensions
        """
        indexes_train = list(np.arange(len(self.__nvc32_train.loc[:,1:].to_numpy())))
        indexes_test = list(np.arange(len(self.__nvc32_test.loc[:,1:].to_numpy())))

        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)

        return (self.__nvc32_train.loc[:,1:].to_numpy()[indexes_train], \
                self.__nvc32_test.loc[:,1:].to_numpy()[indexes_test], \
                self.__train_labels[indexes_train], \
                self.__test_labels[indexes_test])


    def get_bow_data(self):
        """
            Retrieves BoW vectors.
        """

        indexes_train = list(np.arange(len(self.__bow_train.loc[:,1:].to_numpy())))
        indexes_test = list(np.arange(len(self.__bow_test.loc[:,1:].to_numpy())))

        if self.__shuffle:
            for _ in range(10):
                np.random.shuffle(indexes_train)
                np.random.shuffle(indexes_test)

        return (self.__bow_train.loc[:,1:].to_numpy()[indexes_train], \
                self.__bow_test.loc[:,1:].to_numpy()[indexes_test], \
                self.__train_labels[indexes_train], \
                self.__test_labels[indexes_test], \
                self.__train_flatten_labels[indexes_train], \
                self.__test_flatten_labels[indexes_test])

    def get_fcgr_data(self):
        """
            Returns the Frequency of Chaos Game Representation (fcgr) of sequences.
        """
        indexes_train = list(np.arange(len(self.__fcgr_train)))
        indexes_test = list(np.arange(len(self.__fcgr_test)))

        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)

        return (self.__fcgr_train[indexes_train], \
                self.__fcgr_test[indexes_test], \
                self.__train_labels[indexes_train], \
                self.__test_labels[indexes_test])

    def get_tsmnv_data(self):
        """
            Retrieves Three Sequences Method (TSM) Natural Vector.
        """
        indexes_train = list(np.arange(len(self.__tsmnv_train)))
        indexes_test = list(np.arange(len(self.__tsmnv_test)))

        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)
        
        if self.__shuffle:
            return (self.__tsmnv_train[indexes_train], \
                    self.__tsmnv_test[indexes_test], \
                    self.__train_labels[indexes_train], \
                    self.__test_labels[indexes_test], \
                    self.__train_flatten_labels[indexes_train], \
                    self.__test_flatten_labels[indexes_test])
        else:
            return (self.__tsmnv_train, \
                    self.__tsmnv_test, \
                    self.__train_labels, \
                    self.__test_labels, \
                    self.__train_flatten_labels, \
                    self.__test_flatten_labels)


    def generate_nv_data(self):
        """
            Generating natural vectors
        """
        if self.__nvc_train == None:
            self.__nvc_train = fn.pandify(fn.natural_vector(self.__train_seqs, \
                                                            alph = self.__alphabet, \
                                                            cov = True, \
                                                            norm = False))

        if self.__nvc_test == None:
            self.__nvc_test = fn.pandify(fn.natural_vector(self.__test_seqs, \
                                                            alph = self.__alphabet, \
                                                            cov = True, \
                                                            norm = False))

    def generate_nv32_data(self):
        """
            Generates Natural Vectors of 32 dimensions
        """
        if self.__nvc32_train == None:
            self.__nvc32_train = fn.pandify(fn.natural_vector(self.__train_seqs, \
                                                            cov = True, \
                                                            norm = False, \
                                                            jth = 7))

        if self.__nvc32_test == None:
            self.__nvc32_test = fn.pandify(fn.natural_vector(self.__test_seqs, \
                                                            cov = True, \
                                                            norm = False, \
                                                            jth = 7))

    def generate_bow_data(self):
        """
            Generates BoW vectors
        """

        if self.__bow_train == None:
            self.__bow_train = fn.pandify(fn.create_BoW(self.__train_seqs, \
                    k = self.__kmer, alph = self.__alphabet))
        if self.__bow_test == None:
            self.__bow_test = fn.pandify(fn.create_BoW(self.__test_seqs, \
                    k = self.__kmer, alph = self.__alphabet))

    def generate_fcgr_data(self):
        """
            Generates FCGR vectors
        """

        if self.__fcgr_train == None:
            (_, self.__fcgr_train) = fn.frequency_CGR(fn.chaos_game_representation(self.__train_seqs))
            self.__fcgr_train = self.__fcgr_train.reshape((self.__fcgr_train.shape[0], self.__fcgr_train.shape[1] * self.__fcgr_train.shape[2]))
        if self.__fcgr_test == None:
            (_, self.__fcgr_test) = fn.frequency_CGR(fn.chaos_game_representation(self.__test_seqs))
            self.__fcgr_test = self.__fcgr_test.reshape((self.__fcgr_test.shape[0], self.__fcgr_test.shape[1] * self.__fcgr_test.shape[2]))


    def generate_tsmnv_data(self, jth=2):
        """
            Generates TSM Natural Vectors.
        """
        if self.__tsmnv_train == None:
            self.__tsmnv_train = fn.TSM_to_natural_vector(fn.three_sequence_method(self.__train_seqs), jth=jth)
            self.__tsmnv_train = np.array(list(self.__tsmnv_train.values()))
            self.__tsmnv_train = self.__tsmnv_train.reshape((self.__tsmnv_train.shape[0], \
                    self.__tsmnv_train.shape[1], \
                    self.__tsmnv_train.shape[2], 1))

        if self.__tsmnv_test == None:
            self.__tsmnv_test = fn.TSM_to_natural_vector(fn.three_sequence_method(self.__test_seqs), jth=jth)
            self.__tsmnv_test = np.array(list(self.__tsmnv_test.values()))
            self.__tsmnv_test = self.__tsmnv_test.reshape((self.__tsmnv_test.shape[0], \
                    self.__tsmnv_test.shape[1], \
                    self.__tsmnv_test.shape[2], 1))

    def minmax_norm(self, data):
        """
            MinMax normalizing numpy arrays with shape of 2  dimensions
        """
        for i in range(len(data)):
            mins = np.min(data[i], axis=1, keepdims = True)
            maxs = np.max(data[i], axis=1, keepdims = True)
            data[i] = (data[i]-mins) / (maxs-mins)




class TableGenerator:
    """
        Data tables generator
    """

    __train_seqs = None

    __test_seqs = None

    def __init__(self, train_seqs = None, test_seqs = None):

        self.__train_seqs = fn.load_file(train_seqs)
        self.__test_seqs = fn.load_file(test_seqs)

    def generate_random_seqs(self, filename, alph = ["A", "C", "G", "T"], \
            sizes = [200, 60], num_seqs_bysize = 10, iterations = 100):
        seqs = fn.generate_random_seqs(alph, sizes, num_seqs_bysize)
        for i in range(iterations):
            seqs = fn.np.concatenate([seqs, \
                    fn.generate_random_seqs(alph, sizes, num_seqs_bysize)])

        the_big_string = []
        for i in range(len(seqs)):
            the_big_string.append(f'rand_{i}\n{seqs[i]}\n')
        the_big_string = "".join(the_big_string)
        
        with open(filename, "w") as fh:
            fh.write(the_big_string)
    
    def generate_table_seq_pairs(self, filename, num_of_pairs, \
            save = False, outputfile = "pairs_seqs.tab"):
        """
            Generates the table with the sequences pairs
            and the perrcentage of guanine and cytocines.
        """

        seqs = fn.load_file(filename)
        self.__table_seqs_pairs = fn.make_table_2_seqs_pident(seqs, num_of_pairs)

        if save:
            self.__table_seqs_pairs.to_csv(outputfile, sep = '\t', index = None, quoting = None)


class Dispatcher:
    """
        Automatic data dispatcher
    """
    @staticmethod
    def bow_data(dirs, kmer, alph, file_extension):
        """
            Initializes the Automatic data dispatcher of datasets
            dirs list[str, str]: Paths where training and testing datasets are
            kmer int: Kmer size
            alph list[str*]: alphabet
            file_extension str: file extension e.g. 'fa', 'mfe'
            preprocess str: Selects the preprocessing method.
        """
        
        dseq = DataLoader_for_categ(dirs[0], dirs[1], kmer = kmer, alph = alph[0], \
                file_extension = file_extension[0], shuffle = False)
        dstr = DataLoader_for_categ(dirs[0], dirs[1], kmer = kmer, alph = alph[1], \
                file_extension = file_extension[1], shuffle = False)
        dseq.generate_bow_data()
        dstr.generate_bow_data()

        *seq, = dseq.get_bow_data()
        *stru, = dstr.get_bow_data()

        keep = np.where(seq[0].sum(axis=1) > 0)
        seq[0] = seq[0][keep]
        seq[4] = seq[4][keep]
        seq[4] = seq[4].reshape((seq[4].shape[0], 1))
        keep = np.where(seq[1].sum(axis=1) > 0)
        seq[1] = seq[1][keep]
        seq[5] = seq[5][keep]
        seq[5] = seq[5].reshape((seq[5].shape[0], 1))
        d = [seq[0], seq[1]]
        dseq.minmax_norm(d)
        seq[0] = d[0]
        seq[1] = d[1]

        keep = np.where(stru[0].sum(axis=1) > 0)
        stru[0] = stru[0][keep]
        stru[4] = stru[4][keep]
        stru[4] = stru[4].reshape((stru[4].shape[0], 1))
        keep = np.where(stru[1].sum(axis=1) > 0)
        stru[1] = stru[1][keep]
        stru[5] = stru[5][keep]
        stru[5] = stru[5].reshape((stru[5].shape[0], 1))
        d = [stru[0], stru[1]]
        dstr.minmax_norm(d)
        stru[0] = d[0]
        stru[1] = d[1]
        
        indexes_train = np.arange(seq[0].shape[0])
        indexes_test = np.arange(seq[1].shape[0])
        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)
        
        seq[0] = seq[0][indexes_train]
        stru[0] = stru[0][indexes_train]
        seq[4] = seq[4][indexes_train]

        seq[1] = seq[1][indexes_test]
        stru[1] = stru[1][indexes_test]
        seq[5] = seq[5][indexes_test]

        return ([seq[0], stru[0], seq[4]], \
                [seq[1], stru[1], seq[5]])

    @staticmethod
    def nv_data(dirs, kmer, alph, file_extension):
        """
            Retrieves the natural vectors given a sequence.
        """
        
        dseq = DataLoader_for_categ(dirs[0], dirs[1], kmer = kmer, alph = alph[0], \
                file_extension = file_extension[0], shuffle = False)
        dstr = DataLoader_for_categ(dirs[0], dirs[1], kmer = kmer, alph = alph[1], \
                file_extension = file_extension[1], shuffle = False)
        dseq.generate_nv_data()
        dstr.generate_nv_data()

        *seqs, = dseq.get_nv_data()
        *stru, = dstr.get_nv_data()

        keep = np.where(seqs[0].sum(axis=1) > 0)
        seqs[0] = seqs[0][keep]
        seqs[4] = seqs[4][keep]
        seqs[4] = seqs[4].reshape((seqs[4].shape[0], 1))
        keep = np.where(seqs[1].sum(axis=1) > 0)
        seqs[1] = seqs[1][keep]
        seqs[5] = seqs[5][keep]
        seqs[5] = seqs[5].reshape((seqs[5].shape[0], 1))
        d = [seqs[0], seqs[1]]
        dseq.minmax_norm(d)
        seqs[0] = d[0]
        seqs[1] = d[1]

        keep = np.where(stru[0].sum(axis=1) > 0)
        stru[0] = stru[0][keep]
        stru[4] = stru[4][keep]
        stru[4] = stru[4].reshape((stru[4].shape[0], 1))
        keep = np.where(stru[1].sum(axis=1) > 0)
        stru[1] = stru[1][keep]
        stru[5] = stru[5][keep]
        stru[5] = stru[5].reshape((stru[5].shape[0], 1))
        d = [stru[0], stru[1]]
        dstr.minmax_norm(d)
        stru[0] = d[0]
        stru[1] = d[1]

        indexes_train = np.arange(seqs[0].shape[0])
        indexes_test = np.arange(seqs[1].shape[0])
        for _ in range(10):
            np.random.shuffle(indexes_train)
            np.random.shuffle(indexes_test)
        
        seqs[0] = seqs[0][indexes_train]
        stru[0] = stru[0][indexes_train]
        seqs[4] = seqs[4][indexes_train]

        seqs[1] = seqs[1][indexes_test]
        stru[1] = stru[1][indexes_test]
        seqs[5] = seqs[5][indexes_test]

        return ([seqs[0], stru[0], seqs[4]], \
                [seqs[1], stru[1], seqs[5]])
        


    @staticmethod
    def tsmnv_data(dirs, kmer, alph, file_extension, jth=2):
        """
            Retrieves train and test tsmnv datasets
        """
        dseq = DataLoader_for_categ(dirs[0], dirs[1], kmer = kmer, alph = alph[0], \
                file_extension = file_extension[0], shuffle = False)
        dseq.generate_tsmnv_data(jth=jth)

        *seqs, = dseq.get_tsmnv_data()

        return seqs

        



