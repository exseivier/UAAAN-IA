
#
#   functions.py
#   Module of function definitions for calculating Natural Vectors alone
#   and wth covariates, and all claculus needed for datasets.py.
#
#   Author:     Javier Montalvo-Arredondo.
#   Contact:    Universidad Autónoma Agraria Antonio Narro
#               División de Ingeniería
#               Departamento de Ciencias Básicas
#               Clazada Antonio Narro, 1923, Col. Buenavista CP. 25315
#               Saltillo Coahuila México
#               Tel. 844-411-0200.
#               buitrrejma@gmail.com
#   Version:    0.00
#

import numpy as np
import pandas as pd
import subprocess as sup
from sklearn import linear_model
import matplotlib.pyplot as plt
from Bio.Align import PairwiseAligner
import os
from tqdm import tqdm

#####################################
##                                  #
##      DATA STRUCTURES XXX         #
##                                  #
#####################################

##  This data structure is used in chaos_game_representation function
##
CGR_dict = {
        "A" : (0,0),
        "C" : (0,1),
        "G" : (1,0),
        "T" : (1,1)
        }

aligner = PairwiseAligner()
aligner.mode = 'local'

#####################################
##                                  #
##      END DATA STRUCUTRES XXX     #
##                                  #
#####################################

def load_file(path):
    """
        Loads a fasta file and stores into a dictionary.
    """
    with open(path, "r") as fh:
        seqs = fh.read()

    seqs = seqs.split(">")
    seqs.pop(0)
    seqs = {s.split("\n")[0] : "".join(s.split("\n")[1:]).upper() for s in seqs}

    return seqs

def pandify(obj):
    """
        Pandify dictionaries

    """
    df = pd.concat([pd.DataFrame(list(obj.keys())), pd.DataFrame(list(obj.values()))], axis = 1)
    df.columns = pd.Index(list(range(df.shape[1])))
    return df    

def natural_vector(seqs, cov = False, alph = ["A", "C", "G", "T"], norm = False, jth = 2):
    """

    """
    output_dic = {}
    for skey, seq in tqdm(seqs.items(), desc = 'Calculating NVs from input sequences'):
        L = sorted(alph)
#        j = jth
        w = {}
        n = {}
        m = {}
        D = {}
        Cov = {}
        n_vec = []
        m_vec = []
        D_vec = []
        Cov_vec = []
        for k in L:
            w[k] = [1 if s == k else 0 for s in seq]
            n[k] = sum(w[k])
            m[k] = sum([((i+1)*w[k][i])/n[k] \
                    if n[k] > 0 else 0\
                    for i in range(len(w[k]))])

            n_vec.append(n[k])
            m_vec.append(m[k])

            for j in range(2, jth+1):
                D[k] = sum([(((i+1)-m[k])**(j))*(w[k][i])/((n[k]**(j-1)) * (len(seq)**(j-1))) \
                    if n[k] > 0 else 0\
                    for i in range(len(w[k]))])
                D_vec.append(D[k])

        if cov:
            comb = []
            for i in range(len(L)):
                for j in range(i+1, len(L)):
                    comb.append(f'{L[i]}{L[j]}')
        
            for c in comb:
                k, l = list(c)
                Cov[c] = sum([ (w[k][i] or w[l][i]) * ( (((i+1) - m[k]) * ((i+1) - m[l])) / (len(seq) * (n[k]**(1/2)) * (n[l]**(1/2))) ) \
                        if n[k] > 0 and n[l] > 0 else 0\
                        for i in range(len(w[k]))])
                Cov_vec.append(Cov[c])
    
        out_vec = []
        out_vec.extend(n_vec)
        out_vec.extend(m_vec)
        out_vec.extend(D_vec)
        if cov:
            out_vec.extend(Cov_vec)

        output_dic[skey] = np.array([round(i, 4) for i in out_vec], dtype = np.float64)
        if norm:
            output_dic[skey] = (output_dic[skey] - output_dic[skey].min()) / (output_dic[skey].max() - output_dic[skey].min())
    return output_dic

def create_BoW(seqs, k, alph = ["A", "C", "G", "T"]):
    """
        Creates kmer frequencies vectors (a.k.a. BoW)
    """
    alph = sorted(alph)
    vec1 = alph.copy()
    vec = alph.copy()
    for i in range(k-1):
        tmp = []
        for s1 in vec1:
            for s2 in vec:
                tmp.append(f'{s1}{s2}')
        vec = tmp.copy()
    
    vec = sorted(vec)
    kmers_dict = {k : 0 for k in vec}
    output_dict = {}
    for key, seq in tqdm(seqs.items(), desc = 'Building BoW'):
        seq = seq.upper()
        for i in range(len(seq)-k):
            kmer = seq[i : i+k]
            if sum([kmer.count(l) for l in "RYMKSWBDHVN"]) > 0:
                continue
            kmers_dict[seq[i : i+k]] += 1
        output_dict[key] = list(kmers_dict.values())
        
        for key in kmers_dict.keys():
            kmers_dict[key] = 0

    return output_dict


def calculate_gcpc(seqs):
    """
        Calculates guanine and cytosine percentage.
    """
    gcpc = {}
    for skey, seq in seqs.items():
        gc = seq.count('G') + seq.count('C')
        gc = gc/len(seq)
        gcpc[skey] = round(gc*100, 4)

    return gcpc


def calculate_mfe(seqs, mfe_file = None):
    """
        Calculates the minimum free energy (MFE) given a set of sequences
        stored in a dictionary {seqs}.
    """
    if mfe_file == None:
        print(f"File: {mfe_file}")
        with open("out.tmp", "w") as fh:
            big_sequence = []
            for k, s in seqs.items():
                big_sequence.append(f">{k}\n{s}\n")
            total = len(big_sequence)
            big_sequence = "".join(big_sequence)
            fh.write(big_sequence)
    
        with open("out.tmp", "r") as fhin, open("mfe.tmp", "w") as fhout:
            t = tqdm(range(total), desc = "Calculating MFE")
            p1 = sup.Popen(["RNAfold", "--noPS", "--job=0"], stdin = fhin, stdout = fhout)
            while p1.poll() == None:
                ps = sup.Popen(["sleep", "1"])
                ps.communicate()
                p2 = sup.Popen(["grep", "-c", ">", "mfe.tmp"], stdout = sup.PIPE)
                out, err = p2.communicate()
                t.n = int(out.decode())
                t.display()
                ps.kill()
                p2.kill()
            p1.communicate()
    
        with open("mfe.tmp", "r") as fh_mfe, open("out.tmp", "r") as fh_seq:
            mfe = fh_mfe.read()
            seq = fh_seq.read()
    
        mfe = mfe.split(">")
        mfe.pop(0)
        seq = seq.split(">")
        seq.pop(0)

        mfe = {f'{m.split("\n")[0]}' : float(m.split(" ")[-1].strip("\n").strip("(").strip(")")) for m in mfe}
        seq = {s.split("\n")[0] : "".join(s.split("\n")[1:]) for s in seq}
        
        for k, v in mfe.items():
            mfe[k] = round(mfe[k]/len(seq[k]), 4)
    
        os.remove("out.tmp")
        os.remove("mfe.tmp")

    elif mfe_file != None:
        print(f"File: {mfe_file}")
        with open(mfe_file, "r") as fh_mfe:
            mfe = fh_mfe.read()
    
        mfe = mfe.split(">")
        mfe.pop(0)
        mfe = {f'{m.split("\n")[0]}' : float(m.split(" ")[-1].strip("\n").strip("(").strip(")")) for m in mfe}
        
        for k, v in mfe.items():
            mfe[k] = round(mfe[k]/len(seqs[k]), 4)

    else:
        print("Unknown macross and directives in calculate_mfe function")
        print("Returning None.")
        return None

    return mfe

def chaos_game_representation(seqs):
    """
        Returns matrices of R**(2n)
        where n is the seq length.
    """
    output_dict = {}
    x0 = np.array([0.5,0.5], dtype = np.float64)
    for key, seq in tqdm(seqs.items(), desc = 'Building the CGR matrix'):
        xf = np.zeros((len(seq), 2), dtype = np.float64)
        x_0 = x0.copy()
        for i in range(len(seq)):
            if seq[i] in "RYMKSWBDHVN":
                continue
            xf[i] = x_0 + 0.5 * (CGR_dict[seq[i]] - x_0)
            x_0 = xf[i]
        output_dict[key] = xf

    return output_dict

def frequency_CGR(coords, mat_dim = 10):
    """
        Discretization of CGR data
    """
    keys = []
    fcgr_mat = np.zeros((len(coords), mat_dim, mat_dim, 1), dtype = np.int64)
    i = 0
    for key, values in tqdm(coords.items(), desc = 'Calculating frequencies.'):
        keys.append(key)
        for value in values:
            discrete_coords = (value * mat_dim).round()
            discrete_coords = discrete_coords.astype(np.int64)
            fcgr_mat[i][discrete_coords[0]-1][discrete_coords[1]-1] += 1
        i += 1

    return (keys, fcgr_mat)


def dnaw_1d(seqs):
    """
        DNA-Walk (1D)

    """
    out_dict = {}
    x0 = 0
    for key, seq in seqs.items():
        x_0 = x0
        xf = np.zeros((len(seq),), dtype = np.float64)
        for i in range(len(seq)):
            xf[i] = x_0 +1 if seq[i] in "CT" else x_0 -1
            x_0 = xf[i]
        out_dict[key] = xf

    return out_dict

def dnaw_2d(seqs):
    """
        DNA-Walk (2D)

    """
    out_dict = {}
    x0 = 0+0.j
    for key, seq in seqs.items():
        x_0 = x0
        xf = np.zeros((len(seq),), dtype = np.complex64)
        for i in range(len(seq)):
            if seq[i] == "A":
                xf[i] = x_0 +1
            elif seq[i] == "G":
                xf[i] = x_0 -1
            elif seq[i] == "T":
                xf[i] = x_0 +1.j
            elif seq[i] == "C":
                xf[i] = x_0 -1.j
            else:
                xf[i] = x_0 +0+0.j
            x_0 = xf[i]
        out_dict[key] = xf

    return out_dict

def three_sequence_method(seqs):
    """
        The three sequences method
        Returns a matrix A_3xn

    """
    out_dict = {}
    for key, seq in tqdm(seqs.items(), desc = 'Building the TSM'):
        out_3seq = np.zeros((len(seq), 3), dtype = '<U1')
        for i in range(len(seq)):
            if seq[i] in 'BDHVN':
                continue
            out_3seq[i][0] = 'R' if seq[i] in 'RAG' else 'Y'
            out_3seq[i][1] = 'M' if seq[i] in 'MAC' else 'K'
            out_3seq[i][2] = 'W' if seq[i] in 'WAT' else 'S'
    
        out_dict[key] = out_3seq.T
    
    return out_dict




def TSM_to_natural_vector(tsm, jth = 2):
    """
        Calculates the natural vector for every sequence
        in "tsm" data structure.
    """
    out_dict = {}
    seqRY = {}
    seqMK = {}
    seqWS = {}
    for key, item in tqdm(tsm.items(), desc = 'Reshape matrix'):
        seqRY[f'{key}'] = "".join(item[0])
        seqMK[f'{key}'] = "".join(item[1])
        seqWS[f'{key}'] = "".join(item[2])

    nvcRY = natural_vector(seqRY, cov = True, alph = ["R", "Y"], jth=jth)
    nvcMK = natural_vector(seqMK, cov = True, alph = ["M", "K"], jth=jth)
    nvcWS = natural_vector(seqWS, cov = True, alph = ["W", "S"], jth=jth)

    for key in nvcRY.keys():
        out_dict[key] = np.concatenate([[nvcRY[key]], [nvcMK[key]], [nvcWS[key]]])
#        out_dict[key] = np.concatenate([nvcRY[key], nvcMK[key], nvcWS[key]])
    
    return out_dict
    #return np.array(list(out_dict.values()))


def one_hot_coding(seqs, alph = ['A', 'C', 'G', 'T'], fft = False):
    """
        Calculates the matrix X contained in R^(n_axn)
        based on one hot algorithm.
        Given A = {'A', 'C', 'G', 'T'}, then,
        
        x_ai = | 1 if si = A, 0 otherwise.
    """
    alph = sorted(alph)
    len_alph = len(alph)
    out_dict = {}

    if fft:
        for key, seq in seqs.items():
            
            len_seq = len(seq)
            matrix = np.zeros((len_alph, len_seq), dtype = np.int8)
            for i in range(len_seq):
                if seq[i] in "RYMKSWBDHVN":
                    continue
                matrix[alph.index(seq[i])][i] = 1

            matrix = np.fft.fft(matrix)
            out_dict[key] = matrix.copy()
    else:
        for key, seq in seqs.items():
            
            len_seq = len(seq)
            matrix = np.zeros((len_alph, len_seq), dtype = np.int8)
            for i in range(len_seq):
                if seq[i] in "RYMKSWBDHVN":
                    continue
                matrix[alph.index(seq[i])][i] = 1

            out_dict[key] = matrix.copy()

    return out_dict


def plot_results(testX, testY, axs, model):
    """
        Plots results from functions.py
    """
    output = model.predict(testX)
    output[np.isnan(output)] = 0
    lin_model = linear_model.LinearRegression()
    lin_model.fit(testY.round(1), output.round(1))
    output_pred = lin_model.predict(testY.round(1))

    axs.scatter(testY.round(1), output.round(1), s = 7)
    axs.plot(testY.round(1), output_pred.round(1), color = 'red')

##
##  Testing functions
##

def lempel_ziv_c(seq):
    """

    """
    D = {}
    w = ""
    c = ""
    LZ = 0
    for i in range(len(seq)):
        c = seq[i]
        wc = w+c
        if wc in D:
            w = wc
        else:
            D[wc] = True
            LZ += 1
            w = c
    
    return LZ

def lempel_ziv_c_2(seq):
    """

    """
    LZ = 1
    w = seq[0]
    for c in seq[1:]:
        wc = w+c
        if wc not in seq[:seq.index(wc)+1]:
            LZ += 1
            w = c
        else:
            w = wc

    return LZ

##########################################################################
##########################################################################
##  ID02*                                                        ID02*  ##
##  XXX                                                            XXX  ##
##      Helper functions for constructing datasets for predicting       ##
##      Percentage of identity between two sequences                    ##
##  XXX                                                            XXX  ##
##########################################################################
##########################################################################


def load_table(path):
    """
        Loads table with data of the two sequences related to
        percentage of identity calculated with the local alignment
        algorithm Smith-Watermann.
    """
    pass


def make_table_2_seqs_pident(seqs, num_of_pairs):
    """
        Creates the table with two sequences and the percentage of identity.
    """
    len_seqs = len(seqs)
    random_index = (np.random.rand(num_of_pairs,)*(len_seqs-1)).round().astype(np.int64)
    seq1 = [seqs[list(seqs.keys())[i]] for i in random_index]
    random_index = (np.random.rand(num_of_pairs,)*(len_seqs-1)).round().astype(np.int64)
    seq2 = [seqs[list(seqs.keys())[i]] for i in random_index]
    
    total_pident = []

    for i in range(num_of_pairs):
        aligns = aligner.align(seq1[i], seq2[i])
        i = 0
        pident = []
        while i < 5:
            try:
                a = next(aligns)
                pident.append(a.score / a.length)
                i += 1
            except Exception as e:
                print("Error in alignment!")
                pident.append(0)
                i += 1
        
        pident = round(max(pident)*100, 2)
        total_pident.append(pident)
    
    return pd.DataFrame({"sequence1" : seq1, "sequence2" : seq2, "identity" : total_pident})


def generate_random_seqs(alph = ["A", "C", "G", "T"], sizes = (200, 60), num_seqs_bysize = 100):
    """
        Generates the sequences with different percentage of GC and differnet size.
    """
    alph = sorted(alph)
    p = np.random.rand(4)
    p /= np.sum(p)   
    seqs = np.random.choice(alph, (num_seqs_bysize, sizes[0]), p = p)
    seqs = np.array(["".join(j) for j in [i for i in seqs]])   
    for size in range(sizes[0]-1, sizes[1]-1, -1):
        p = np.random.rand(4)
        p /= np.sum(p)
        tmp_seqs = np.random.choice(alph, (num_seqs_bysize, size), p = p)
        tmp_seqs = np.array(["".join(j) for j in [i for i in tmp_seqs]])
        seqs = np.concatenate([seqs, tmp_seqs], axis = 0)
        seqs = np.array(["".join(j) for j in [i for i in seqs]])

    return seqs


def edit_conf(conf):
    """
        Edits the conf data structure in an interactive way
    """

    for key_1, item_1 in conf.items():
        if isinstance(item_1, dict):
            print(f"{key_1}")
            for key_2, item_2 in item_1.items():
                ans = input(f"\t{key_2} = {item_2} OK? [y|new_data]: ")
                if ans.upper() != 'Y':
                    conf[key_1][key_2] = ans
        else:
            ans = input(f"{key_1} - {item_1}")
            if ans.upper() != 'Y':
                conf[key_1] = ans

class DataBuilder_CDS_INTERGENIC:

    @staticmethod
    def select_sequences(file: str, \
            size_range: list[int], \
            len_seq_threshold: int, \
            label: str, \
            num_of_seqs: int) -> dict:

        with open(file, "r") as fh:
            seqs = fh.read()

        seqs = seqs.split(">")
        dseqs = {s.split("\n")[0] : "".join(s.split("\n")[1:]) \
                 for s in seqs \
                 if len("".join(s.split("\n")[1:])) >= len_seq_threshold}
        
        keys = list(dseqs.keys())
        len_dseqs = len(dseqs)

        indexes = np.arange(len_dseqs)
        np.random.shuffle(indexes)

        sizes = [np.random.randint(size_range[0], size_range[1]) \
                 for _ in range(num_of_seqs)]
        
        seqs = {}
        for i in tqdm(np.arange(num_of_seqs), desc = "Selecting sequences"):
            idx = i % len_dseqs
            seq = dseqs[keys[indexes[idx]]]
            len_seq = len(seq)
            start = np.random.randint(0, len_seq - sizes[idx])
            seqs.update({f'{keys[idx]}_{label}_{i}' : \
                    seq[start : start + sizes[idx]]})

        return seqs






