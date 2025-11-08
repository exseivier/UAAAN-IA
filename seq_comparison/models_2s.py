##
##  models_2s.py
##  Models that contains two stream data input pre-processing MLP layers
##  
##  Author:     Javier Montalvo-Arredondo
##  Contact:    Universidad Autónoma Agraria Antonio Narro
##              Departamento de Ciencias Básicas
##              844-411-0200.
##              Col. Buenavista Saltillo Coahuila México.
##              email: buitrejma@gmail.com
##  Version:    0.1.0
##

import tensorflow as tf


###########################################################
##
##  XXX XXX     Multilayer perceptron
##
###########################################################


class MLP_2S_TANH:
    """
        Multilayer perceptron with two-stream input with hyperbolic tangent activation function.
    """
    __description = "Mulilayer perceptron with two-stream input with hyperbolic tangent actrivation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        
        ##  XXX MLP for input x1
        densex1 = tf.keras.layers.Dense(100, name = "dense1_x1")(inx1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name="d1_x1_tanh")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense1_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense2_x1")(densex1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "d2_x1_tanh")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense2_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense3_x1")(densex1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "d3_x1_tanh")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense3_x1_drop")(densex1)
        
        ##  XXX MLP for input x2
        densex2 = tf.keras.layers.Dense(100, name = "dense1_x2")(inx2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "d1_x2_tanh")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense1_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense2_x2")(densex2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "d2_x2_tanh")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense2_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense3_x2")(densex2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "d3_x2_tanh")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense3_x2_drop")(densex2)

        ##  XXX Concatenation of densex1 and densex2        
        dense_cat = tf.keras.layers.concatenate([densex1, densex2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dcat1_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dcat2_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dcat3_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dcat4_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-2S-TANH")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())


class MLP_1S_TANH:
    """
        Multilayer perceptron with one-stream input with hyperbolic tangent activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with hyperbolic tangent activation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        dense_cat = tf.keras.layers.concatenate([inx1, inx2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat1_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat2_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat3_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat4_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat5_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat6_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat7_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-1S-TANH")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())


class MLP_2S_RELU:
    """
        Multilayer perceptron with two-stream input with rectified linear unit activation function.
    """
    __description = "Mulilayer perceptron with two-stream input with rectified linear activation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        
        ##  XXX MLP for input x1
        densex1 = tf.keras.layers.Dense(100, name = "dense1_x1")(inx1)
        densex1 = tf.keras.layers.ReLU(name = "dense1_x1_relu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense1_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense2_x1")(densex1)
        densex1 = tf.keras.layers.ReLU(name = "dense2_x1_relu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense2_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense3_x1")(densex1)
        densex1 = tf.keras.layers.ReLU(name = "dense3_x1_relu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense3_x1_drop")(densex1)
        
        ##  XXX MLP for input x2
        densex2 = tf.keras.layers.Dense(100, name = "dense1_x2")(inx2)
        densex2 = tf.keras.layers.ReLU(name = "dense1_x2_relu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense1_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense2_x2")(densex2)
        densex2 = tf.keras.layers.ReLU(name = "dense2_x2_relu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense2_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense3_x2")(densex2)
        densex2 = tf.keras.layers.ReLU(name = "dense3_x2_relu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense3_x2_drop")(densex2)

        ##  XXX Concatenation of densex1 and densex2        
        dense_cat = tf.keras.layers.concatenate([densex1, densex2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat1_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat2_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat3_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat4_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-2S-RELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())

class MLP_1S_RELU:
    """
        Multilayer perceptron with one-stream input with rectified linear unit activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with rectified linear unit activation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        dense_cat = tf.keras.layers.concatenate([inx1, inx2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat1_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat2_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat3_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat4_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat5_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat6_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.ReLU(name = "dense_cat7_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-1S-RELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())



class MLP_2S_LRELU:
    """
        Multilayer perceptron with two-stream input with leaky rectified linear unit activation function.
    """
    __description = "Mulilayer perceptron with two-stream input with leaky rectified linear activation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        
        ##  XXX MLP for input x1
        densex1 = tf.keras.layers.Dense(100, name = "dense1_x1")(inx1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name="d1_x1_lrelu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense1_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense2_x1")(densex1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "d2_x1_lrelu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense2_x1_drop")(densex1)

        densex1 = tf.keras.layers.Dense(100, name = "dense3_x1")(densex1)
        densex1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "d3_x1_lrelu")(densex1)
        densex1 = tf.keras.layers.Dropout(0.1, name = "dense3_x1_drop")(densex1)
        
        ##  XXX MLP for input x2
        densex2 = tf.keras.layers.Dense(100, name = "dense1_x2")(inx2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "d1_x2_lrelu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense1_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense2_x2")(densex2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "d2_x2_lrelu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense2_x2_drop")(densex2)
        
        densex2 = tf.keras.layers.Dense(100, name = "dense3_x2")(densex2)
        densex2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "d3_x2_lrelu")(densex2)
        densex2 = tf.keras.layers.Dropout(0.1, name = "dense3_x2_drop")(densex2)

        ##  XXX Concatenation of densex1 and densex2        
        dense_cat = tf.keras.layers.concatenate([densex1, densex2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dcat1_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dcat2_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dcat3_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dcat4_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-2S-LRELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())


class MLP_1S_LRELU:
    """
        Multilayer perceptron with one-stream input with leaky rectified linear unit activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with leaky rectified linear unit activation function."
    __model = None

    def __init__(self, inputx1, inputx2, labels):
        """

        """
        inx1 = tf.keras.layers.Input(shape = (inputx1.shape[1],), name = "inx1")
        inx2 = tf.keras.layers.Input(shape = (inputx2.shape[1],), name = "inx2")
        dense_cat = tf.keras.layers.concatenate([inx1, inx2], name = "cat_x1x2")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat1_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat2_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat3_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat4_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat5_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat6_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat7_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = [inx1, inx2], outputs = output, name = "MLP-1S-LRELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())

#########################################################
##
##  XXX XXX XXX     Convolutional neural networks 2D
##
#########################################################

class CNN2D_2S_TANH:
    """
        Convolutional neural networks 2D with two-stream input and with hyperbolic tangent  activation function.
    """
    __description = "Convolutional neural networks 2D with two-stream input and hyperbolic tangent activation function."
    __model = None
    __k_sizes_x1 = None
    __k_sizes_x2 = None
    __mlp_neurons = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        self.__k_sizes_x1 = [0,0]
        self.__k_sizes_x2 = [0,0]
        self.__mlp_neurons = mlp_neurons
        fx1 = [i for i in range(2, inputx1.shape[1]) if inputx1.shape[1]%i == 0]
        fx2 = [i for i in range(2, inputx2.shape[1]) if inputx2.shape[1]%i == 0]
        while len(fx1) > 2:
            fx1.pop(0)
            fx1.pop(-1)

        while len(fx2) > 2:
            fx2.pop(0)
            fx2.pop(-1)

        if len(fx1) == 2:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[1], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = round(fx1[1]/10) if fx1[1] > 10 else 1
        elif len(fx1) == 1:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[0], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = self.__k_sizes_x1[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
            
        if len(fx2) == 2:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[1], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = round(fx2[1]/10) if fx2[1] > 10 else 1
        elif len(fx1) == 1:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[0], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = self.__k_sizes_x2[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
        
        ##  XXX First CNN2D part
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl1x1')(inx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl1x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl1x1_tanh')(clayerx1)

        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl2x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl2x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl2x1_tanh')(clayerx1)
        
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl3x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl3x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl3x1_tanh')(clayerx1)

        ##  XXX Second CNN2D part
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl1x2')(inx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl1x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl1x2_tanh')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl2x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl2x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl2x2_tanh')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl3x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl3x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl3x2_tanh')(clayerx2)
       
        ##  XXX Flattening CNN2D layers
        flat1 = tf.keras.layers.Flatten(name = 'flatclx1')(clayerx1)
        flat2 = tf.keras.layers.Flatten(name = 'flatclx2')(clayerx2)
        print(flat1)
        print(flat2)
        ##  XXX Concatenatening
        merge = tf.keras.layers.Concatenate(name = 'merge0')([flat1, flat2])

        print(merge)

        ##  XXX MLP part
        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge1')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'merge1_tanh')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge1_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge2')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'merge2_tanh')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge2_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge3')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'merge3_tanh')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge3_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge4')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'merge4_tanh')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge4_dropout')(merge)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(merge)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = [inx1, inx2], outputs = output, name = 'CNN2D-2S-TANH')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model


class CNN2D_1S_TANH:
    """
        Convolutional neural networks 2D with one-stream input and with hyperbolic tangent activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and hyperbolic tangent  activation function."
    __model = None
    __k_sizes = None
    __mlp_neurons = None
    __kernels = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        input_cat = tf.keras.layers.concatenate([inputx1, inputx2])
        self.__k_sizes = [0,0]
        self.__mlp_neurons = mlp_neurons
        self.__kernels = kernels
        fx = [i for i in range(2, input_cat.shape[1]) if input_cat.shape[1]%i == 0]
        while len(fx) > 2:
            fx.pop(0)
            fx.pop(-1)

        if len(fx) == 2:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[1], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = round(fx[1]/10) if fx[1] > 10 else 1
        elif len(fx) == 1:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[0], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = self.__k_sizes[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")

        print(self.__k_sizes)
            
        ##  XXX CNN2D part
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl1cat')(inx_cat)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl1cat_tanh')(clayer)

        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl2cat_tanh')(clayer)
        
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl3cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl3x1_tanh')(clayer)

       
        ##  XXX Flattening CNN2D layers
        flat = tf.keras.layers.Flatten(name = 'flatcl')(clayer)
        ##  XXX Concatenatening

        ##  XXX MLP part
        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'fla1t')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'flat1_tanh')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat1_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat2')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'flat2_tanh')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat2_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat3')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'flat3_tanh')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat3_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat4')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'flat4_tanh')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat4_dropout')(flat)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(flat)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = inx_cat, outputs = output, name = 'CNN2D-1S-TANH')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model


class CNN2D_2S_RELU:
    """
        Convolutional neural networks 2D with two.stream input and with rectified linear unit activation function.
    """
    __description = "Convolutional neural networks 2D with two-stream input and rectified linear unit  activation function."
    __model = None
    __k_sizes_x1 = None
    __k_sizes_x2 = None
    __mlp_neurons = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        self.__k_sizes_x1 = [0,0]
        self.__k_sizes_x2 = [0,0]
        self.__mlp_neurons = mlp_neurons
        fx1 = [i for i in range(2, inputx1.shape[1]) if inputx1.shape[1]%i == 0]
        fx2 = [i for i in range(2, inputx2.shape[1]) if inputx2.shape[1]%i == 0]
        while len(fx1) > 2:
            fx1.pop(0)
            fx1.pop(-1)

        while len(fx2) > 2:
            fx2.pop(0)
            fx2.pop(-1)

        if len(fx1) == 2:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[1], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = round(fx1[1]/10) if fx1[1] > 10 else 1
        elif len(fx1) == 1:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[0], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = self.__k_sizes_x1[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
            
        if len(fx2) == 2:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[1], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = round(fx2[1]/10) if fx2[1] > 10 else 1
        elif len(fx1) == 1:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[0], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = self.__k_sizes_x2[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
        
        ##  XXX First CNN2D part
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl1x1')(inx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl1x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl1x1_relu')(clayerx1)

        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl2x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl2x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl2x1_relu')(clayerx1)
        
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl3x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl3x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl3x1_relu')(clayerx1)

        ##  XXX Second CNN2D part
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl1x2')(inx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl1x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl1x2_relu')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl2x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl2x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl2x2_relu')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl3x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl3x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl3x2_relu')(clayerx2)
       
        ##  XXX Flattening CNN2D layers
        flat1 = tf.keras.layers.Flatten(name = 'flatclx1')(clayerx1)
        flat2 = tf.keras.layers.Flatten(name = 'flatclx2')(clayerx2)
        print(flat1)
        print(flat2)
        ##  XXX Concatenatening
        merge = tf.keras.layers.Concatenate(name = 'merge0')([flat1, flat2])

        print(merge)

        ##  XXX MLP part
        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge1')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'merge1_relu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge1_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge2')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'merge2_relu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge2_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge3')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'merge3_relu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge3_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge4')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'merge4_relu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge4_dropout')(merge)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(merge)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = [inx1, inx2], outputs = output, name = 'CNN2D-2S-RELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model


class CNN2D_1S_RELU:
    """
        Convolutional neural networks 2D with one-stream input and with rectified linear unit activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and rectified linear unit  activation function."
    __model = None
    __k_sizes = None
    __mlp_neurons = None
    __kernels = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        input_cat = tf.keras.layers.concatenate([inputx1, inputx2])
        self.__k_sizes = [0,0]
        self.__mlp_neurons = mlp_neurons
        self.__kernels = kernels
        fx = [i for i in range(2, input_cat.shape[1]) if input_cat.shape[1]%i == 0]
        while len(fx) > 2:
            fx.pop(0)
            fx.pop(-1)

        if len(fx) == 2:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[1], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = round(fx[1]/10) if fx[1] > 10 else 1
        elif len(fx) == 1:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[0], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = self.__k_sizes[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")

        print(self.__k_sizes)
            
        ##  XXX CNN2D part
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl1cat')(inx_cat)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl1cat_relu')(clayer)

        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl2cat_relu')(clayer)
        
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl3cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl3x1_relu')(clayer)

       
        ##  XXX Flattening CNN2D layers
        flat = tf.keras.layers.Flatten(name = 'flatcl')(clayer)
        ##  XXX Concatenatening

        ##  XXX MLP part
        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'fla1t')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'flat1_relu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat1_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat2')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'flat2_relu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat2_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat3')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'flat3_relu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat3_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat4')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'flat4_relu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat4_dropout')(flat)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(flat)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = inx_cat, outputs = output, name = 'CNN2D-1S-RELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model


class CNN2D_2S_LRELU:
    """
        Convolutional neural networks 2D with two-stream input and with leaky rectified linear unit activation function.
    """
    __description = "Convolutional neural networks 2D with two-stream input and leaky rectified linear unit activation function."
    __model = None
    __k_sizes_x1 = None
    __k_sizes_x2 = None
    __mlp_neurons = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        self.__k_sizes_x1 = [0,0]
        self.__k_sizes_x2 = [0,0]
        self.__mlp_neurons = mlp_neurons
        fx1 = [i for i in range(2, inputx1.shape[1]) if inputx1.shape[1]%i == 0]
        fx2 = [i for i in range(2, inputx2.shape[1]) if inputx2.shape[1]%i == 0]
        while len(fx1) > 2:
            fx1.pop(0)
            fx1.pop(-1)

        while len(fx2) > 2:
            fx2.pop(0)
            fx2.pop(-1)

        if len(fx1) == 2:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[1], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = round(fx1[1]/10) if fx1[1] > 10 else 1
        elif len(fx1) == 1:
            inx1 = tf.keras.layers.Input(shape = (fx1[0], fx1[0], 1), name = "inx1")
            self.__k_sizes_x1[0] = round(fx1[0]/10) if fx1[0] > 10 else 1
            self.__k_sizes_x1[1] = self.__k_sizes_x1[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
            
        if len(fx2) == 2:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[1], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = round(fx2[1]/10) if fx2[1] > 10 else 1
        elif len(fx1) == 1:
            inx2 = tf.keras.layers.Input(shape = (fx2[0], fx2[0], 1), name = "inx2")
            self.__k_sizes_x2[0] = round(fx2[0]/10) if fx2[0] > 10 else 1
            self.__k_sizes_x2[1] = self.__k_sizes_x2[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")
        
        ##  XXX First CNN2D part
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl1x1')(inx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl1x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl1x1_lrelu')(clayerx1)

        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl2x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl2x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl2x1_lrelu')(clayerx1)
        
        clayerx1 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x1, name = 'cl3x1')(clayerx1)
        clayerx1 = tf.keras.layers.AvgPool2D(self.__k_sizes_x1, (1, 1), name = 'cl3x1_pool')(clayerx1)
        clayerx1 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl3x1_lrelu')(clayerx1)

        ##  XXX Second CNN2D part
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl1x2')(inx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl1x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl1x2_lrelu')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl2x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl2x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl2x2_lrelu')(clayerx2)
       
        clayerx2 = tf.keras.layers.Conv2D(kernels, self.__k_sizes_x2, name = 'cl3x2')(clayerx2)
        clayerx2 = tf.keras.layers.AvgPool2D(self.__k_sizes_x2, (1, 1), name = 'cl3x2_pool')(clayerx2)
        clayerx2 = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl3x2_lrelu')(clayerx2)
       
        ##  XXX Flattening CNN2D layers
        flat1 = tf.keras.layers.Flatten(name = 'flatclx1')(clayerx1)
        flat2 = tf.keras.layers.Flatten(name = 'flatclx2')(clayerx2)
        print(flat1)
        print(flat2)
        ##  XXX Concatenatening
        merge = tf.keras.layers.Concatenate(name = 'merge0')([flat1, flat2])

        print(merge)

        ##  XXX MLP part
        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge1')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'merge1_lrelu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge1_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge2')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'merge2_lrelu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge2_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge3')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'merge3_lrelu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge3_dropout')(merge)

        merge = tf.keras.layers.Dense(self.__mlp_neurons, name = 'merge4')(merge)
        merge = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'merge4_lrelu')(merge)
        merge = tf.keras.layers.Dropout(0.1, name = 'merge4_dropout')(merge)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(merge)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = [inx1, inx2], outputs = output, name = 'CNN2D-2S-LRELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model

class CNN2D_1S_LRELU:
    """
        Convolutional neural networks 2D with one-stream input and with leaky rectified linear unit activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and leaky rectified linear unit activation function."
    __model = None
    __k_sizes = None
    __mlp_neurons = None
    __kernels = None

    def __init__(self, inputx1, inputx2, inputy, kernels, mlp_neurons):
        """
            Initializes the model
        """
        input_cat = tf.keras.layers.concatenate([inputx1, inputx2])
        self.__k_sizes = [0,0]
        self.__mlp_neurons = mlp_neurons
        self.__kernels = kernels
        fx = [i for i in range(2, input_cat.shape[1]) if input_cat.shape[1]%i == 0]
        while len(fx) > 2:
            fx.pop(0)
            fx.pop(-1)

        if len(fx) == 2:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[1], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = round(fx[1]/10) if fx[1] > 10 else 1
        elif len(fx) == 1:
            inx_cat = tf.keras.layers.Input(shape = (fx[0], fx[0], 1), name = "inx_cat")
            self.__k_sizes[0] = round(fx[0]/10) if fx[0] > 10 else 1
            self.__k_sizes[1] = self.__k_sizes[0]
        else:
            print("ModelBuildError: Undefined factors\nUnable to build the model")

        print(self.__k_sizes)
            
        ##  XXX CNN2D part
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl1cat')(inx_cat)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl1cat_lrelu')(clayer)

        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl2cat_lrelu')(clayer)
        
        clayer = tf.keras.layers.Conv2D(kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), name = 'cl3cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl3x1_lrelu')(clayer)

       
        ##  XXX Flattening CNN2D layers
        flat = tf.keras.layers.Flatten(name = 'flatcl')(clayer)
        ##  XXX Concatenatening

        ##  XXX MLP part
        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'fla1t')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'flat1_lrelu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat1_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat2')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'flat2_lrelu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat2_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat3')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'flat3_lrelu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat3_dropout')(flat)

        flat = tf.keras.layers.Dense(self.__mlp_neurons, name = 'flat4')(flat)
        flat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'flat4_lrelu')(flat)
        flat = tf.keras.layers.Dropout(0.1, name = 'flat4_dropout')(flat)

        output = tf.keras.layers.Dense(inputy.shape[1], name = 'output')(flat)
        output = tf.keras.layers.Activation(tf.keras.activations.sigmoid, name ='output_sigmoid')(output)

        self.__model = tf.keras.Model(inputs = inx_cat, outputs = output, name = 'CNN2D-1S-LRELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model



class MLP_BOW_S_TANH:
    """
        MLP model with BOW input that came from seqeuence or structure data and has hyperbolic tangent activation functions.
    """
    __neurons = 100
    __model = None

    def __init__(self, inputx, labels):
        """

        """

        inx = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "inx")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(inx)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat1_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat2_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat3_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat4_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat5_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat6_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.tanh, name = "dense_cat7_tanh")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-BOW-S-TANH")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())



class MLP_BOW_S_RELU:
    """
        MLP model with BOW input that came from seqeuence or structure data and has rectified linear unit activation functions.
    """
    __neurons = 100
    __model = None

    def __init__(self, inputx, labels):
        """

        """

        inx = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "inx")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(inx)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat1_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat2_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat3_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat4_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat5_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat6_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.relu, name = "dense_cat7_relu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-BOW-S-RELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())



class MLP_BOW_S_LRELU:
    """
        MLP model with BOW input that came from seqeuence or structure data and has leaky rectified linear unit activation functions.
    """
    __neurons = 100
    __model = None

    def __init__(self, inputx, labels):
        """

        """

        inx = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "inx")

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat1")(inx)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat1_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat1_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat2")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat2_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat2_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat3")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat3_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat3_drop")(dense_cat)
        

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat4")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat4_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat4_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat5")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat5_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat5_drop")(dense_cat)
       
        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat6")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat6_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat6_drop")(dense_cat)

        dense_cat = tf.keras.layers.Dense(100, name = "dense_cat7")(dense_cat)
        dense_cat = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = "dense_cat7_lrelu")(dense_cat)
        dense_cat = tf.keras.layers.Dropout(0.1, name = "dense_cat7_drop")(dense_cat)

        output = tf.keras.layers.Dense(units = labels.shape[1], name = "output")(dense_cat)
        output = tf.keras.layers.Activation("sigmoid", name = "output_sigmoid")(output)

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-BOW-S-LRELU")

    def get_model(self):
        """
            Returns the model
        """
        return self.__model

    def summary(self):
        """
            Prints model's summary
        """
        print(self.__model.summary())

