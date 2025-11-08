
##      Models for TSMNV data
##  Author
##      Javier Montalvo-Arredondo
##  Contact
##      UAAAN - División Ingeniería - Departamento de Ciencias Básicas
##      buitrejma@gmail.com
##

import tensorflow as tf

class CNN2D_TSMNV_TANH:
    """
        Convolutional neural networks 2D with one-stream input and with hyperbolic tangent activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and hyperbolic tangent  activation function."
    __model = None
    __k_sizes = [2, 2]
    __mlp_neurons = 100
    __kernels = 64

    def __init__(self, inputx, inputy):
        """
            Initializes the model
        """
            
        ##  XXX CNN2D part
        inx = tf.keras.layers.Input(shape = (inputx.shape[1], inputx.shape[2], 1), name = 'inx')
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, padding = 'same', name = 'cl1cat')(inx)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl1cat_tanh')(clayer)

        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.tanh, name = 'cl2cat_tanh')(clayer)
        
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl3cat_pool')(clayer)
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

        self.__model = tf.keras.Model(inputs = inx, outputs = output, name = 'CNN2D-TSMNV-TANH')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model

class CNN2D_TSMNV_RELU:
    """
        Convolutional neural networks 2D with one-stream input and with ReLU activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and ReLU activation function."
    __model = None
    __k_sizes = [2, 2]
    __mlp_neurons = 100
    __kernels = 64

    def __init__(self, inputx, inputy):
        """
            Initializes the model
        """
            
        ##  XXX CNN2D part
        inx = tf.keras.layers.Input(shape = (inputx.shape[1], inputx.shape[2], 1), name = 'inx')
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, padding = 'same', name = 'cl1cat')(inx)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl1cat_relu')(clayer)

        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.relu, name = 'cl2cat_relu')(clayer)
        
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl3cat_pool')(clayer)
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

        self.__model = tf.keras.Model(inputs = inx, outputs = output, name = 'CNN2D-TSMNV-RELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model

class CNN2D_TSMNV_LRELU:
    """
        Convolutional neural networks 2D with one-stream input and with leaky ReLU activation function.
    """
    __description = "Convolutional neural networks 2D with one-stream input and leaky ReLU activation function."
    __model = None
    __k_sizes = [2, 2]
    __mlp_neurons = 100
    __kernels = 64

    def __init__(self, inputx, inputy):
        """
            Initializes the model
        """
            
        ##  XXX CNN2D part
        inx = tf.keras.layers.Input(shape = (inputx.shape[1], inputx.shape[2], 1), name = 'inx')
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, padding = 'same', name = 'cl1cat')(inx)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl1cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl1cat_lrelu')(clayer)

        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl2cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl2cat_pool')(clayer)
        clayer = tf.keras.layers.Activation(tf.keras.activations.leaky_relu, name = 'cl2cat_lrelu')(clayer)
        
        clayer = tf.keras.layers.Conv2D(self.__kernels, self.__k_sizes, name = 'cl3cat')(clayer)
        clayer = tf.keras.layers.AvgPool2D(self.__k_sizes, (1, 1), padding = 'same', name = 'cl3cat_pool')(clayer)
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

        self.__model = tf.keras.Model(inputs = inx, outputs = output, name = 'CNN2D-TSMNV-LRELU')

    def get_model(self):
        """
            Retrieves the model
        """
        return self.__model





class MLP_1D_TSMNV_TANH:
    """
        Multilayer perceptron with one-stream input with Hyperbolic tangent activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with Hyperbolic tangent activation function."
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

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-1S-TANH")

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

class MLP_1D_TSMNV_RELU:
    """
        Multilayer perceptron with one-stream input with ReLU activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with ReLU activation function."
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

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-1S-RELU")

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



class MLP_1D_TSMNV_LRELU:
    """
        Multilayer perceptron with one-stream input with leaky ReLU activation function.
    """
    __description = "Mulilayer perceptron with one-stream input with leaky ReLU activation function."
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

        self.__model = tf.keras.models.Model(inputs = inx, outputs = output, name = "MLP-1S-TANH")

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


