
#   models
#   Models used in traning 

import tensorflow as tf
from modules import functions as fn

class MLP_001:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses the hyeperbolic function as actvation.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_001")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)
    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"

        fn.plot_results(testX, testY, axs, local_model)

class MLP_002:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses no activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_002")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error axs is missing"

        fn.plot_results(testX, testY, axs, local_model)

class MLP_003:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses ReLU activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_003")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_004:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses Leaky_ReLU activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_004")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)



###########################################################################################################
###########################################################################################################
#   XXX - XXX - XXX - XXX - XXX - XXX
#
#   Models MLP similar to MLP-001 to MLP-004 but in these cases, Dropout layers will be employed
#
#   XXX - XXX - XXX - XXX - XXX - XXX
###########################################################################################################
###########################################################################################################

class MLP_005:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses the hyeperbolic function as actvation.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_005")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)
    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"

        fn.plot_results(testX, testY, axs, local_model)

class MLP_006:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses no activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_006")

    def summary(self):
        """
            Plots the MLP_006 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_006 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error axs is missing"

        fn.plot_results(testX, testY, axs, local_model)

class MLP_007:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses ReLU activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_007")

    def summary(self):
        """
            Plots the MLP_007 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_007 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_008:
    """
        This model contains an input shape of (18,), the data pass for 3 hidden layers of 500
        neurons, batch normalization layers and uses Leaky_ReLU activation function between layers.
        Finally, it conects to a une neuron output layer whitout activation function.
    """
    model = None

    def __init__(self, inputv):

        input_layer = tf.keras.layers.Input(shape = (inputv.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(1, name = "output")(hlayer3)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_008")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


    #######################################################################################
    ###XXX##########XXX##########XXX##########XXX##########XXX##########XXX##########XXX###
    #######################################################################################
    ###                                                                                 ###
    ###         MODELS FOR PREDICITNG PERCENTAGE OF IDENTITY OF TWO SEQUENCES           ###
    ###         CALCULATED FROM A LOCAL PAIRWISE ALIGNMENT PERFOMRED WITH THE           ###
    ###         SMITH-WATERMMANN ALGORITHM.                                             ###
    ###                                                                                 ###
    #######################################################################################
    ###XXX##########XXX##########XXX##########XXX##########XXX##########XXX##########XXX###
    #######################################################################################


### XXX class MLP_009


class MLP_009:
    """
        Model for predicting percentage of identity of two sequences, it uses the TanH
        activation function without dropout layers.
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("tanh", name = "merge_h1_act")(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("tanh", name = "merge_h2_act")(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("tanh", name = "merge_h3_act")(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_009")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_010:
    """
        Model for predicting percentage of identity of two sequences, it uses NO activation
        function without dropout layers.
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_010")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)



class MLP_011:
    """
        Model for predicting percentage of identity of two sequences, it uses the ReLU
        activation function without dropout layers.
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("relu", name = "merge_h1_act")(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("relu", name = "merge_h2_act")(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("relu", name = "merge_h3_act")(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_011")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_012:
    """
        Model for predicting percentage of identity of two sequences, it uses the leaky ReLU
        activation function without dropout layers.
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("leaky_relu", name = "merge_h1_act")(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("leaky_relu", name = "merge_h2_act")(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("leaky_relu", name = "merge_h3_act")(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_012")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)



class MLP_01X:
    """
        Model for predicting percentage of identity of two sequences, it uses the hyperbolic
        tangent activation function +dropout(0.1)
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("tanh", name = "merge_h1_act")(merge_h1)
        merge_h1 = tf.keras.layers.Dropout(0.1, name = 'merge_h1_dropout')(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("tanh", name = "merge_h2_act")(merge_h2)
        merge_h2 = tf.keras.layers.Dropout(0.1, name = 'merge_h2_dropout')(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("tanh", name = "merge_h3_act")(merge_h3)
        merge_h3 = tf.keras.layers.Dropout(0.1, name = 'merge_h3_dropout')(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_01X")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_014:
    """
        Model for predicting percentage of identity of two sequences, it uses NO activation
        function +dropout(0.1)
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Dropout(0.1, name = 'merge_h1_dropout')(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Dropout(0.1, name = 'merge_h2_dropout')(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Dropout(0.1, name = 'merge_h3_dropout')(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_014")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_015:
    """
        Model for predicting percentage of identity of two sequences, it uses the ReLU
        activation function +dropout(0.1)
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("relu", name = "merge_h1_act")(merge_h1)
        merge_h1 = tf.keras.layers.Dropout(0.1, name = 'merge_h1_dropout')(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("relu", name = "merge_h2_act")(merge_h2)
        merge_h2 = tf.keras.layers.Dropout(0.1, name = 'merge_h2_dropout')(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("relu", name = "merge_h3_act")(merge_h3)
        merge_h3 = tf.keras.layers.Dropout(0.1, name = 'merge_h3_dropout')(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_015")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)


class MLP_016:
    """
        Model for predicting percentage of identity of two sequences, it uses the leaky ReLU
        activation function +dropout(0.1)
    """
    model = None

    def __init__(self, input_s1, input_s2):

        inputl_s1 = tf.keras.layers.Input(shape = (input_s1.shape[1],), name = "input_s1")
        inputl_s2 = tf.keras.layers.Input(shape = (input_s2.shape[1],), name = "input_s2")

        merge = tf.keras.layers.concatenate([inputl_s1, inputl_s2])

        merge_h1 = tf.keras.layers.Dense(500, name = "merge_h1_dense")(merge)
        merge_h1 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h1_batchnorm")(merge_h1)
        merge_h1 = tf.keras.layers.Activation("leaky_relu", name = "merge_h1_act")(merge_h1)
        merge_h1 = tf.keras.layers.Dropout(0.1, name = 'merge_h1_dropout')(merge_h1)

        merge_h2 = tf.keras.layers.Dense(500, name = "merge_h2_dense")(merge_h1)
        merge_h2 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h2_batchnorm")(merge_h2)
        merge_h2 = tf.keras.layers.Activation("leaky_relu", name = "merge_h2_act")(merge_h2)
        merge_h2 = tf.keras.layers.Dropout(0.1, name = 'merge_h2_dropout')(merge_h2)

        merge_h3 = tf.keras.layers.Dense(500, name = "merge_h3_dense")(merge_h2)
        merge_h3 = tf.keras.layers.BatchNormalization(axis = 1, name = "merge_h3_batchnorm")(merge_h3)
        merge_h3 = tf.keras.layers.Activation("leaky_relu", name = "merge_h3_act")(merge_h3)
        merge_h3 = tf.keras.layers.Dropout(0.1, name = 'merge_h3_dropout')(merge_h3)

        output = tf.keras.layers.Dense(1, name = "output")(merge_h3)

        self.model = tf.keras.Model(inputs = [inputl_s1, inputl_s2], outputs = output, name = "MLP_016")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

    def plot_results(self, testX, testY, axs = None, model = None):
        """
            Plots results.
        """

        if model != None:
            local_model = tf.keras.models.load_model(model)
        else:
            local_model = self.model

        assert axs != None, "Error: axs is missing"
            

        fn.plot_results(testX, testY, axs, local_model)

######################################################################################
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX#############################################################################XXX##
#XXX#############################################################################XXX##
#XXX                                                                             XXX##
#XXX    THE FOLLOWING CLASSES ARE SUITED FOR AIs BASED ON MLP ARCHITECTURE       XXX##
#XXX    BUT THEY ARE CLASSIFIERS INSTEAD OF REGRESSION MODELS. YEAH!             XXX##
#XXX                                                                             XXX##
#XXX#############################################################################XXX##
#XXX#############################################################################XXX##
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
######################################################################################


class MLP_017:
    """
        MLP 017 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 3 OUTPUTS.
        ACTIVATION FUNCTION TANH. ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SOFTMAX.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_017")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

class MLP_018:
    """
        MLP 018 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 3 OUTPUTS. NO ACTIVATION FUNCTION USED. AND THE ACTIVATION FUNCTION
        FOR THE OUTPUT LAYER IS SOFTMAX.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_018")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_019:
    """
        MLP 019 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 3 OUTPUTS. ACTIVATION FUNCTION ReLU. ACTIVATION FUNCTION FOR THE
        OUTPUT LAYER IS SOFTMAX.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_019")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_020:
    """
        MLP 020 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 3 OUTPUTS. ACTIVATION FUNCTION leaky_ReLU. ACTIVATION FUNCTION FOR THE
        OUTPUT LAYER IS SOFTMAX.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_020")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


###########################################################################################################
###########################################################################################################
#   XXX - XXX - XXX - XXX - XXX - XXX
#
#   Models MLP similar to MLP-017 to MLP-020 but in these cases, Dropout layers will be employed
#
#   XXX - XXX - XXX - XXX - XXX - XXX
###########################################################################################################
###########################################################################################################

class MLP_021:
    """
        MLP 021 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 3 OUTPUTS. ACTIVATION FUNCTION TANH. ACTIVATION FUNCTION FOR THE 
        OUTPUT LAYER IS SOFTMAX. THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN
        LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_021")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

class MLP_022:
    """
        MLP 022 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 3 OUTPUTS. NO ACTIVATION FUNCTION USED. ACTIVATION FUNCTION FOR THE 
        OUTPUT LAYER IS SOFTMAX. THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN
        LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_022")

    def summary(self):
        """
            Plots the MLP_006 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_006 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_023:
    """
        MLP 023 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 3 OUTPUTS. ACTIVATION FUNCTION ReLU. ACTIVATION FUNCTION FOR THE 
        OUTPUT LAYER IS SOFTMAX. THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN
        LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_023")

    def summary(self):
        """
            Plots the MLP_007 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_007 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_024:
    """
        MLP 024 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 3 OUTPUTS. ACTIVATION FUNCTION leaky_ReLU. ACTIVATION FUNCTION FOR THE 
        OUTPUT LAYER IS SOFTMAX. THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN
        LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('softmax', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_024")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


######################################################################################
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX#############################################################################XXX##
#XXX#############################################################################XXX##
#XXX                                                                             XXX##
#XXX    THE FOLLOWING CLASSES ARE SUITED FOR AIs BASED ON MLP ARCHITECTURE       XXX##
#XXX    BUT THEY ARE CLASSIFIERS OF CDS OR XXX INTERGENIC REGIONS XXX            XXX##
#XXX    INSTEAD OF REGRESSION MODELS. YEAH!                                      XXX##
#XXX                                                                             XXX##
#XXX#############################################################################XXX##
#XXX#############################################################################XXX##
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
#XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-XXX-#
######################################################################################

class MLP_025:
    """
        MLP 025 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 1 OUTPUT FOR PREDICTING CDS OR INTEGRENIC CATEGORIES.
        ACTIVATION FUNCTION TANH. ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_025")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

class MLP_026:
    """
        MLP 026 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS  OUTPUT FOR PREDICTING CDS OR INTERGENIC.
        NO ACTIVATION/LINEAR ACTIVATION FUNCTION WAS USED.
        AND THE ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_026")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_027:
    """
        MLP 027 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 1 OUTPUT FOR PREDICTING CDS OR INTERGENIC. ACTIVATION FUNCTION ReLU.
        ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_027")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_028:
    """
        MLP 028 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER  CONTAINS 1 OUTPUT FOR PREDICITNG CDS OR INTERGENIC. ACTIVATION FUNCTION leaky_ReLU.
        ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_028")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


###########################################################################################################
###########################################################################################################
#   XXX - XXX - XXX - XXX - XXX - XXX
#
#   Models MLP similar to MLP-017 to MLP-020 but in these cases, Dropout layers will be employed
#
#   XXX - XXX - XXX - XXX - XXX - XXX
###########################################################################################################
###########################################################################################################

class MLP_029:
    """
        MLP 029 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 1 OUTPUT FOR PREDICITNG CDS OR INTERGENIC. ACTIVATION FUNCTION TANH.
        ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
        THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("tanh", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("tanh", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("tanh", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_029")

    def summary(self):
        """
            Plots the MLP_001 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_001 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)

class MLP_030:
    """
        MLP 030 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 1 OUTPUT FOR PREDICITNG CDS OR INTERGENIC.
        NO ACTIVATION/LINEAR ACTIVATION FUNCTION WAS USED. ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
        THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_030")

    def summary(self):
        """
            Plots the MLP_006 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_006 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_031:
    """
        MLP 031 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 1 OUTPUT FOR PREDICTING CDS OR INTERGENIC. ACTIVATION FUNCTION ReLU.
        ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
        THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_031")

    def summary(self):
        """
            Plots the MLP_007 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_007 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


class MLP_032:
    """
        MLP 032 IS A MLP CLASSIFFIER AND THE INPUT LAYER IS A NATURAL VECTOR. THE OUTPUT
        LAYER CONTAINS 1 OUTPUT NEURON FOR CDS OR INTERGENIC PREDICITON.
        ACTIVATION FUNCTION leaky_ReLU. ACTIVATION FUNCTION FOR THE OUTPUT LAYER IS SIGMOID.
        THIS ARCHITECTURE CONTAINS DROPOUT LAYER BETWEEN HIDDEN LAYERS.
    """
    model = None

    def __init__(self, inputx, inputy):

        input_layer = tf.keras.layers.Input(shape = (inputx.shape[1],), name = "input_layer")

        hlayer1 = tf.keras.layers.Dense(500, name = "hlayer1_dense")(input_layer)
        hlayer1 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer1_batchnorm")(hlayer1)
        hlayer1 = tf.keras.layers.Activation("leaky_relu", name = "hlayer1_act")(hlayer1)
        hlayer1 = tf.keras.layers.Dropout(0.1)(hlayer1)

        hlayer2 = tf.keras.layers.Dense(500, name = "hlayer2_dense")(hlayer1)
        hlayer2 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer2_batchnorm")(hlayer2)
        hlayer2 = tf.keras.layers.Activation("leaky_relu", name = "hlayer2_act")(hlayer2)
        hlayer2 = tf.keras.layers.Dropout(0.1)(hlayer2)

        hlayer3 = tf.keras.layers.Dense(500, name = "hlayer3_dense")(hlayer2)
        hlayer3 = tf.keras.layers.BatchNormalization(axis = 1, name = "hlayer3_batchnorm")(hlayer3)
        hlayer3 = tf.keras.layers.Activation("leaky_relu", name = "hlayer3_act")(hlayer3)
        hlayer3 = tf.keras.layers.Dropout(0.1)(hlayer3)

        output = tf.keras.layers.Dense(inputy.shape[1], name = "output")(hlayer3)
        output = tf.keras.layers.Activation('sigmoid', name = 'output_act')(output)

        self.model = tf.keras.Model(inputs = input_layer, outputs = output, name = "MLP_032")

    def summary(self):
        """
            Plots the MLP_008 summary.
        """
        return self.model.summary()
    
    def plot_model(self, outputfile):
        """
            Creates the graphic of the MLP_008 architecture.
        """
        tf.keras.utils.plot_model(self.model, \
                to_file = outputfile, show_shapes = True, \
                show_layer_names = True, show_layer_activations = True)


