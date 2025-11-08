

import numpy as np
from tensorflow import keras as k


class Launcher:
    """
        Launcher class: contains methods to launch models to fitting process
    """
    __conf = None
    __model = None
    __mcheck = None
    __clog = None
    __losses_dict = {}
    __optimizers_dict = {}
    __metrics_dict = {}
    __msg = None

    def __init__(self, conf):
        self.__conf = conf
        self.__model = self.__conf['data']['model']

        if self.__model == '':
            self.load_model()
        self.__losses_dict['mse'] = k.losses.MeanSquaredError()
        self.__losses_dict['ccrossentropy'] = k.losses.CategoricalCrossentropy()
        self.__losses_dict['bcrossentropy'] = k.losses.BinaryCrossentropy()

        self.__optimizers_dict['adam'] = k.optimizers.Adam(learning_rate = self.__conf['compile']['lr'], \
                weight_decay = self.__conf['compile']['wd'])

        self.__metrics_dict['mse'] = k.metrics.MeanSquaredError()
        self.__metrics_dict['accu'] = k.metrics.Accuracy()
        self.__metrics_dict['categ_accu'] = k.metrics.CategoricalAccuracy()
        self.__metrics_dict['ccrossentropy'] = k.metrics.CategoricalCrossentropy()
        self.__metrics_dict['bcrossentropy'] = k.metrics.BinaryCrossentropy()
        self.__metrics_dict['bacc'] = k.metrics.BinaryAccuracy()
        self.__metrics_dict['f1score'] = k.metrics.F1Score()
        self.__metrics_dict['recall'] = k.metrics.Recall()
        self.__metrics_dict['tn'] = k.metrics.TrueNegatives()
        self.__metrics_dict['tp'] = k.metrics.TruePositives()
        self.__metrics_dict['fn'] = k.metrics.FalseNegatives()
        self.__metrics_dict['fp'] = k.metrics.FalsePositives()

    def create_callbacks(self):

        assert self.__conf['mcheck']['filepath'] != '', \
                '__mcheck.filepath is empty'
        assert self.__conf['clog']['filename'] != '', \
                '__clog.filename is empty'

        print("Building callbacks methods with the following parameters.\n")

        for key_1, item_1 in self.__conf.items():
            if key_1 in ['mcheck', 'clog']:
                if isinstance(item_1, dict):
                    print(f"{key_1}")
                    for key_2, item_2 in item_1.items():
                        print(f"\t{key_2} = {item_2}")
                else:
                    print(f"{key_1} - {item_1}")

        answer = input("Is this OK? [y|n]: ")


        self.__mcheck = k.callbacks.ModelCheckpoint(\
                filepath = self.__conf['mcheck']['filepath'], \
                monitor = self.__conf['mcheck']['monitor'], \
                save_best_only = self.__conf['mcheck']['save_best_only'], \
                mode = self.__conf['mcheck']['mode'])
        self.__clog = k.callbacks.CSVLogger(\
                filename = self.__conf['clog']['filename'], \
                separator = self.__conf['clog']['separator'], \
                append = self.__conf['clog']['append'])

    def compile_and_fit(self, yesman = False):

        assert self.__conf['data']['name'] != '', \
                'Name is empty'
        assert isinstance(self.__conf['data']['datax'], np.ndarray) \
                or isinstance(self.__conf['data']['datax'], dict), \
                'trainx is not an numpy ndarray'
        assert isinstance(self.__conf['data']['datay'], np.ndarray) \
                or isinstance(self.__conf['data']['datay'], dict), \
                'trainy is not an numpy ndarray'
        assert self.__mcheck != None and self.__clog != None, \
                'Callbacks were incompleted.\nDid you forget of setting callbacks?'
        assert isinstance(self.__mcheck, k.callbacks.ModelCheckpoint), \
                '__mcheck is not a MocelCheckpoint object'
        assert isinstance(self.__clog, k.callbacks.CSVLogger), \
                '__clog is not a CSVLogger object'
        assert self.__conf['mcheck']['filepath'] != '', \
                '__mcheck filepath is empty'
        assert self.__conf['clog']['filename'] != '', \
                '__clog filename is empty'

        print("This training process runs with the following parameters.")

        for key_1, item_1 in self.__conf.items():
            if isinstance(item_1, dict):
                print(f"{key_1}")
                for key_2, item_2 in item_1.items():
                    print(f"\t{key_2} = {item_2}")
            else:
                print(f"{key_1} - {item_1}")
        if not yesman:
            answer = input("Is this OK? [y|n]: ")
            assert answer.upper() == 'Y', 'Check all the paratemters and come back here later'

        
        my_metrics = [self.__metrics_dict[n] for n in self.__conf['compile']['metric']]

        self.__model.compile(loss = self.__losses_dict[self.__conf['compile']['loss']], \
                            optimizer = self.__optimizers_dict[self.__conf['compile']['opt']], \
                            metrics = my_metrics)

        self.__model.fit(self.__conf['data']['datax'], self.__conf['data']['datay'], \
                        epochs = self.__conf['fit']['epochs'], \
                        callbacks = [self.__mcheck, self.__clog], \
                        batch_size = self.__conf['fit']['batch_size'], \
                        validation_split = self.__conf['fit']['validation_split'], \
                        shuffle = self.__conf['fit']['shuffle'], \
                        verbose = self.__conf['fit']['verbose'])

    def load_model(self):
        assert self.__conf['load_model']['path'] != '', \
                '__conf.load_model.path is empty'
        assert self.__conf['load_model']['filename'] != '', \
                '__conf.load_model.filename is empty'

        self.__model = k.models.load_model(\
                f"{self.__conf['load_model']['path']}/{self.__conf['load_model']['filename']}")


    def fit(self):

        assert isinstance(self.__conf['data']['datax'], np.ndarray), \
                'trainx is not an numpy ndarray'
        assert isinstance(self.__conf['data']['datay'], np.ndarray), \
                'trainy is not an numpy ndarray'
        assert self.__mcheck != None and self.__clog != None, \
                'Callbacks were incompleted.\nDid you forget of setting callbacks?'
        assert isinstance(self.__mcheck, k.callbacks.ModelCheckpoint), \
                '__mcheck is not a ModelCheckpoint object'
        assert isinstance(self.__clog, k.callbacks.CSVLogger), \
                '__clog is not a CSVLogger object'

        mcheck_filepath = self.__conf['mcheck']['filepath']
        clog_filename = self.__conf['clog']['filename']
        mcheck_val = input(f'{mcheck_filepath} OK? [y|filepath]: ')
        clog_val = input(f'{clog_filename} OK? [y|filename]: ')
        review_check = input(f'Have you checked all the parameters? [y|n]: ')
        assert review_check.upper() == 'Y', \
                'Please, check all the parameters and come back here to fit the model'

        
        if mcheck_val.upper() != Y:
            self.__conf['mcheck']['filepath'] = mcheck_val
        if clog_val.upper() != Y:
            self.__conf['clog']['filename'] = clog_val

        self.__model = k.models.load_model(\
                self.__conf['load_model']['path']/self.__conf['load_model']['filename'])

        self.__model.fit(self.__conf['data']['datax'], self.__conf['data']['datay'], \
                        epochs = self.__conf['fit']['epochs'], \
                        callbacks = [self.__mcheck, self.__clog], \
                        batch_size = self.__conf['fit']['batch_size'], \
                        validation_split = self.__conf['fit']['validation_split'], \
                        shuffle = self.__conf['fit']['shuffle'])

    @staticmethod
    def make_report(conf: dict, out_path: str, trid: str) -> None:
        string = f"Name: {conf['data']['name']}\n"
        string += f"TRID: {trid}\n"
        string += f"Model: {conf['data']['model'].name}\n"
        string += f"Clog: {conf['clog']['filename']}\n"
        string += f"Mcheck:\n\tFilepath: {conf['mcheck']['filepath']}\n"
        string += f"\tMode: {conf['mcheck']['mode']}\n"
        string += f"\tMonitor: {conf['mcheck']['monitor']}\n"
        string += f"\tSave_best_only: {conf['mcheck']['save_best_only']}\n"
        string += f"Fit:\n\tData: {'|'.join(conf['fit']['ds_path'])}\n"
        string += f"\tBatch size: {conf['fit']['batch_size']}\n"
        string += f"\tEpochs: {conf['fit']['epochs']}\n"
        string += f"\tShuffle: {conf['fit']['shuffle']}\n"
        string += f"\tValidation split: {conf['fit']['validation_split']}\n"
        string += f"Compile:\n\tLoss: {conf['compile']['loss']}\n"
        string += f"\tMetrics: {'|'.join(conf['compile']['metric'])}\n"
        string += f"\tLearning rate: {conf['compile']['lr']}\n"
        string += f"\tWeight decay: {conf['compile']['wd']}\n"
        string += f"\tOptimizer: {conf['compile']['opt']}\n"
        string += f"\nEND:----------------------------------\n"

        with open(out_path, "w") as fh:
            fh.write(string)

