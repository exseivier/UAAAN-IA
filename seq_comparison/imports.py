
#   imports.py
#   Imports all needed packages to train models

print("import numpy as np\nimport matplotlib.pýplotas plt\nimport tomllib as tml\nimport pprint")
import numpy as np, matplotlib.pyplot as plt, tomllib as tml
from pprint import pprint
print("from modules import:\n\tdatasets as ds\n\tfunctions as fn\n\tlaunchers as lch")
from modules import datasets as ds, functions as fn, models as md, models_2s as md2s, \
        launchers as lch, evaluate as eva
print("from sklearn import linear_model, metrics")
from sklearn import linear_model, metrics
print("importing reload")
from importlib import reload
import os
import pickle as pck

