## IMPORTS ########################################################################################
###################################################################################################
import matplotlib.pyplot as plt
import numpy as np
from Preprocessing import *


## FISHERS LDA ####################################################################################
###################################################################################################
def FLDA(stuff):
    """
    does pca
    """
    things = "blep"
    return things


## LOOCV ##########################################################################################
###################################################################################################
def LOOCV(stuff):
    """
    does leave one out cross validation
    """
    things = "blep"
    return things

    
## DRIVER #########################################################################################
###################################################################################################
def experiments():
    """
    Tests the following method:
    S-G + Fourier + PCA + FLDA
    With two runs: wet vs dry imagery
    """
    # Run this to download the data.
    # data = getData("Readings_Test1_raw_data.csv", "https://cn.dataone.org/cn/v2/resolve/KTorralvo.22.3")
    data = pd.read_csv("Readings_Test1_raw_data.csv", sep=";")
    X, y, posMap, speciesMap = preprocess(data)

    # Train/Test/Val 70/15/15
    
    # Wet Belly
    
    # Dry Belly  
    

## MAIN ###########################################################################################
###################################################################################################
if __name__ == "__main__":
    experiments()