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
    Tests Fisher's LDA classification, using Savitsky Golay and PCA for preprocessing.

    
    Run this to get the data the first time:
    getData("Readings_Test1_raw_data.csv", "https://cn.dataone.org/cn/v2/resolve/KTorralvo.22.3") 
    """
    data = pd.read_csv("Readings_Test1_raw_data.csv", sep=";")
    wet_frogs, y_wet, dry_frogs, y_dry, posMap, speciesMap = preprocess(data)

    print("=========================================================================")
    print("|                             Classiying                                |")
    print("=========================================================================")
    # Train/Test/Val 70/15/15
    
    # Wet Belly
    
    # Dry Belly  
    

## MAIN ###########################################################################################
###################################################################################################
if __name__ == "__main__":
    experiments()