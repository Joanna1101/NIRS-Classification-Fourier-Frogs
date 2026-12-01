## IMPORTS ########################################################################################
###################################################################################################
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scipy
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit


## Data Acquisition ###############################################################################
###################################################################################################
def getData(filename, url):
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
    data = pd.read_csv("Readings_Test1_raw_data.csv", sep="\t")
    return data


## PCA ############################################################################################
###################################################################################################
def PCA(frogs):
    """
    Performs PC transform
    Inputs:  image..........(np.ndarray) one sample
             num...........(int) max number of principal components to return
    Outputs: proj_data.....(np.ndarray) 
             proj_data1....(np.ndarray)
             pcs...........(np.array) (200, num) principal components
             var...........(list) variance for each component
             var_ratios....(list) percentage variance explained for each component
    """                
    X = frogs - frogs.mean(axis = 0)                  
    C = np.cov(X, rowvar = False)            
    var, pcs = scipy.linalg.eigh(C)           # C is Hermitian! Yay!
    
    # sort and take largest
    idx = np.argsort(var)[::-1]               # largest eigenvalues first (argsort puts smallest first)
    var_ratios = var/var.sum()
    var_ratios = var_ratios[idx]
    var = var[idx]
    pcs = pcs[:, idx]
    
    proj_data = X@pcs                         # row: one pixel, num PC coefficients
    
    return proj_data, pcs, var, var_ratios


## PCA HELPERS ####################################################################################
###################################################################################################
def testKs(frogs, name):
    """
    Performs dimensionality reduction via PCA
    Inputs:  frogs........(np.array)
             name.........(string) wet vs dry
    Outputs: leapfrogs....(np.array) data projected using optimal number of PCs
             figure showing pcs vs variance explained
    """
    proj_data, pcs, var, var_ratios = PCA(frogs)
    varTot = np.cumsum(var_ratios)   
    
    sweetspot = 0
    saltyspot = 0
    for i in range(1, len(varTot)):
        if varTot[i] >= 0.98:
            saltyspot = i+1
            break
    for i in range(1, len(varTot)):
        if varTot[i] >= 0.999:
            sweetspot = i+1
            break
    
    plt.semilogx(np.arange(1, len(varTot)+1), varTot, color = "seagreen")
    plt.axhline(y = 0.95, linestyle = '--', color = "darkgreen", label = "95 %")
    plt.axhline(y = 0.99, linestyle = '--', color = "darkgreen", label = "99 %")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Total Between-Frog Variance Explained")
    plt.legend()
    plt.gca().set_facecolor("honeydew")
    plt.gcf().set_facecolor("honeydew")
    plt.title(f"{name} Samples had 99.9% variance explained using {sweetspot} PCs.")
    plt.savefig(f"testNumPCs_widerange_{name}.png")
    plt.close()
    
    zoom = varTot[sweetspot-50:sweetspot+10]
    plt.plot(np.arange(sweetspot-50, sweetspot+10), zoom, color = "seagreen")
    plt.axhline(y = 0.98, linestyle = '--', color = "darkgreen", label = "98 %")
    plt.axhline(y = 0.99, linestyle = '--', color = "darkgreen", label = "99 %")
    plt.plot(sweetspot, varTot[sweetspot], marker = 'o', markersize = 5, color = "deeppink", label = f"99.9% from {sweetspot} PCs")
    plt.plot(saltyspot, varTot[saltyspot], marker = 'o', markersize = 5, color = "orange", label = f"98.0% from {saltyspot} PCs")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Total Between-Frog Variance Explained")
    plt.legend()
    plt.gca().set_facecolor("honeydew")
    plt.gcf().set_facecolor("honeydew")
    plt.title(f"{name} Samples Area of Convergence")
    plt.savefig(f"testNumPCs_converge_{name}.png")
    plt.close()
        
    # Returning dim-reduced projected data
    print(f"Keeping {saltyspot} PCs for {name} samples")
    reducedPCs = pcs[:, :saltyspot]
    leapfrogs = frogs@reducedPCs
    
    return leapfrogs


## DRIVER #########################################################################################
###################################################################################################
def clean(data):
    """
    Inputs:  data..........(pandas dataframe) data loaded from csv
             K.............(optional int) specify number of pcs.
    Outputs: X.............(pandas dataframe) but pretty
             y.............(np array) class labels
             posMap........(dict) mapping of position to integer
             speciesMap....(dict) mapping of species to integer
    """
    
    # Map position column and species column to int
    posCodes, posLabels = pd.factorize(data["position"])
    speciesCodes, speciesLabels = pd.factorize(data["species"])
    data["position"] = posCodes
    data["species"] = speciesCodes
    
    # save label --> integer for later
    posMap = dict(enumerate(posLabels))
    speciesMap = dict(enumerate(speciesLabels))
    print("Position Labels:")
    print(posMap)
    print("Species Labels")
    print(speciesMap)
    
    # make wet dry column a 0/1
    data["manipulation"] = data["manipulation"].map({"dry": 0, "wet": 1}).astype(int)
    
    # get rid of filename and location columns
    data = data.drop(columns = ["Unnamed: 0", "site", "sample", "FileName"])
    
    return data, posMap, speciesMap

    
def preprocess(traindata, testdata, K=None):
    """
    Inputs:  data..........(pandas dataframe) data loaded from csv
             K.............(optional int) specify number of pcs.
    Outputs: wetPC1s.......(np array) first PC for all wet sample frogs
             y_wet.........(np array) correct species labels for wet frogs
             dryPC1s.......(np array) first PC for all dry sample frogs
             y_dry.........(np array) correct species labels for dry frogs
             posMap........(dict) mapping of position to integer
             speciesMap....(dict) mapping of species to integer
    """
    # Separate wet and dry
    wet = traindata["manipulation"] == 1
    dry = traindata["manipulation"] == 0
    X_wet_string = traindata.loc[wet].drop(columns=["species", "position", "manipulation"])
    X_dry_string = traindata.loc[dry].drop(columns=["species", "position", "manipulation"])
    y_wet = traindata.loc[wet, "species"].to_numpy()
    y_dry = traindata.loc[dry, "species"].to_numpy()      
    
    # test data
    wett = testdata["manipulation"] == 1
    dryt = testdata["manipulation"] == 0
    X_wet_stringt = testdata.loc[wett].drop(columns=["species", "position", "manipulation"])
    X_dry_stringt = testdata.loc[dryt].drop(columns=["species", "position", "manipulation"])
    y_wet_test = testdata.loc[wett, "species"].to_numpy()
    y_dry_test = testdata.loc[dryt, "species"].to_numpy() 
    
    # I love datatypes yaaaaaaaaaayyyyyyy
    X_wet = X_wet_string.replace(',', '', regex = True).astype(float).to_numpy()
    X_dry = X_dry_string.replace(',', '', regex = True).astype(float).to_numpy()
    wet_frogs_test = X_wet_stringt.replace(',', '', regex = True).astype(float).to_numpy()
    dry_frogs_test = X_dry_stringt.replace(',', '', regex = True).astype(float).to_numpy()
                   
    print(f"Data has {X_wet.shape[1]} spectral features.")
    
    # Savitsky-Golay
    smooth_wet = savgol_filter(X_wet, 33, 3, deriv = 1)
    smooth_dry = savgol_filter(X_dry, 33, 2, deriv = 1)
    smooth_wet_test = savgol_filter(wet_frogs_test, 33, 3, deriv = 1)
    smooth_dry_test = savgol_filter(dry_frogs_test, 33, 2, deriv = 1)     
    
    # PCA
    # Data has shape (89, 178). Want to find PCs that explain between-frog variation.
    print("Testing optimal number of Principal Components")
    
    if K is not None:
        # PCA then chop to K
        wet_proj_data, wet_pcs, wet_var, wet_var_ratios = PCA(smooth_wet)
        dry_proj_data, dry_pcs, dry_var, dry_var_ratios = PCA(smooth_dry)
        wet_reducedPCs = wet_pcs[:, :K]
        dry_reducedPCs = dry_pcs[:, :K]
        
        # Training mean
        wet_mean = X_wet.mean(axis = 0)
        dry_mean = X_dry.mean(axis = 0)
        
        # Project
        wet_frogs = (smooth_wet-wet_mean)@wet_reducedPCs
        dry_frogs = (smooth_dry-dry_mean)@dry_reducedPCs
        wet_frogs_test = (smooth_wet_test-wet_mean)@wet_reducedPCs
        dry_frogs_test = (smooth_dry_test-dry_mean)@dry_reducedPCs
    else:
        wet_frogs = testKs(smooth_wet, "Wet")
        dry_frogs = testKs(smooth_dry, "Dry")
    
    return wet_frogs, y_wet, dry_frogs, y_dry, wet_frogs_test, y_wet_test, dry_frogs_test, y_dry_test