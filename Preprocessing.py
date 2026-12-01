## IMPORTS ########################################################################################
###################################################################################################
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scipy
from scipy.signal import savgol_filter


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
def PCA(frog, numPCs):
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
    H, W, B = frog.shape
    X = frog.reshape(-1, B)                 
    X = X - X.mean(axis = 0)                  # average each band
    C = np.cov(X, rowvar = False)             # cols are variables
    var, pcs = scipy.linalg.eigh(C)           # C is Hermitian! Yay!
    
    # sort and take largest
    idx = np.argsort(var)[::-1]               # largest eigenvalues first (argsort puts smallest first)
    var_ratios = var/var.sum()
    var_ratios = var_ratios[idx][:numPCs]
    var = var[idx][:numPCs]
    pcs = pcs[:, idx][:, :numPCs]
    
    proj_data = X@pcs                         # row: one pixel, num PC coefficients
    
    # Reshape to image format
    proj_data = proj_data.reshape(H, W, numPCs)
    proj_data1 = proj_data[:, :, 0] # first PC
    
    return proj_data, proj_data1, pcs, var, var_ratios


## PCA HELPERS ####################################################################################
###################################################################################################
def testKs(frogs, name):
    """
    Performs dimensionality reduction via PCA
    Inputs:  frogs.....(np.array)
             name......(string) wet vs dry
    Outputs: bestK.....(int) the K that explained most variance
             figure showing pcs vs variance explained
    """
    Ks = np.arange(3, 14, 1)
    varExplained = []
    
    # for each K taking average across all imgs of total variance explained
    for K in Ks:
        varExplainedTotals = []
        for frog in frogs:
            proj_data, pcs, var, var_ratios = PCA(frog, K)
            varTot = np.cumsum(var_ratios)[-1]
            varExplainedTotals.append(varTot)
        avgtot = np.mean(varExplainedTotals)
        varExplained.append(avgtot)
    
    plt.plot(Ks, varExplained, marker = "o", color = "mediumvioletred")
    plt.axhline(y = 0.95, linestyle = '--', color = "royalblue", label = "95 %")
    plt.axhline(y = 0.99, linestyle = '--', color = "royalblue", label = "99 %")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Total Variance Explained")
    plt.legend()
    plt.title(f"{name} Samples had {varExplained[-1]:.5f} variance explained using {Ks[-1]} PCs.")
    plt.savefig(f"testNumPCs_{name}.png")
    
    # This is dumb
    bestK = 0
    for i in range(len(Ks)):
        if varExplained[i] >= 0.999:
            bestK = Ks[i]
            break 
        
    return bestK


## DRIVER #########################################################################################
###################################################################################################
def preprocess(data):
    """
    Inputs:  data....(pandas dataframe) data loaded from csv
    Outputs: wetPC1s.......(np array) first PC for all wet sample frogs
             y_wet.........(np array) correct species labels for wet frogs
             dryPC1s.......(np array) first PC for all dry sample frogs
             y_dry.........(np array) correct species labels for dry frogs
             posMap........(dict) mapping of position to integer
             speciesMap....(dict) mapping of species to integer
    """
    
    # Map position column and species column to int
    posCodes, posLabels = pd.factorize(data["position"])[0]
    speciesCodes, speciesLabels = pd.factorize(data["species"])[0]
    data["position"] = posCodes
    data["species"] = speciesCodes
    
    # save label --> integer for later
    posMap = dict(enumerate(posLabels))
    speciesMap = dict(enumerate(speciesLabels))
    print("Position Labels:")
    print(posMap)
    print("Species Labels")
    print(speciesMap)
    
    # how many bands do we have???
    bandcols = []

    for col in data.columns:
        if isinstance(col, float):
            bandcols.append(col)

    print(f"Data has {len(bandcols)} spectral bands.")
    
    # make wet dry column a 0/1
    data["manipulation"] = data["manipulation"].map({"dry": 0, "wet": 1}).astype(int)
    
    # get rid of filename and location columns
    data = data.drop(columns = ["site", "sample", "FileName"])
    
    # Separate data from label
    y = data["species"].to_numpy()
    X = data.drop(columns=["species"]).to_numpy()
    
    # Separate wet and dry
    wet = data["manipulation"] == 1
    dry = data["manipulation"] == 0
    X_wet = data.loc[wet].drop(columns=["species", "position", "manipulation"]).to_numpy()
    X_dry = data.loc[dry].drop(columns=["species", "position", "manipulation"]).to_numpy()
    y_wet = data.loc[wet, "species"].to_numpy()
    y_dry = data.loc[dry, "species"].to_numpy()        
    
    # Savitsky-Golay
    smooth_wet = savgol_filter(X_wet, 33, 3, deriv = 1)
    smooth_dry = savgol_filter(X_dry, 33, 2, deriv = 1)    
    
    # PCA
    wetK = testKs(smooth_wet, "wet")
    dryK = testKs(smooth_dry, "dry")
    
    wetPC1s = []
    dryPC1s = []
    
    for wet_frog in X_wet:
        proj_data, proj_data1, pcs, var, var_ratios = PCA(wet_frog, wetK)
        wetPC1s.append(proj_data1)
        
    for dry_frog in X_dry:
        proj_data, proj_data1, pcs, var, var_ratios = PCA(dry_frog, dryK)
        dryPC1s.append(proj_data1) 
    
    return wetPC1s, y_wet, dryPC1s, y_dry, posMap, speciesMap