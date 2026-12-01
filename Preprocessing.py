## IMPORTS ##################################################################################################
#############################################################################################################
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import re
import scipy
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit


## Data Acquisition #########################################################################################
#############################################################################################################
def getData(filename, url):
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
    data = pd.read_csv("Readings_Test1_raw_data.csv", sep="\t")
    return data


## PCA ######################################################################################################
#############################################################################################################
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
    # X = frogs - frogs.mean(axis = 0)                  
    C = np.cov(frogs, rowvar = False)            
    var, pcs = scipy.linalg.eigh(C)           # C is Hermitian! Yay!
    
    # sort and take largest
    idx = np.argsort(var)[::-1]               # largest eigenvalues first (argsort puts smallest first)
    var_ratios = var/var.sum()
    var_ratios = var_ratios[idx]
    var = var[idx]
    pcs = pcs[:, idx]
    
    proj_data = frogs@pcs                         # row: one pixel, num PC coefficients
    
    return proj_data, pcs, var, var_ratios


## PCA HELPERS ##############################################################################################
#############################################################################################################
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
    
    print("Variances")
    sweetspot = 7
    saltyspot = 6
    for i in range(0, 8):
        print(varTot[i])
        if varTot[i] > 0.999:
            sweetspot = i
            saltyspot = i-1
            break
    
    plt.semilogx(np.arange(1, len(varTot)+1), varTot, color = "seagreen")
    plt.axhline(y = 0.95, linestyle = '--', color = "darkgreen", label = "95 %")
    plt.axhline(y = 0.99, linestyle = '--', color = "darkgreen", label = "99 %")
    plt.plot(sweetspot, varTot[sweetspot], marker = 'o', markersize = 5, color = "deeppink", label = f"{varTot[sweetspot]*100:.2f}% from {sweetspot} PCs")
    plt.plot(saltyspot, varTot[saltyspot], marker = 'o', markersize = 5, color = "orange", label = f"{varTot[saltyspot]*100:.2f}% from {saltyspot} PCs")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Total Between-Frog Variance Explained")
    plt.legend()
    plt.gca().set_facecolor("honeydew")
    plt.gcf().set_facecolor("honeydew")
    plt.title(f"{name} Samples had 99.9% variance explained using {sweetspot} PCs.")
    plt.savefig(f"testNumPCs_widerange_{name}.png")
    plt.close()
        
    # Returning dim-reduced projected data
    print(f"Keeping {sweetspot} PCs for {name} samples")
    reducedPCs = pcs[:, :sweetspot]
    leapfrogs = frogs@reducedPCs
    
    return leapfrogs


## SPECTRAL AVERAGING #######################################################################################
#############################################################################################################
def avg_frog(X, y, positions, groups):
    """
    Averages dorsal and ventral readings for each individual frog
    Inputs:  X..............(np array) frogyyy spectra
             y..............(np array) frog species
             positions......(np array) dorsal vs ventral
             groups.........(np array) frog ID's
    Outputs: avg_spectra....(np array) collapsed spectra
             avg_labels.....(np array) frog species
             avg_groups.....(np array) frog IDs
    """
    unique_froggies = np.unique(groups)
    avg_spectra = []
    avg_labels = []
    avg_groups = []
    
    for forg in unique_froggies:
        mask = groups == forg
        spectra = X[mask]
        labels = y[mask]
        pos = positions[mask]
        
        dorsal = spectra[pos == 0]
        ventral = spectra[pos == 1]
        avg_d = dorsal.mean(axis = 0)
        avg_v = ventral.mean(axis = 0)
        avg_tot = (avg_d + avg_v)/2
        
        avg_spectra.append(avg_tot)
        avg_labels.append(labels[0])
        avg_groups.append(forg)
    
    return np.array(avg_spectra), np.array(avg_labels), np.array(avg_groups)
    


## DRIVER ###################################################################################################
#############################################################################################################
def begoneCommas(spectral_val):
    if pd.isna(spectral_val):
        return np.nan

    s = str(spectral_val).strip()
    s = s.replace(",", "")

    # Keep only digit-based values for this conversion
    if not re.fullmatch(r"\d+", s):
        raise ValueError(f"Unexpected spectral value: {spectral_val!r}")

    # Place decimal point after the first digit
    return float(s[0] + "." + s[1:]) if len(s) > 1 else float(s)
    
def preprocess(data):
    """
    Cleans data, runs Savitsky-Golay
    Inputs:  data..........(pandas dataframe) data loaded from csv
    Outputs: smooth_wet....(np array) processed wet frog data
             y_wet.........(np array) wet frog labels
             smooth_dry....(np array) processed dry frog data
             y_dry.........(np array) dry frog labels
             posMap........(dict) mapping of position to integer
             speciesMap....(dict) mapping of species to integer
    """
    print("\n_________________________________________________________________")
    print("Preprocessing")
    print("_________________________________________________________________")
    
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
    
    # Separate wet and dry
    wet = data["manipulation"] == 1
    dry = data["manipulation"] == 0
    
    spectral_cols = data.columns[7:]
    X_wet = data.loc[wet][spectral_cols].apply(lambda col: col.map(begoneCommas)).to_numpy()
    X_dry = data.loc[dry][spectral_cols].apply(lambda col: col.map(begoneCommas)).to_numpy() 
    
    # Savitsky-Golay
    # smooth_wet = savgol_filter(X_wet, 33, 2, deriv = 1)
    # smooth_dry = savgol_filter(X_dry, 33, 2, deriv = 1)  
    
    # print(f"Smooth Wet Froggy:\n {smooth_wet[0]}")
    # print(f"Smooth Dry Froggy:\n {smooth_dry[0]}")
    
    y_wet = data.loc[wet, "species"].to_numpy()
    y_dry = data.loc[dry, "species"].to_numpy() 
    
    # Test K's here for PCA. Looks like 7 is plenty.
    wet_proj = testKs(X_wet, "Wet")
    dry_proj = testKs(X_dry, "Dry")
    
    sample_wet = data.loc[wet, "sample"].to_numpy()
    sample_dry = data.loc[dry, "sample"].to_numpy()
    
    position_wet = data.loc[wet, "position"].to_numpy()
    position_dry = data.loc[dry, "position"].to_numpy()

    return X_wet, y_wet, sample_wet, position_wet, X_dry, y_dry, sample_dry, position_dry, posMap, speciesMap