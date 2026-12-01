## IMPORTS ########################################################################################
###################################################################################################
import matplotlib.pyplot as plt
import numpy as np
from Preprocessing import *
from scipy.linalg import eigh
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


## FISHY HELPERS ##################################################################################
###################################################################################################
def scatterFisher(data, labels, tt, moist, speciesMap):
    """ 
    Inputs:  data..........(np array) train data projected to fisher space
             labels........(np array) corresponding labels
             tt............(string) train or test
             moist.........(string) wet or dry
             speciesMap....(dict) species to int conversion
    Outputs: scatterplot of data with first two fisher components
    """
    colors = ["red", "orange", "yellow", "limegreen", "dodgerblue", "mediumblue", "blueviolet", "violet"]
    
    for i, label in enumerate(np.unique(labels)):
        just_this_label = labels == label
        plt.scatter(data[just_this_label, 0], data[just_this_label, 1], marker ='o', s = 7, alpha = 0.5, label = f"{speciesMap[label]}", color = colors[i])
        
    plt.xlabel("Fisher Direction 1")
    plt.ylabel("Fisher Direction 2")
    plt.title(f"Projected {tt}ing Data")
    plt.legend(title = "Class")
    plt.tight_layout()
    plt.savefig(f"{moist}_Scatter_Fisher_{tt}.png")
    plt.close()
    
def confusion(ytest, ypred, name, speciesMap):
    """ 
    Inputs:  ytest.........(np array) fisher LDA predicted labels
             ypred.........(np array) ground truth labels
             name..........(string) is this wet or dry sample data
             speciesMap....(dict) species to int conversion
    Outputs: confusion matrix plot
    """
    froggies = [speciesMap[i] for i in range(len(speciesMap))]
    confused = confusion_matrix(ytest, ypred, labels = [0,1,2,3,4,5,6,7])
    display = ConfusionMatrixDisplay(confusion_matrix=confused, display_labels=froggies)
    display.plot(cmap = "Greens", values_format = "d")
    plt.xticks(rotation=45, ha='right')
    plt.title(f"{name} Samples Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{name}_Confusion_Matrix.png")
    plt.close()
    
    
## FISHERS LDA ####################################################################################
###################################################################################################
def fisherLDA(data, labels):
    """
    Does fisher LDA
    Inputs:  Data..................(np array) hyperspectral image data
             labels................(np array) corresponding class labels
    Outputs: discrim_directions....(np array) first three Fisher discriminant directions
    """
    # Loading data in 
    data = np.asarray(data, dtype = float)
    labels = np.asarray(labels)
    nsamples, nfeatures = data.shape # should always be 13 features 
    classes = np.unique(labels)
    
    mu = np.mean(data, axis = 0)
        
    # Within-class and between-class scatter matrices
    Sw = np.zeros((nfeatures, nfeatures))
    Sb = np.zeros((nfeatures, nfeatures))
    
    # Forming Sw, Sb for each class
    for c in classes:
        Xc = data[labels ==c]
        muc = np.mean(Xc, axis = 0)
        nc = Xc.shape[0]
        
        Sw += (Xc - muc).T@(Xc - muc)
        
        mudiff_colvec = (muc-mu).reshape(-1,1)
        Sb += nc*(mudiff_colvec@mudiff_colvec.T)
     
    print("Rank of Sw:", np.linalg.matrix_rank(Sw))
    print("Condition number:", np.linalg.cond(Sw))
        
    # Gen. Eigenvalue problem, thank you scipy
    evals, evecs = eigh(Sb, Sw)
    # print(f"eigenvalues: {evals}") # i dont actually really want to see this every time
    
    # Sort by largest eigenvalue
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    
    # Pull out top 7
    discrim_directions = evecs[:, :len(classes)-1]
    
    return discrim_directions   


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
    wet_class_accs = []
    dry_class_accs = []
    
    for K in [2, 4, 6, 8, 10, 15, 20]: 
        print("=========================================================================")
        print("|                           Preprocessing                               |")
        print("=========================================================================")
        data = pd.read_csv("Readings_Test1_raw_data.csv", sep=";")
        frogs, posMap, speciesMap = clean(data)
        trainFrogs, testFrogs = train_test_split(frogs, test_size = 0.2, random_state = 57, stratify = frogs["species"])
        wetTrain, wetTrain_y, dryTrain, dryTrain_y, wetTest, wetTest_y, dryTest, dryTest_y = preprocess(trainFrogs, testFrogs, K)

        print("=========================================================================")
        print("|                             Classiying                                |")
        print("=========================================================================")
        
        # FLDA
        wetW = fisherLDA(wetTrain, wetTrain_y)
        dryW = fisherLDA(dryTrain, dryTrain_y)
            
        # Projecting into fisher subspace
        wetTrain_proj = wetTrain@wetW
        wetTest_proj = wetTest@wetW  
        
        dryTrain_proj = dryTrain@dryW
        dryTest_proj = dryTest@dryW
        
        # Predicted labels
        wetClasses = np.unique(wetTrain_y)
        wetCentroids = np.array([wetTrain_proj[wetTrain_y == c].mean(axis=0) for c in wetClasses])
        wetDists = np.sum((wetTest_proj[:, None, :] - wetCentroids[None, :, :])**2, axis = 2)
        wetPred_y = wetClasses[np.argmin(wetDists, axis=1)]
        
        dryClasses = np.unique(dryTrain_y)
        dryCentroids = np.array([dryTrain_proj[dryTrain_y == c].mean(axis=0) for c in dryClasses])
        dryDists = np.sum((dryTest_proj[:, None, :] - dryCentroids[None, :, :])**2, axis = 2)
        dryPred_y = dryClasses[np.argmin(dryDists, axis=1)]
        
        wet_acc = np.mean(wetPred_y == wetTest_y)
        dry_acc = np.mean(dryPred_y == dryTest_y)

        wet_class_accs.append(wet_acc)
        dry_class_accs.append(dry_acc)

        print(f"K = {K}: Wet Accuracy = {wet_acc:.3f}, Dry Accuracy = {dry_acc:.3f}")
        
    # Classification accuracy vs K
    Ks = [2, 4, 6, 8, 10, 15, 20]
    plt.plot(Ks, wet_class_accs, marker = 'o', color = 'darkgreen', label = 'Wet')
    plt.plot(Ks, dry_class_accs, marker = 'o', color = 'deeppink', label = 'Dry')
    plt.xlabel("Number of PCs")
    plt.ylabel("Classification Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Ks_vs_Class_Acc.png")
    plt.close() 
    
    # Plotting
    # scatterFisher(wetTrain_proj, wetTrain_y, "Train", "Wet", speciesMap)
    # scatterFisher(wetTest_proj, wetTest_y, "Test", "Wet", speciesMap)
    # confusion(wetTest_y, wetPred_y, "Wet", speciesMap)
    
    # scatterFisher(dryTrain_proj, dryTrain_y, "Train", "Dry", speciesMap)
    # scatterFisher(dryTest_proj, dryTest_y,  "Test", "Dry", speciesMap)
    # confusion(dryTest_y, dryPred_y, "Dry", speciesMap)

    # LOOCV 
    

## MAIN ###########################################################################################
###################################################################################################
if __name__ == "__main__":
    experiments()