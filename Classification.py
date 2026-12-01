## IMPORTS ##################################################################################################
#############################################################################################################
import matplotlib.pyplot as plt
import numpy as np
from Preprocessing import *
from scipy.linalg import eigh
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


## LOOCV ####################################################################################################
#############################################################################################################
def LOOCV(frogs, labels, K):
    loo = LeaveOneOut()
    correct = 0
    total = 0
    preds = np.zeros(len(labels), dtype = int)
    
    for train_idx, test_idx in loo.split(frogs):
        train_frogs = frogs[train_idx]
        test_frogs = frogs[test_idx]
        train_y = labels[train_idx]
        test_y = labels[test_idx]
        
        # Centering and scaling
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_frogs)
        test_scaled = scaler.transform(test_frogs)
        
        # PCA
        proj_data, pcs, var, var_ratios = PCA(train_scaled)
        pcs = pcs[:, :K]
        
        # Project
        train_proj = train_scaled @ pcs
        test_proj = test_scaled @ pcs
        # train_proj = train_scaled
        # test_proj = test_scaled
        
        # LDA
        lda = LinearDiscriminantAnalysis()
        lda.fit(train_proj, train_y)
        pred = lda.predict(test_proj)
        
        # Accuracy
        preds[test_idx] = lda.predict(test_proj)
        correct += (pred[0] == test_y[0])
        total += 1
    
    acc = correct/total
    return acc, preds
            
    
        
## DRIVER ###################################################################################################
#############################################################################################################
def experiments(testKs):
    """
    Tests Fisher's LDA classification, using Savitsky Golay and PCA for preprocessing.

    Run this to get the data the first time:
    getData("Readings_Test1_raw_data.csv", "https://cn.dataone.org/cn/v2/resolve/KTorralvo.22.3") 
    """
    data = pd.read_csv("Readings_Test1_raw_data.csv", sep=";")
    wet_frogs, wet_y, wet_groups, wet_pos, dry_frogs, dry_y, dry_groups, dry_pos, posMap, speciesMap = preprocess(data)
    
    # Average the dorsal and ventral spectra per froggy
    wet_avg, wet_avg_y, wet_avg_groups = avg_frog(wet_frogs, wet_y, wet_pos, wet_groups)
    dry_avg, dry_avg_y, dry_avg_groups = avg_frog(dry_frogs, dry_y, dry_pos, dry_groups)
    
    # Testing number of PCs
    best_moist = 0
    best_dessicated = 0
    moist_K = 0
    crunchy_K = 0
        
    if testKs:
        print("\n_________________________________________________________________")
        print("Testing K's")
        print("_________________________________________________________________")
        Ks = [2, 3, 4, 5, 6, 7]
        wet_accs = []
        dry_accs = []
        
        for K in Ks:
            # LOOCV time        
            wet_acc, wet_preds = LOOCV(wet_avg, wet_avg_y, K)
            print(f"For K = {K}, achieved {wet_acc} accuracy for wet data")
            wet_accs.append(wet_acc)
            if wet_acc > best_moist: 
                best_moist = wet_acc
                moist_K = K 
            
            dry_acc, dry_preds = LOOCV(dry_avg, dry_avg_y, K)
            print(f"For K = {K}, achieved {dry_acc} accuracy for dry data")
            dry_accs.append(dry_acc)
            if dry_acc > best_dessicated: 
                best_dessicated = dry_acc
                crunchy_K = K
            
        plt.plot(Ks, wet_accs, marker = 'o', color = 'darkgreen', label = 'Wet')
        plt.plot(Ks, dry_accs, marker = 'o', color = 'deeppink', label = 'Dry')
        plt.xlabel("Number of PCs")
        plt.ylabel("Classification Accuracy")
        plt.gca().set_facecolor("honeydew")
        plt.gcf().set_facecolor("honeydew")
        plt.legend()
        plt.tight_layout()
        plt.savefig("Ks_vs_Class_Acc.png")
        plt.close() 
    
    
    print("_________________________________________________________________")
    print("Evaluation for best K")
    print("_________________________________________________________________")
    if testKs:
        print("Wet LOOCV....")
        wet_acc, wet_preds = LOOCV(wet_avg, wet_avg_y, moist_K)
        print("Dry LOOCV....")
        dry_acc, dry_preds = LOOCV(dry_avg, dry_avg_y, crunchy_K)
        print(f"Wet data, K = {moist_K}: {wet_acc:.5f}")
        print(f"Dry data, K = {crunchy_K}: {dry_acc:.5f}")
    else:
        print("Wet LOOCV....")
        wet_acc, wet_preds = LOOCV(wet_avg, wet_avg_y, 7)
        print("Dry LOOCV....")
        dry_acc, dry_preds = LOOCV(dry_avg, dry_avg_y, 7)
        print(f"Wet data, K = {6}: {wet_acc:.5f}")
        print(f"Dry data, K = {5}: {dry_acc:.5f}")
        
    species_names = [speciesMap[i] for i in range(8)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for ax, y_true, y_pred, title in [(axes[0], wet_avg_y, wet_preds, "Wet"), (axes[1], dry_avg_y, dry_preds, "Dry")]:
        cm = confusion_matrix(y_true, y_pred, labels = np.arange(8))
        disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = species_names)
        disp.plot(ax=ax, xticks_rotation=45, cmap="Greens", colorbar=False)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig("Confused_With_SG.png")
    

## MAIN #####################################################################################################
#############################################################################################################
if __name__ == "__main__":
    experiments(True)