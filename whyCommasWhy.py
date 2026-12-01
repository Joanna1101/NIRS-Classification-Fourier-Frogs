import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def convert_spectrum_value(value):
    if pd.isna(value):
        return np.nan

    s = str(value).strip()
    s = s.replace(",", "")

    # Keep only digit-based values for this conversion
    if not re.fullmatch(r"\d+", s):
        raise ValueError(f"Unexpected spectral value: {value!r}")

    # Place decimal point after the first digit
    return float(s[0] + "." + s[1:]) if len(s) > 1 else float(s)

data = pd.read_csv("Readings_Test1_raw_data.csv", sep=";")
spectral_cols = data.columns[7:]

X = data[spectral_cols].apply(lambda col: col.map(convert_spectrum_value)).to_numpy()

print("Shape:", X.shape)
print("Minimum:", np.nanmin(X))
print("Maximum:", np.nanmax(X))
print("Mean:", np.nanmean(X))
print("NaNs:", np.isnan(X).sum())

# Compare the first 30 values
for col in spectral_cols[:30]:
    raw = data.loc[0, col]
    converted = convert_spectrum_value(raw)
    print(col, raw, "->", converted)
    
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

indices = [0, 50, 178, 250]

for ax, idx in zip(axes.flat, indices):
    ax.plot(spectral_cols.astype(float), X[idx])
    ax.set_title(f"Spectrum {idx}")
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel("Absorbance")
    ax.invert_xaxis()

plt.tight_layout()
plt.show()