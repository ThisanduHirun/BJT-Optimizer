import numpy as np
import pandas as pd

print("....Generating BJT Circuit Data.........")

# diside no of sample circuits
no_samples = 50000

#Generate random inputs
#Vcc(Supply Voltage) between 5V and 15V
Vcc = np.random.uniform(5.0, 15,no_samples)

#BEta between 50-200
beta = np.random.uniform(50 ,200, no_samples)

#Collector current between 1 -10 mA
Ic_mA = np.random.uniform(1 , 10 ,no_samples)

#Voltage across transister(Less than Vcc)
Vce = np.random.uniform(2.0 , Vcc-1.0, no_samples)

#Base current
Ib_mA = Ic_mA / beta

#Collector Resistor in KiloOhm
Rc_kOhm = ( Vcc - Vce)/ Ic_mA

#Base resistor in koloOhm
Rb_kOhm = ( Vcc - 0.7 )/ Ib_mA

#make pandas DataFrame using geneated np.arrays
data = {
    "Vcc_Volts" : np.round(Vcc, 2),
    "Beta" : np.round(beta,1),
    "Target_Ic_mA" : np.round(Ic_mA,2),
    "Target_Vce_Volts" : np.round(Vce, 2),
    "Calculated_Rc_kOhm" : np.round(Rc_kOhm, 2),
    "Calculated_Rb_kOhm" : np.round(Rb_kOhm, 2)
}

df = pd.DataFrame(data)

df.to_csv("bjt_circuit_data.csv", index = False)
print("...Successfully generated  BJT circuit combinations!...")
print("...Saved to 'bjt_circuit_data.csv...'")