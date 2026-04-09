import pandas as pd
from sklearn.model_selection import train_test_split

#Load CSV file
dataset = pd.read_csv(r'C:\Users\Thisandu\Documents\BJT-Optimizer\bjt_circuit_data.csv')
print (dataset.head()) #for check Data table is correct or not

# Seperate Features and Targets
X = dataset[['Vcc_Volts','Beta','Target_Ic_mA','Target_Vce_Volts']]
y = dataset[['Calculated_Rc_kOhm','Calculated_Rb_kOhm']] 

# Seperate data for Testing and Training
X_train,X_test,y_train,y_test = train_test_split(X ,y ,test_size=0.2, random_state= 69)
#Checking shape
print("Training Inputs shape:", X_train.shape)
print("Testing Inputs shape:", X_test.shape)

from sklearn.ensemble import RandomForestRegressor

# 1. Split the training answers into two separate lists
y_train_Rc = y_train['Calculated_Rc_kOhm']
y_train_Rb = y_train['Calculated_Rb_kOhm']

# 2. Build and Train the "Rc Expert" AI
print("⏳ Training Rc Expert AI...")
model_Rc = RandomForestRegressor(n_estimators=150, random_state=69)
model_Rc.fit(X_train, y_train_Rc)
predictions_Rc = model_Rc.predict(X_test)

# 3. Build and Train the "Rb Expert" AI
print("⏳ Training Rb Expert AI...")
model_Rb = RandomForestRegressor(n_estimators=150, random_state=69)
model_Rb.fit(X_train, y_train_Rb)
predictions_Rb = model_Rb.predict(X_test)

# 4. Glue the two separate predictions back together so your graph code still works!
import numpy as np
predictions = np.column_stack((predictions_Rc, predictions_Rb))
import numpy as np
print(np.round(predictions[:5], 2))

print("\n--- First 5 Real Answers ---")
print(y_test.head())

#calculate grade
from sklearn.metrics import r2_score

final_grade = r2_score(y_test,predictions)
print(f"Ai model Accuracy : {final_grade* 100:.2f}%")

import matplotlib.pyplot as plt
y_real = y_test.values

plt.figure(figsize=(12,5))

#graph 1:Collector Resistor (Rc) - Column 0
plt.subplot(1,2,1)
plt.scatter(y_real[:,0],predictions[:,0],alpha = 0.5, c='b')
plt.plot([y_real[:,0].min(),y_real[:,0].max()],
         [y_real[:,0].min(),y_real[:,0].max()],
         'k--',lw=2)
plt.title("Actual vs Predicted: Rc (kΩ)")
plt.xlabel("Actual Rc")
plt.ylabel("Predicted Rc")

# Graph 2: Base Resistor (Rb) - Column 1
plt.subplot(1, 2, 2)
plt.scatter(y_real[:, 1], predictions[:, 1], alpha=0.5, color='red')
plt.plot([y_real[:, 1].min(), y_real[:, 1].max()], 
         [y_real[:, 1].min(), y_real[:, 1].max()], 
         'k--', lw=2)
plt.title("Actual vs Predicted: Rb (kΩ)")
plt.xlabel("Actual Rb")
plt.ylabel("Predicted Rb")

plt.tight_layout()
plt.show()