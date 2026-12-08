import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = {
    'Day': list(range(1, 11)),
    'Normal_Usage': [15.2, 14.8, 15.0, 14.9, 15.1, 14.7, 15.3, 15.1, 14.8, 15.0],
    'Meter_Reading': [15.3, 14.7, 15.0, 10.5, 15.0, 14.8, 15.4, 9.9, 14.7, 15.0]
}
df = pd.DataFrame(data)

df['Difference'] = df['Normal_Usage'] - df['Meter_Reading']

mean_diff = df['Difference'].mean()
std_diff = df['Difference'].std()
df['Z_score'] = (df['Difference'] - mean_diff) / std_diff

df['Anomaly'] = df['Z_score'].apply(lambda x: '⚠️ Theft' if abs(x) > 1.5 else 'Normal')

print(df)

plt.figure(figsize=(10,5))
plt.plot(df['Day'], df['Difference'], marker='o', label='Difference (kWh)')
plt.axhline(mean_diff + 2*std_diff, color='red', linestyle='--', label='Theft Threshold')
plt.axhline(mean_diff - 2*std_diff, color='red', linestyle='--')
plt.title('Power Theft Detection')
plt.xlabel('Day')
plt.ylabel('Difference (Normal - Meter)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

