import numpy as np

# Recreate the training data with the fixed seed used in main.py
np.random.seed(101)
x = np.linspace(0, 50, 50).astype(np.float32)
x += np.random.uniform(-4, 4, 50)

# Do NOT reseed here; main.py seeds once and the RNG continues for the y noise
y = np.linspace(0, 50, 50).astype(np.float32)
y += np.random.uniform(-4, 4, 50)

# Learned parameters from training (copied from main.py run)
weight = 1.0198681354522705
bias = 0.025623828202784538

y_pred = weight * x + bias
ss_res = np.sum((y - y_pred) ** 2)
mse = ss_res / len(x)
rmse = np.sqrt(mse)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"MSE={mse:.6f}")
print(f"RMSE={rmse:.6f}")
print(f"R2={r2:.6f}")
