import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torch import optim
from sklearn.metrics import roc_auc_score
from vae import VAE, vae_loss

# Generate synthetic data
np.random.seed(42)
normal_data = np.random.normal(0, 1, (10000, 20))
anomalies = np.random.normal(5, 1.5, (1000, 20))

train_data = torch.tensor(normal_data, dtype=torch.float32)
test_data = torch.tensor(
    np.vstack([normal_data[:2000], anomalies]), dtype=torch.float32
)
test_labels = np.hstack([np.zeros(2000), np.ones(1000)])

# DataLoader
loader = DataLoader(TensorDataset(train_data), batch_size=128, shuffle=True)

# Model
model = VAE()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 30
beta = 1.0

for epoch in range(epochs):
    total_loss = 0
    for batch in loader:
        x = batch[0]
        optimizer.zero_grad()
        x_hat, mu, logvar = model(x)
        loss, _, _ = vae_loss(x, x_hat, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

# Anomaly Scoring
model.eval()
scores = []

with torch.no_grad():
    for x in test_data:
        x = x.unsqueeze(0)
        x_hat, mu, logvar = model(x)
        recon = torch.mean((x - x_hat) ** 2).item()
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()).item()
        scores.append(recon + kl)

auc = roc_auc_score(test_labels, scores)
print("ROC-AUC:", auc)