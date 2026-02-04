# Variational Autoencoder for Anomaly Detection

## Project Overview
This project implements a Variational Autoencoder (VAE) from scratch using PyTorch to detect anomalies in high-dimensional data.

The model is trained only on normal data and learns a probabilistic latent representation using the reparameterization trick.

## Architecture
- Encoder outputs mean and log-variance
- Latent space sampling via reparameterization
- Decoder reconstructs input data

## Loss Function
A custom β-VAE loss is implemented:
- Reconstruction loss (Mean Squared Error)
- KL Divergence for latent space regularization

Total Loss = Reconstruction Loss + β × KL Divergence

## Dataset
Synthetic Gaussian data is used for training normal samples. Anomalies are simulated using shifted Gaussian distributions.

## Anomaly Detection
Anomaly scores are computed using a combination of reconstruction error and KL divergence. Higher scores indicate anomalous samples.

## Evaluation
Performance is evaluated using ROC-AUC. The model achieves strong anomaly separation with AUC values typically above 0.85.

## Observations
Lower β values improve reconstruction fidelity, while higher β values enforce stronger latent regularization. A balanced β provides optimal anomaly detection performance.