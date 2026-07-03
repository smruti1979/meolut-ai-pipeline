import torch
import torch.nn as nn


class TelemetryAnomalyDetector(nn.Module):
    """
    A PyTorch Autoencoder used for unsupervised anomaly detection.
    Learns normal baseline residual behaviors and flags deviations.
    """

    def __init__(self, input_dim: int = 3):
        super(TelemetryAnomalyDetector, self).__init__()
        # Encoder: Compress features to a latent space bottleneck
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )
        # Decoder: Reconstruct features back from latent space
        self.decoder = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


def evaluate_telemetry(data_matrix):
    """Initializes the model, processes data, and flags mathematical anomalies."""
    tensor_data = torch.from_numpy(data_matrix)
    model = TelemetryAnomalyDetector(input_dim=3)
    model.eval()  # Evaluation mode

    anomalies_detected = []

    with torch.no_grad():
        for idx, packet in enumerate(tensor_data):
            reconstruction = model(packet.unsqueeze(0))
            # Calculate Reconstruction Loss (Residual variance)
            loss = torch.mean((packet - reconstruction) ** 2).item()

            # Threshold chosen based on historical system tolerances (e.g., > 12.0 MSE)
            if loss > 12.0:
                anomalies_detected.append({
                    "packet_index": idx,
                    "toa_residual": float(packet[0]),
                    "foa_residual": float(packet[1]),
                    "polarization_state": "Linear/Degraded" if packet[2] == 0.0 else "LHCP",
                    "mse_loss": round(loss, 4)
                })

    return anomalies_detected