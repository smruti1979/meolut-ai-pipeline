import os
import cv2
import numpy as np

from signal_processor import MeolutRealDataProcessor
from ml_detector import evaluate_telemetry
from genai_agent import MeolutDiagnosticAgent


def run_realtime_dashboard():
    print("[1/4] Loading Real Satellite Tracking Logs (TLE Catalog)...")
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "tle_catalog.txt")
    processor = MeolutRealDataProcessor()

    try:
        # Generate 150 path steps to provide a clean visual tracking loop
        telemetry_matrix = processor.generate_real_spatial_features(data_path, num_samples=150)
        print(f"-> Telemetry stream synthesized. Total tracking frames: {len(telemetry_matrix)}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return

    print("\n[2/4] Initializing Live PyTorch Anomaly Evaluation...")
    # Pre-evaluate the dataset using your PyTorch engine to retrieve structural anomalies
    anomalies = evaluate_telemetry(telemetry_matrix)
    anomaly_indices = {a["packet_index"]: a for a in anomalies}

    print("\n[3/4] Launching OpenCV Satellite Tracking Dashboard (Press 'q' to Exit)...")

    # Establish Canvas Metrics
    width, height = 800, 600
    window_name = "MEOLUT Real-Time Tracking & Calibration Space"
    cv2.namedWindow(window_name)

    # Historical coordinate storage to draw a permanent trail path
    trajectory_history = []

    for idx, frame_data in enumerate(telemetry_matrix):
        # Extract engineered telemetry parameters
        slant_range, toa_res, foa_drift = frame_data

        # Base Clean Dashboard Canvas (Dark Aerospace Slate Background)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:] = (20, 24, 30)

        # 1. Coordinate Grid System (Simulating MEOLUT Radar Grid Arrays)
        center_x, center_y = width // 2, height // 2 + 50
        cv2.circle(canvas, (center_x, center_y), 250, (60, 60, 60), 1)
        cv2.circle(canvas, (center_x, center_y), 150, (45, 45, 45), 1)
        cv2.circle(canvas, (center_x, center_y), 50, (30, 30, 30), 1)
        cv2.line(canvas, (center_x - 280, center_y), (center_x + 280, center_y), (40, 40, 40), 1)
        cv2.line(canvas, (center_x, center_y - 280), (center_x, center_y + 280), (40, 40, 40), 1)

        # 2. Dynamic Trajectory Vector Calculations
        # Scale slant ranges and residuals to render cleanly inside our screen space
        plot_x = int(center_x + (foa_drift * 40))
        plot_y = int(center_y - (toa_res / 300))

        # Append to historical tracking trail
        trajectory_history.append((plot_x, plot_y))

        # Render historical vector trail lines
        for i in range(1, len(trajectory_history)):
            cv2.line(canvas, trajectory_history[i - 1], trajectory_history[i], (0, 180, 0), 1)

        # 3. PyTorch Status Evaluation & Visual Alarms
        is_anomaly = idx in anomaly_indices
        if is_anomaly:
            # Flashing RED indicators for active signal distortions
            sat_color = (0, 0, 255)  # BGR Red
            sat_radius = 10
            status_text = "CRITICAL ANOMALY: TELEMETRY DISTORTION DETECTED"
            status_color = (0, 0, 255)
            # Draw an outer alert ring around the satellite vector target
            cv2.circle(canvas, (plot_x, plot_y), 22, (0, 0, 255), 2)
        else:
            # Stable GREEN indicators for clear tracking states
            sat_color = (0, 255, 0)  # BGR Green
            sat_radius = 7
            status_text = "SYSTEM STATUS: MEOLUT CALIBRATION NOMINAL"
            status_color = (0, 255, 0)

        # Draw Target Satellite Tracking Node
        cv2.circle(canvas, (plot_x, plot_y), sat_radius, sat_color, -1)

        # 4. Dashboard Metadata Overlay Text
        cv2.putText(canvas, "MEOLUT REAL-TIME CALIBRATION MONITOR", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        cv2.putText(canvas, status_text, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)

        # Raw Telemetry Matrix Text Displays
        cv2.putText(canvas, f"Frame Index: {idx:03d} / {len(telemetry_matrix)}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.putText(canvas, f"Est. Slant Range: {slant_range:.2f} km", (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.putText(canvas, f"TOA Residual     : {toa_res:.2f} us", (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.putText(canvas, f"FOA Doppler Drift: {foa_drift:.2f} Hz", (20, 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Display exit instruction shortcut
        cv2.putText(canvas, "Press 'q' to terminate visualization", (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

        # Update graphic frame display
        cv2.imshow(window_name, canvas)

        # Slow down frame pacing (approx 80ms interval step) to match standard terminal updates
        # If 'q' is pressed, exit immediately
        if cv2.waitKey(80) & 0xFF == ord('q'):
            print("-> Dashboard runtime closed manually by user.")
            break

    cv2.destroyAllWindows()

    # 5. Connect to GenAI Reporting tier if anomalies occurred
    if len(anomalies) > 0:
        print("\n[4/4] Activating LangChain Diagnostic Layer on Peak Anomaly Frame...")
        peak_incident = max(anomalies, key=lambda x: x['mse_loss'])
        agent = MeolutDiagnosticAgent()
        report = agent.analyze_anomaly(peak_incident)
        print("\nGenerated Executive Root-Cause Assessment Report:")
        print(report)


if __name__ == "__main__":
    run_realtime_dashboard()