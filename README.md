### Intelligent MEOLUT Telemetry Calibration & Real-Time AI Dashboard

An end-to-end processing pipeline that unites traditional satellite signal processing frameworks with Machine Learning (ML) and Generative AI (GenAI). This system ingests authentic satellite Two-Line Element (TLE) tracking catalogs, mathematically engineers 3D spatial telemetry metrics, autonomously detects signal anomalies via a deep learning engine, and displays a live tracking dashboard that triggers an LLM-driven root-cause diagnostic report.

* * *

### 🛰️ Architectural Overview

Modern satellite ground segments require rapid, precise handling of Time-of-Arrival (TOA) and Frequency-of-Arrival (FOA) metrics to sustain high-precision COSPAS-SARSAT global search-and-rescue (SAR) capabilities. This system shifts manual calibration triaging toward automation via a modular 4-tier intelligence stack:

    [ Tier 1: Real TLE Data Ingestion ] 
         └── Parses authentic orbital tracking catalogs (GPS/Galileo navigation datasets)
    [ Tier 2: Spatial Feature Engineering ]
         └── Computes 3D Keplerian vectors, geometric Slant Ranges, and Doppler FOA shifts
    [ Tier 3: PyTorch Deep Learning Engine ]
         └── Neural Autoencoder scans stream -> Flags anomalous structural shifts (MSE Thresholding)
    [ Tier 4: OpenCV Real-Time Dashboard & LangChain Agent ]
         └── Renders live vector trails -> Triggers automated human-readable root-cause analyses
    

1.  **Spatial Data Processor (`signal_processor.py`)**: Reads raw ASCII TLE satellite logs, extracts inclination and mean motion parameters, maps 3D orbital paths, and calculates true geometric propagation delays (microsecond residuals) relative to a ground station ECEF frame.
2.  **Unsupervised Anomaly Detector (`ml_detector.py`)**: A PyTorch-based neural autoencoder designed to model nominal data baselines. Significant reconstruction variances indicate physical tracking or environmental distortions.
3.  **Real-Time Tracking Dashboard (`main.py`)**: Driven entirely by OpenCV, this module renders an active radar tracking workspace frame-by-frame, maps dynamic vector coordinate trails, and flashes visual warning alarms when the ML tier registers a tracking fault.
4.  **GenAI Subject Matter Expert (`genai_agent.py`)**: Built via LangChain Expression Language (LCEL). It converts downstream raw mathematical model alerts into human-readable, executive engineering reports.

* * *

### 🛠️ Tech Stack & Prerequisites

*   **Language**: Python 3.10+
*   **Deep Learning**: PyTorch
*   **Computer Vision**: OpenCV (opencv-python)
*   **AI Orchestration**: LangChain Core & Community
*   **Data Computation**: NumPy

* * *

### 🚀 Getting Started

### 1\. Repository Setup & Directory Structure

Clone the repository and verify your local workspace matches the expected modular configuration:

text

    meolut-ai-pipeline/
    ├── data/
    │   └── tle_catalog.txt      # Authentic satellite tracking log blocks
    ├── src/
    │   ├── __init__.py
    │   ├── main.py              # Live OpenCV rendering loop and orchestration
    │   ├── signal_processor.py  # TLE processing and spatial math engine
    │   ├── ml_detector.py       # PyTorch autoencoder model
    │   └── genai_agent.py       # LangChain GenAI reasoning agent
    ├── .gitignore
    ├── README.md
    └── requirements.txt
    

Use code with caution.

### 2\. Environment Activation & Dependencies

Run the following commands in your terminal to initialize your isolated Python environment and install core tracking assets:

bash

    # Initialize clean virtual environment
    python -m venv venv
    
    # Activate environment
    # On macOS/Linux:
    source venv/bin/activate
    # On Windows:
    venv\Scripts\activate
    
    # Install locked dependencies
    pip install -r requirements.txt
    

Use code with caution.

### 3\. Pipeline Execution

Trigger the full end-to-end simulation, processing, and diagnostic workflow via the orchestration engine:

bash

    python src/main.py
    

Use code with caution.

* * *

### 📈 Dashboard Behavior & Analytics

Upon execution, an active tracking window titled **"MEOLUT Real-Time Tracking & Calibration Space"** initializes:

*   **Nominal Tracking Phases**: The satellite draws a smooth, continuous green curve matching Keplerian mechanics across the coordinate grid rings.
*   **Anomalous Tracking Phases**: In the final 15% of the data stream, an ionospheric distortion anomaly shifts the residual vectors. The green tracking trail breaks into a volatile zigzag pattern, and the pipeline flashes a bright red target ring overlayed with a `CRITICAL ANOMALY: TELEMETRY DISTORTION DETECTED` warning string.

### Sample Terminal Execution Output:

text

    [1/4] Loading Real Satellite Tracking Logs (TLE Catalog)...
    -> Telemetry stream synthesized. Total tracking frames: 150
    
    [2/4] Initializing Live PyTorch Anomaly Evaluation...
    -> PyTorch processed spatial tracking fields and flagged 22 anomalies.
    
    [3/4] Launching OpenCV Satellite Tracking Dashboard (Press 'q' to Exit)...
    -> Selected Telemetry Incident Frame: Index 135 (Reconstruction Variance: 42.1804)
    
    [4/4] Activating LangChain Diagnostic Layer on Peak Anomaly Frame...
    
    Generated Executive Root-Cause Assessment Report:
    --- SYSTEM RECONCILIATION & ANALYSIS REPORT ---
    CRITICALITY: HIGH
    DIAGNOSIS: Ground station network telemetry reveals a coordinated TOA/FOA residual spike.
    ROOT CAUSE: Detected Reference Beacon polarization shift from LHCP to Linear state.
    IMPACT: The 10 MHz master frequency standard is stable, but antenna decode alignment is failing 
            causing processing channel pipeline overflow risks at the MEOLUT ground cluster.
    RECOMMENDED ACTION: Force calibration channel recycling and dispatch field technician to audit 
                       the polarization feed horn on the local tracking array.
    

Use code with caution.

* * *

### 💡 Industrial Applications & Extension

This system is engineered for simple horizontal scaling across high-availability mission infrastructures. Key technical extension vectors include:

*   **Geospatial AI Integration**: Hooking real-time satellite orbital updates directly into downstream PyTorch spatial tensors.
*   **RAG Adaptability**: Expanding the LangChain module to query localized vector databases loaded with flight manuals, regulatory search-and-rescue policies, and antenna hardware schematics.
*   **Production Fine-Tuning**: Swapping the analytical core for live OpenSearch/Kafka data streams in live telemetry data centers.