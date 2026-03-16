# PPE Safety Detection System

A real-time Personal Protective Equipment (PPE) detection and compliance scoring system built with Flask, YOLOv8, and OpenCV.

## Features
- Live webcam video streamed directly in the browser
- Per-person detection and compliance scoring for groups
- Visual + sound alerts when PPE is missing
- Predefined scoring modes: Construction, Electrical, Carpentry
- Custom PPE selection mode
- Auto-logging of all sessions to CSV in `logs/`

## PPE Items Detected
- Hardhat
- Gloves
- Safety Vest
- Mask
- Shoes

## Setup

### 1. Create and activate virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add required files
- Place your trained `ppe.pt` model in the project root
  - If not available, `yolov8n.pt` will be used as fallback
- Place `alert.wav` in the `static/` folder

### 4. Run the app
```bash
python main.py
```

### 5. Open browser
Go to: http://127.0.0.1:5000/

## Project Structure
```
ppe_safety_system/
├── main.py
├── requirements.txt
├── .gitignore
├── README.md
├── ppe.pt              ← your trained model
├── static/
│   └── alert.wav       ← alert sound
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── select_mode.html
│   ├── category_selection.html
│   ├── custom_selection.html
│   ├── detection.html
│   ├── results.html
│   └── quit.html
└── logs/               ← auto-created, stores CSV results
```

## Notes
- Python 3.10 or 3.11 recommended (3.13 may have compatibility issues)
- Ensure your webcam is connected before starting detection
- Results are auto-saved to `logs/` as CSV files after each session
