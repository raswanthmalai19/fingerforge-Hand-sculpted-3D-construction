# FingerForge Hand sculpted 3D construction

> Build 3D voxel structures in augmented reality using intuitive hand gestures.

An innovative augmented reality voxel construction system powered by hand gesture recognition via MediaPipe. Control a 3D voxel world with natural hand movements detected from your webcam.

## ✨ Features

- **🤚 Intuitive Hand Gesture Controls:**
  - **Pinch + Drag:** Place voxels in a line
  - **Palm Push:** Delete voxels
  - **Peace Sign:** Open color palette and select colors
  - **All Fingers Pinch In:** Zoom out
  - **All Fingers Pinch Out:** Zoom in
  - **Thumbs Up + Tilt:** Rotate view

- **🎨 3D Voxel Building:** Create intricate structures in 3D space with proper perspective rendering
- **🌈 Dynamic Color Palette:** Multiple colors to express your creativity
- **📹 Real-time AR:** Live camera feed with seamless voxel overlay

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Webcam/laptop camera
- ~2GB free disk space

### Installation

1. Clone the repository:
```bash
git clone https://github.com/raswanthmalai19/fingerforge-Hand-sculpted-3D-construction.git
cd fingerforge-Hand-sculpted-3D-construction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python main.py
```

## 📖 Usage

1. **Launch:** Start the application with `python main.py`
2. **Show Your Hand:** Position your hand in front of the webcam
3. **Make Gestures:** Use hand gestures to interact with voxels
4. **Keyboard Shortcuts:**
   - Press `Q` to quit
   - Press `C` to clear all voxels
   - Press `R` to reset camera view

## 📋 Requirements

- Python 3.8+
- Webcam
- For complete dependencies, see [requirements.txt](requirements.txt)

## 📁 Project Structure

```
fingerforge/
├── main.py                 # Application entry point
├── camera.py              # Camera capture and processing
├── hand_tracker.py        # Hand detection & gesture recognition
├── voxel_engine.py        # 3D voxel system logic
├── renderer.py            # OpenCV rendering engine
├── ui_manager.py          # UI components & controls
├── config.py              # Configuration constants
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🛠️ Tech Stack

- **Hand Detection:** MediaPipe
- **Computer Vision:** OpenCV
- **3D Rendering:** NumPy + OpenCV
- **Language:** Python 3.8+

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues and pull requests.

## 📝 License

This project is open source and available under the MIT License.

## 💡 Future Enhancements

- [ ] Save/load voxel structures
- [ ] Multi-hand support
- [ ] Advanced gesture templates
- [ ] 3D export capabilities
- [ ] Real-time collaboration mode
├── main.py              # Main application entry point
├── hand_tracker.py      # Hand tracking and gesture recognition
├── voxel_engine.py      # Voxel management
├── renderer.py          # 3D rendering engine
├── ui_manager.py        # UI and color palette
├── camera.py            # Camera management
├── config.py            # Configuration constants
└── requirements.txt     # Dependencies
```

