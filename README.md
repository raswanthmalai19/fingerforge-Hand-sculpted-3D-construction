# FingerForge

Build with 3D blocks by pinching the air in front of your webcam. The blocks are drawn over the live video, so it looks like you're stacking them in the room.

It uses MediaPipe to find your hands and plain OpenCV and NumPy to draw the blocks. There is no game engine and no 3D library.

## Run it

You need a webcam and Python 3.9 to 3.12. Newer versions of MediaPipe dropped the hand tracking API this uses, so `requirements.txt` keeps it below 0.10.30.

```bash
git clone https://github.com/raswanthmalai19/fingerforge-Hand-sculpted-3D-construction.git
cd fingerforge-Hand-sculpted-3D-construction
pip install -r requirements.txt
python main.py
```

## Hand moves

| Do this | And this happens |
| --- | --- |
| Pinch thumb and index finger, then drag | places a line of blocks |
| Push your open palm at the camera | removes the block under the cursor |
| Hold a peace sign for half a second | opens or closes the colour palette |
| Point at a colour, then thumbs up | picks that colour |
| Point and move your finger | turns the view |
| Show both hands and move one around the other | turns the view too |
| Press `Z`, then pinch all your fingers in or out | zooms out or in |

Keys: `Z` switches between building and zooming, `C` clears everything, `R` resets the view, `Q` quits.

Zoom has its own mode because pinching to zoom looks a lot like pinching to build. A pinch also has to last a tenth of a second before the first block appears, so a passing finger doesn't leave blocks behind.

## Limits

- The grid is 20 × 20 × 20 and holds up to 1,000 blocks.
- There's no saving yet. When you quit, the model is gone.
- The tracking needs decent light and a clear view of your hand.

## The code

| File | What's in it |
| --- | --- |
| `main.py` | the main loop and the build and zoom modes |
| `hand_tracker.py` | hand landmarks and each gesture |
| `voxel_engine.py` | the grid of blocks |
| `renderer.py` | projecting and shading blocks on the video |
| `ui_manager.py` | palette and on screen text |
| `camera.py`, `config.py` | webcam and all the thresholds to tune |

MIT licence.
