# CINEMA OS Studio — Windows setup

CINEMA OS Studio is a local browser dashboard for running the current analysis pipeline. It is designed for one-person workflows: upload a clip, choose a preset, run the analysis, review the shot table, and export a JSON report.

## Requirements

- Windows 10/11
- Python 3.11 or 3.12 with the Python Launcher (py)
- Internet connection for the initial package installation
- Several GB of free disk space recommended for the Python environment and optional model cache

## One-click launch

1. Download or clone the repository.
2. Open the cinema-os folder in File Explorer.
3. Double-click run_cinema_os.bat.
4. The launcher creates an isolated .venv-studio environment, installs the vision and Studio packages, and starts the dashboard.
5. Open http://127.0.0.1:8501 if the browser does not open automatically.

Keep the command window open while using the dashboard. Close it with Ctrl+C when finished.

The dashboard binds to 127.0.0.1 only; it is intended for use on the same PC. The video is staged in a temporary local file and deleted after processing. Reports are written under reports/ only when the save option is enabled.

## Review modes

| Mode | Included layers | Use |
| --- | --- | --- |
| Quick scan | Base video analysis and sequence report | Fast technical overview |
| Director review | Quick scan plus camera-motion candidates and lighting/color profiles | Recommended starting point |
| Full AI analysis | Director review plus DETR object detection and temporary tracks | Requires PyTorch |

The Full AI mode needs a PyTorch build compatible with the installed Python and GPU. Use the official PyTorch installation selector at https://pytorch.org/get-started/locally/ and install the optional detection extra from the activated Studio environment.

Command: python -m pip install -e ".[detection]"

For the NVIDIA RTX 3070 Ti, select the CUDA option appropriate for the current PyTorch release. Do not copy an old CUDA command from an unrelated tutorial. If you are unsure, first run Director review; it does not require PyTorch or a model download.

The first Full AI run may download the selected Hugging Face model checkpoint. Subsequent runs can use its local cache. Enable Use cached model only to prevent downloads.

## Troubleshooting

- **Python not found:** Install Python 3.11 or 3.12 and enable the Python Launcher.
- **Browser does not open:** Navigate manually to http://127.0.0.1:8501.
- **Address already in use:** Close the other local Streamlit process or stop the other program using port 8501.
- **Unsupported codec:** Convert a copy to H.264 MP4 or ProRes proxy and try again. Do not overwrite the original.
- **CUDA unavailable:** Choose Auto or CPU, then verify the installed PyTorch/CUDA combination.
- **Large upload:** Streamlit is configured for uploads up to 2 GB; actual memory requirements depend on file size and processing.

This is a local prototype, not a production NLE. It does not edit source footage or make changes to original files.
