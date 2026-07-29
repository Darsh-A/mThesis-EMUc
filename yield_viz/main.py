"""Launch the Yield Visualizer GUI.

Usage:
    python -m yield_viz
    python yield_viz/main.py
"""

from yield_viz.app import YieldVizApp


def main():
    app = YieldVizApp()
    app.mainloop()


if __name__ == "__main__":
    main()
