import tkinter as tk

from app.ui.app import ObjectDetectorApp

if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectorApp(root)
    root.mainloop()
