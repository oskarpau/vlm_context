import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageTk, ImageGrab

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
JSON_PATH = DATASET_DIR / "images_questions.json"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def _load_existing_records() -> list[dict]:
    if not JSON_PATH.exists():
        return []
    try:
        with JSON_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _next_image_id() -> int:
    existing_ids = []
    for file_path in IMAGES_DIR.iterdir():
        if file_path.is_file():
            stem = file_path.stem
            if stem.isdigit():
                existing_ids.append(int(stem))
    return (max(existing_ids) + 1) if existing_ids else 0


def _preferred_extension(image: Image.Image) -> str:
    fmt = (image.format or "png").lower()
    if fmt in {"jpeg", "jpg"}:
        return ".jpg"
    if fmt == "png":
        return ".png"
    if fmt == "gif":
        return ".gif"
    if fmt == "bmp":
        return ".bmp"
    return ".png"


def _format_from_extension(ext: str) -> str:
    mapping = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".gif": "GIF",
        ".bmp": "BMP",
    }
    return mapping.get(ext.lower(), "PNG")

class ImagePasterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Paster Dataset Tool")
        self.root.geometry("500x620")
        self.root.configure(bg="#f4f4f4")

        # Labels & entries
        tk.Label(root, text="Primary Object:", bg="#f4f4f4", font=("Arial", 12)).pack(pady=(20, 0))
        self.primary_entry = tk.Entry(root, width=40)
        self.primary_entry.pack(pady=5)

        tk.Label(root, text="Secondary Object:", bg="#f4f4f4", font=("Arial", 12)).pack(pady=(20, 0))
        self.secondary_entry = tk.Entry(root, width=40)
        self.secondary_entry.pack(pady=5)

        tk.Label(root, text="Paste Image (Ctrl+V):", bg="#f4f4f4", font=("Arial", 12)).pack(pady=(20, 5))

        # Canvas for image preview
        self.canvas = tk.Canvas(root, width=400, height=300, bg="white", relief="solid", bd=1)
        self.canvas.pack(pady=10)

        # Button to save
        self.save_button = tk.Button(root, text="Save Image", command=self.save_image, state=tk.DISABLED)
        self.save_button.pack(pady=10)

        # Bind Ctrl+V
        self.root.bind("<Control-v>", self.paste_image)

        self.image = None
        self.tk_image = None
        self.current_image_id = None
        self.current_ext = ".png"
        self.save_format = "PNG"

    def paste_image(self, event=None):
        try:
            clip = ImageGrab.grabclipboard()
            image = None
            ext = ".png"
            save_format = "PNG"

            if isinstance(clip, Image.Image):
                image = clip.copy()
                ext = _preferred_extension(clip)
                save_format = _format_from_extension(ext)
            elif isinstance(clip, (list, tuple)):
                for item in clip:
                    path = Path(item)
                    if path.exists() and path.is_file():
                        with Image.open(path) as opened:
                            image = opened.copy()
                            ext = path.suffix.lower() or _preferred_extension(opened)
                            save_format = _format_from_extension(ext)
                        break

            if image is None:
                messagebox.showerror("Error", "No image found in clipboard.")
                return

            preview = image.copy()
            preview.thumbnail((400, 300))
            self.tk_image = ImageTk.PhotoImage(preview)
            self.canvas.delete("all")
            self.canvas.create_image(200, 150, image=self.tk_image)

            self.image = image
            self.current_ext = ext if ext.startswith(".") else f".{ext.lstrip('.')}"
            self.save_format = save_format
            self.save_button.config(state=tk.NORMAL)
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to paste image: {exc}")

    def save_image(self):
        if self.image is None:
            messagebox.showwarning("Warning", "No image to save.")
            return

        primary = self.primary_entry.get().strip()
        secondary = self.secondary_entry.get().strip()

        next_id = _next_image_id()
        ext = self.current_ext if self.current_ext else _preferred_extension(self.image)
        filename = f"{next_id:04d}{ext}"
        file_path = IMAGES_DIR / filename

        image_to_save = self.image
        if self.save_format == "JPEG" and image_to_save.mode not in ("RGB", "L"):
            image_to_save = image_to_save.convert("RGB")

        image_to_save.save(file_path, format=self.save_format)
        self.current_image_id = next_id

        records = _load_existing_records()
        records.append(
            {
                "image_filename": filename,
                "primary_object": primary,
                "secondary_object": secondary,
            }
        )
        with JSON_PATH.open("w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2, ensure_ascii=False)

        messagebox.showinfo(
            "Saved",
            f"Saved image {filename} to {file_path}\nEntry appended to images_questions.json",
        )
        self.save_button.config(state=tk.DISABLED)

# Run app
if __name__ == "__main__":
    root = tk.Tk()
    app = ImagePasterApp(root)
    root.mainloop()
