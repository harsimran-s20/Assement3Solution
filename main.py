import os
import warnings
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox
from transformers import pipeline
from PIL import Image

# Suppress HuggingFace & TensorFlow warnings/logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

# Dictionary of available tasks and models
TASKS = {
    "Text Summarization": {
        "sshleifer/distilbart-cnn-12-6": "DistilBART CNN/DailyMail summarization model",
        "facebook/bart-large-cnn": "BART model for summarization"
    },
    "Photo to Story": {
        "nlpconnect/vit-gpt2-image-captioning": "ViT-GPT2 model for image captioning",
        "Salesforce/blip-image-captioning-base": "BLIP base model for image captioning"
    }
}

# GUI Application class
class AIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Toolkit - HIT137 Assignment 3")
        self.root.geometry("700x600")

        # Title
        tk.Label(root, text="AI Toolkit", font=("Arial", 18, "bold")).pack(pady=10)

        # Task selection
        tk.Label(root, text="Select Task:", anchor="w").pack(fill="x", padx=10)
        self.task_var = tk.StringVar(value="Text Summarization")
        self.task_menu = tk.OptionMenu(root, self.task_var, *TASKS.keys(), command=self.update_model_menu)
        self.task_menu.pack(padx=10, pady=5)

        # Model selection
        tk.Label(root, text="Select Model:", anchor="w").pack(fill="x", padx=10)
        self.model_var = tk.StringVar()
        self.model_menu = tk.OptionMenu(root, self.model_var, "")
        self.model_menu.pack(padx=10, pady=5)

        # Input section
        self.input_label = tk.Label(root, text="Input:", anchor="w")
        self.input_label.pack(fill="x", padx=10)
        self.text_input = scrolledtext.ScrolledText(root, height=8, wrap=tk.WORD)
        self.text_input.pack(fill="both", expand=True, padx=10, pady=5)

        # Buttons
        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        tk.Button(button_frame, text="Run", command=self.run_task, bg="#4CAF50", fg="white").pack(side="left", padx=5)
        tk.Button(button_frame, text="Clear", command=self.clear_text).pack(side="left", padx=5)
        tk.Button(button_frame, text="Model Info", command=self.show_model_info).pack(side="left", padx=5)
        tk.Button(button_frame, text="Save Output", command=self.save_output, bg="#2196F3", fg="white").pack(side="left", padx=5)

        # Output section
        tk.Label(root, text="Output:", anchor="w").pack(fill="x", padx=10)
        self.text_output = scrolledtext.ScrolledText(root, height=6, wrap=tk.WORD)
        self.text_output.pack(fill="both", expand=True, padx=10, pady=5)

        # Status bar
        self.status_label = tk.Label(root, text="Ready", relief="sunken", anchor="w")
        self.status_label.pack(fill="x", padx=10, pady=5)

        # For image input in photo-to-story
        self.image_path = None

        # Initialize with default task + model
        self.update_model_menu("Text Summarization")

    def update_model_menu(self, task):
        """Update model dropdown when task changes."""
        menu = self.model_menu["menu"]
        menu.delete(0, "end")
        for model in TASKS[task]:
            menu.add_command(label=model, command=lambda m=model: self.model_var.set(m))
        # set default model
        first_model = list(TASKS[task].keys())[0]
        self.model_var.set(first_model)

        # Update input label depending on task
        if task == "Text Summarization":
            self.input_label.config(text="Enter text to summarize:")
            self.text_input.config(state="normal")
            self.text_input.delete("1.0", tk.END)
        elif task == "Photo to Story":
            self.input_label.config(text="Upload an image to generate a story:")
            self.text_input.config(state="normal")
            self.text_input.delete("1.0", tk.END)
            self.text_input.insert("1.0", "Click 'Run' and select an image file")
            self.text_input.config(state="disabled")

    def run_task(self):
        task = self.task_var.get()
        model_name = self.model_var.get()

        try:
            self.status_label.config(text="Processing...")
            self.root.update()

            if task == "Text Summarization":
                input_text = self.text_input.get("1.0", tk.END).strip()
                if len(input_text.split()) < 10:
                    messagebox.showwarning("Warning", "Please enter at least 10 words")
                    self.status_label.config(text="Ready")
                    return

                summarizer = pipeline("summarization", model=model_name)
                result = summarizer(input_text[:1024], max_length=150, min_length=30, do_sample=False)
                output = result[0]['summary_text']

            elif task == "Photo to Story":
                # Select image file
                self.image_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
                if not self.image_path:
                    self.status_label.config(text="Ready")
                    return

                image = Image.open(self.image_path)
                captioner = pipeline("image-to-text", model=model_name)
                result = captioner(image)
                output = result[0]['generated_text']

            else:
                output = "Task not implemented."

            # Show result
            self.text_output.delete("1.0", tk.END)
            self.text_output.insert("1.0", output)
            self.status_label.config(text="Ready")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to process: {str(e)}")
            self.status_label.config(text="Error")

    def clear_text(self):
        self.text_input.config(state="normal")
        self.text_input.delete("1.0", tk.END)
        self.text_output.delete("1.0", tk.END)
        self.status_label.config(text="Ready")

    def show_model_info(self):
        task = self.task_var.get()
        model_name = self.model_var.get()
        description = TASKS[task][model_name]
        info = f"Task: {task}\nModel: {model_name}\nDescription: {description}"
        messagebox.showinfo("Model Information", info)

    def save_output(self):
        """Save output text to a TXT file."""
        output_text = self.text_output.get("1.0", tk.END).strip()
        if not output_text:
            messagebox.showwarning("Warning", "No output to save")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(output_text)
                messagebox.showinfo("Success", f"Output saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save file: {str(e)}")



if __name__ == "__main__":
    root = tk.Tk()
    app = AIApp(root)
    root.mainloop()
