"""Desktop form for local use. No server, network connection, or training required."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from offline_predict import load_model, read_responses


class OfflineApp:
    def __init__(self, root):
        self.root = root
        self.classifier = None
        self.values = {}
        self.last_prediction = None
        self.features = [f"Q{i}" for i in range(1, 55)]
        root.title("Divorce status classifier - Offline")
        root.geometry("930x720")
        root.minsize(850, 650)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f7fa")
        style.configure("TLabel", background="#f4f7fa", font=("Segoe UI", 10))
        style.configure("TButton", padding=8, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#16394c")
        style.configure("Result.TLabel", font=("Segoe UI", 15, "bold"), foreground="#075e63")

        outer = ttk.Frame(root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Divorce status classifier", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Classify questionnaire responses with your saved model.").pack(anchor="w", pady=(4, 12))

        bar = ttk.Frame(outer)
        bar.pack(fill="x")
        ttk.Button(bar, text="1. Open saved model", command=self.choose_model).pack(side="left")
        ttk.Button(bar, text="Load one response from CSV", command=self.load_one).pack(side="left", padx=8)
        ttk.Button(bar, text="Predict CSV batch", command=self.predict_csv).pack(side="left")

        self.status = tk.StringVar(value="Choose your exported divorce_model.joblib to begin.")
        ttk.Label(outer, textvariable=self.status, wraplength=850).pack(anchor="w", pady=12)
        ttk.Label(outer, text="2. Enter all 54 responses using the same 0-4 coding as your training file.",
                  wraplength=850).pack(anchor="w", pady=(0, 8))

        form = ttk.Frame(outer)
        form.pack(fill="x")
        for i, name in enumerate(self.features):
            group = ttk.Frame(form, padding=(6, 5))
            group.grid(row=i // 6, column=i % 6, sticky="w")
            ttk.Label(group, text=name, width=4).pack(side="left")
            value = tk.StringVar(value="")
            ttk.Combobox(group, textvariable=value, values=["", "0", "1", "2", "3", "4"],
                         width=4, state="readonly").pack(side="left")
            value.trace_add("write", self.clear_result)
            self.values[name] = value

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=14)
        ttk.Button(actions, text="3. Predict", command=self.predict_one).pack(side="left")
        ttk.Button(actions, text="Save result", command=self.save_one).pack(side="left", padx=8)
        ttk.Button(actions, text="Clear responses", command=self.reset).pack(side="left")

        self.result = tk.StringVar(value="Complete the responses, then choose Predict.")
        ttk.Label(outer, textvariable=self.result, style="Result.TLabel", wraplength=850).pack(anchor="w", pady=8)
        ttk.Label(outer, text="Output: dataset class 0 (Married) or 1 (Divorced).",
                  wraplength=850).pack(anchor="w", pady=4)
        ttk.Label(outer, text="Responses and predictions stay on this computer.").pack(anchor="w", pady=4)
        root.after(0, self.open_bundled_model)

    def open_bundled_model(self):
        path = Path(__file__).resolve().parent / "divorce_model.joblib"
        try:
            self.classifier = load_model(path)
            self.status.set(f"Ready: {self.classifier.name} | Your model loaded automatically.")
        except Exception as exc:
            self.status.set("Run setup.bat first, then open run.bat.")
            messagebox.showerror("Model could not be loaded", str(exc))

    def clear_result(self, *_):
        self.last_prediction = None
        if hasattr(self, "result"):
            self.result.set("Responses changed. Choose Predict to update the result.")

    def require_model(self):
        if self.classifier is None:
            raise ValueError("Open your saved model first.")

    def choose_model(self):
        path = filedialog.askopenfilename(title="Open your exported model",
                                          filetypes=[("Saved model", "*.joblib")])
        if not path:
            return
        try:
            classifier = load_model(path)
        except Exception as exc:
            messagebox.showerror("Model could not be loaded", str(exc))
            return
        self.classifier = classifier
        self.clear_result()
        self.status.set(f"Loaded: {Path(path).name} | {classifier.name}")

    def load_one(self):
        try:
            self.require_model()
            path = filedialog.askopenfilename(filetypes=[("CSV responses", "*.csv")])
            if not path:
                return
            records = read_responses(path)
            if len(records) != 1:
                raise ValueError("For this form choose a CSV with exactly one row. Use Predict CSV batch for multiple rows.")
            row = self.classifier.validated_inputs(records).iloc[0]
            for name, variable in self.values.items():
                variable.set(str(int(row[name])))
        except Exception as exc:
            messagebox.showerror("Responses could not be loaded", str(exc))

    def predict_one(self):
        try:
            self.require_model()
            record = pd.DataFrame([{name: value.get() for name, value in self.values.items()}])
            self.last_prediction = self.classifier.predict(record)
            result = self.last_prediction.iloc[0]
            self.result.set(f"Predicted class: {result['predicted_label']} ({int(result['predicted_class'])})")
        except Exception as exc:
            self.last_prediction = None
            self.result.set("Check your model and complete all 54 responses.")
            messagebox.showerror("Prediction could not be completed", str(exc))

    def save_one(self):
        if self.last_prediction is None:
            messagebox.showinfo("Predict first", "Generate a prediction before saving.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="prediction.csv")
        if path:
            try:
                self.last_prediction.to_csv(path, index=False)
            except Exception as exc:
                messagebox.showerror("Save failed", str(exc))

    def predict_csv(self):
        try:
            self.require_model()
            source = filedialog.askopenfilename(title="Choose response CSV",
                                                filetypes=[("CSV responses", "*.csv")])
            if not source:
                return
            results = self.classifier.predict(read_responses(source))
            destination = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="predictions.csv")
            if destination:
                results.to_csv(destination, index=False)
                messagebox.showinfo("Completed", f"Saved predictions for {len(results)} records.")
        except Exception as exc:
            messagebox.showerror("CSV prediction failed", str(exc))

    def reset(self):
        for variable in self.values.values():
            variable.set("")
        self.result.set("Complete the responses, then choose Predict.")


if __name__ == "__main__":
    app_root = tk.Tk()
    OfflineApp(app_root)
    app_root.mainloop()
