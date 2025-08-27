import customtkinter as ctk
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

class LinearRegressionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Linear Regression Tool")
        self.root.geometry("1000x700")
        
        self.file_path = ""
        self.df = None
        self.X = None
        self.y = None
        self.regressor = None
        self.y_pred = None
        
        self.setup_ui()
    
    def setup_ui(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        
        file_frame = ctk.CTkFrame(self.root)
        file_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        
        ctk.CTkLabel(file_frame, text="Select CSV File:").pack(side="left", padx=5)
        self.file_entry = ctk.CTkEntry(file_frame, width=400)
        self.file_entry.pack(side="left", padx=5, expand=True, fill="x")
        
        browse_btn = ctk.CTkButton(file_frame, text="Browse", command=self.browse_file)
        browse_btn.pack(side="left", padx=5)
        
        # Process button
        process_btn = ctk.CTkButton(file_frame, text="Run Linear Regression", command=self.run_regression)
        process_btn.pack(side="right", padx=5)
        
        # Plot frame
        self.plot_frame = ctk.CTkFrame(self.root)
        self.plot_frame.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        self.plot_frame.grid_columnconfigure(0, weight=1)
        self.plot_frame.grid_rowconfigure(0, weight=1)
        
        # Placeholder for plot
        self.plot_placeholder = ctk.CTkLabel(self.plot_frame, text="Plot will appear here after processing")
        self.plot_placeholder.grid(row=0, column=0, sticky="nsew")
        
        # Results frame
        results_frame = ctk.CTkFrame(self.root)
        results_frame.grid(row=2, column=0, padx=10, pady=10, sticky="ew")
        
        self.results_label = ctk.CTkLabel(results_frame, text="Results will appear here", height=50)
        self.results_label.pack(fill="both", expand=True)
    
    def browse_file(self):
        self.file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        self.file_entry.delete(0, "end")
        self.file_entry.insert(0, self.file_path)
        
        if self.file_path:
            try:
                self.df = pd.read_csv(self.file_path)
                self.X = self.df.iloc[:, :-1].values
                self.y = self.df.iloc[:, -1].values
                self.results_label.configure(text=f"File loaded successfully with {len(self.df)} rows")
            except Exception as e:
                self.results_label.configure(text=f"Failed to load file: {str(e)}")
    
    def run_regression(self):
        if self.df is None:
            self.results_label.configure(text="Please load a CSV file first")
            return
            
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=0.2, random_state=0
            )
            
            self.regressor = LinearRegression()
            self.regressor.fit(X_train, y_train)
            
            self.y_pred = self.regressor.predict(X_test)
            
            self.display_results(X_train, y_train)
            
            self.results_label.configure(
                text=f"Regression complete. R-squared: {self.regressor.score(X_test, y_test):.2f}"
            )
            
        except Exception as e:
            self.results_label.configure(text=f"Regression failed: {str(e)}")
    
    def display_results(self, X_train, y_train):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ax.scatter(X_train, y_train, color='red')
        
        ax.plot(X_train, self.regressor.predict(X_train), color='blue')
        
        ax.set_title('Training Set Regression')
        ax.set_xlabel(self.df.columns[0])
        ax.set_ylabel(self.df.columns[-1])
        
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

if __name__ == "__main__":
    ctk.set_appearance_mode("System")  
    ctk.set_default_color_theme("blue")  
    
    root = ctk.CTk()
    app = LinearRegressionApp(root)
    root.mainloop()