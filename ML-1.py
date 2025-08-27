import customtkinter as ctk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

class DataPreprocessingApp:
    def open_script(self):
            try:
                import os
                os.system('python ML.py')  
                self.status_bar.configure(text="Opened 1.py successfully")
            except Exception as e:
                messagebox.showerror("Error", f"Could not open script: {str(e)}")
                self.status_bar.configure(text="Error opening script")
    def __init__(self, root):
        self.root = root
        self.root.title("Data Preprocessing Tool")
        self.root.geometry("900x650")
        

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("dark-blue")
        
        self.file_path = ""
        self.df = None
        self.processed_df = None
        self.dependent_var = ctk.StringVar()
        self.independent_vars = []
        
        self.setup_ui()
    
    def setup_ui(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(2, weight=1)
        
        header_frame = ctk.CTkFrame(self.root, corner_radius=0, fg_color="#1A5387")
        header_frame.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        
        ctk.CTkLabel(
            header_frame, 
            text="DATA PREPROCESSING TOOL", 
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=12)
        
        file_frame = ctk.CTkFrame(self.root, border_width=1, corner_radius=6)
        file_frame.grid(row=1, column=0, padx=15, pady=(15, 10), sticky="ew")
        
        ctk.CTkLabel(file_frame, text="Select CSV File:").pack(side="left", padx=(10,5), pady=10)
        self.file_entry = ctk.CTkEntry(file_frame, width=400, corner_radius=4)
        self.file_entry.pack(side="left", padx=5, pady=10, expand=True, fill="x")
        
        browse_btn = ctk.CTkButton(
            file_frame, 
            text="Browse", 
            command=self.browse_file,
            width=90,
            corner_radius=4,
            fg_color="#2CC985",
            hover_color="#207A4B")
        browse_btn.pack(side="left", padx=(0,10), pady=10)
        
        var_frame = ctk.CTkFrame(self.root, border_width=1, corner_radius=6)
        var_frame.grid(row=2, column=0, padx=15, pady=10, sticky="ew")
        
        dep_frame = ctk.CTkFrame(var_frame, fg_color="transparent")
        dep_frame.pack(fill="x", padx=10, pady=(10,5))
        
        ctk.CTkLabel(
            dep_frame, 
            text="Dependent Variable:",
            font=ctk.CTkFont(weight="bold")
        ).pack(side="left", padx=5)
        
        self.dependent_dropdown = ctk.CTkComboBox(
            dep_frame, 
            variable=self.dependent_var, 
            state="disabled",
            dropdown_fg_color="#2A2D2E",
            button_color="#3B8ED0",
            width=200,
            corner_radius=4)
        self.dependent_dropdown.pack(side="left", padx=5, fill="x", expand=True)
        
        ind_frame = ctk.CTkFrame(var_frame, fg_color="transparent")
        ind_frame.pack(fill="both", expand=True, padx=10, pady=(5,10))
        
        ctk.CTkLabel(
            ind_frame, 
            text="Independent Variables:",
            font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", padx=5, pady=(0,5))
        
        self.independent_listbox = ctk.CTkScrollableFrame(
            ind_frame, 
            width=300, 
            height=100,
            fg_color="transparent",
            border_width=1,
            corner_radius=4)
        self.independent_listbox.pack(fill="both", expand=True, padx=5, pady=(0,5))
        open_script_btn = ctk.CTkButton(
            self.root,
            text="Scale X:Y",
            command=self.open_script,
            width=120,
            height=36,
            corner_radius=4,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#6A5ACD",  
            hover_color="#483D8B"
        )
        open_script_btn.grid(row=3, column=0, padx=15, pady=(0, 10), sticky="w")  
        process_btn = ctk.CTkButton(
            self.root,
            text="Process Data",
            command=self.process_data,
            width=120,
            height=36,
            corner_radius=4,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#3B8ED0",
            hover_color="#36719F")
        
        process_btn.grid(row=3, column=0, padx=15, pady=(0, 10), sticky="e")
        
        results_frame = ctk.CTkFrame(self.root, border_width=1, corner_radius=6)
        results_frame.grid(row=4, column=0, padx=15, pady=(0,15), sticky="nsew")
        results_frame.grid_columnconfigure(0, weight=1)
        results_frame.grid_rowconfigure(0, weight=1)
        
        self.results_text = ctk.CTkTextbox(
            results_frame, 
            wrap="none",
            font=ctk.CTkFont(family="Consolas", size=12))
        self.results_text.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        scroll_y = ctk.CTkScrollbar(
            results_frame, 
            command=self.results_text.yview,
            fg_color="transparent",
            button_color="#3B8ED0")
        scroll_y.grid(row=0, column=1, sticky="ns")
        
        scroll_x = ctk.CTkScrollbar(
            results_frame, 
            orientation="horizontal",
            command=self.results_text.xview,
            fg_color="transparent",
            button_color="#3B8ED0")
        scroll_x.grid(row=1, column=0, sticky="ew")
        
        self.results_text.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        
        export_btn = ctk.CTkButton(
            self.root,
            text="Export Processed Data",
            command=self.export_data,
            width=150,
            height=36,
            corner_radius=4,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#2CC985",
            hover_color="#207A4B")
        export_btn.grid(row=5, column=0, padx=15, pady=(0,15), sticky="e")
        
        self.status_bar = ctk.CTkLabel(
            self.root, 
            text="Ready", 
            anchor="w",
            font=ctk.CTkFont(size=10),
            height=24,
            corner_radius=0,
            fg_color="#2A2D2E")
        self.status_bar.grid(row=6, column=0, sticky="ew", padx=0, pady=0)

    def browse_file(self):
        self.file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        self.file_entry.delete(0, "end")
        self.file_entry.insert(0, self.file_path)
        
        if self.file_path:
            try:
                self.df = pd.read_csv(self.file_path)
                self.update_variable_selection()
                self.status_bar.configure(text=f"Loaded: {self.file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file: {str(e)}")
                self.status_bar.configure(text="Error loading file")
    
    def update_variable_selection(self):
        if self.df is not None:
            columns = self.df.columns.tolist()
            
            self.dependent_dropdown.configure(values=columns, state="normal")
            if len(columns) > 0:
                self.dependent_var.set(columns[-1])  
                
            for widget in self.independent_listbox.winfo_children():
                widget.destroy()
            
            self.independent_vars = []
            for col in columns:
                var = ctk.StringVar(value="1" if col != self.dependent_var.get() else "0")
                chk = ctk.CTkCheckBox(
                    self.independent_listbox, 
                    text=col, 
                    variable=var, 
                    onvalue="1", 
                    offvalue="0",
                    command=lambda v=var, c=col: self.toggle_variable(v, c))
                chk.pack(side="left", padx=5, pady=2)
                self.independent_vars.append((col, var))
                
                if col == self.dependent_var.get():
                    chk.configure(state="disabled")
    
    def toggle_variable(self, var, col):
        if col == self.dependent_var.get():
            var.set("0")
    
    def process_data(self):
        if self.df is None:
            messagebox.showwarning("Warning", "Please load a CSV file first")
            return
            
        try:
            dependent_col = self.dependent_var.get()
            independent_cols = [col for col, var in self.independent_vars if var.get() == "1"]
            
            if not independent_cols:
                messagebox.showwarning("Warning", "Please select at least one independent variable")
                return
                
            X = self.df[independent_cols].values
            Y = self.df[dependent_col].values
            
            imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
            X_imputed = imputer.fit_transform(X)
            
            self.processed_df = pd.DataFrame(X_imputed, columns=independent_cols)
            self.processed_df[dependent_col] = Y
            
            self.display_results()
            self.status_bar.configure(text="Data processed successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Processing failed: {str(e)}")
            self.status_bar.configure(text="Error processing data")
    
    def display_results(self):
        if self.processed_df is not None:
            df_string = self.processed_df.to_string(index=False)
            self.results_text.delete("1.0", "end")
            self.results_text.insert("1.0", df_string)
            
            missing_values = self.df.isnull().sum()
            missing_info = "\n\nMissing values before processing:\n" + missing_values.to_string()
            self.results_text.insert("end", missing_info)
            
            imputed_info = "\n\nMissing values were imputed with the mean of each column."
            self.results_text.insert("end", imputed_info)
    
    def export_data(self):
        if self.processed_df is None:
            messagebox.showwarning("Warning", "No processed data to export")
            return
            
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            title="Save Processed Data"
        )
        
        if save_path:
            try:
                self.processed_df.to_csv(save_path, index=False)
                messagebox.showinfo("Success", "Data exported successfully")
                self.status_bar.configure(text=f"Data exported to: {save_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Export failed: {str(e)}")
                self.status_bar.configure(text="Export failed")

if __name__ == "__main__":
    root = ctk.CTk()
    app = DataPreprocessingApp(root)
    root.mainloop() 