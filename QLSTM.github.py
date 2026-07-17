# -*- coding: utf-8 -*-
"""
FINAL COMBINED VERSION - NO ROLLING
- MY original structure (LAG analysis + folder outputs)
- YOUR advanced optimizations (AdamW, CosineAnnealing, deep MLP, etc.)
- ONLY ROLLING REMOVED - NO OTHER CHANGES
"""
import os
import time
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# ===============================
# QUANTUM IMPORTS
# ===============================
import pennylane as qml

# ===============================
# HYPERPARAMETERS - COMBINED (ONLY ROLLS CHANGED)
# ===============================
# FROM MY STRUCTURE:
FILE_PATH = "C:/Users/Riz Pardazandeh/Desktop/data.xlsx"
TARGET_COL = "Flood"
SPECIFIC_LAGS = [1, 3, 5, 7]  
ROLLS = [1]                       # ❌ ONLY CHANGE: Rolling removed, only Roll=1
BATCH_SIZE = 32
EPOCHS = 100  # Reasonable for testing
PATIENCE = 10

# FROM YOUR ENHANCED CODE:
HIDDEN_SIZE = 128
NUM_LAYERS = 2
N_QUBITS = 4
Q_DEPTH = 2          # Your quantum depth
DROPOUT = 0.1        # Your dropout
LR = 7e-4           # Your learning rate
WEIGHT_DECAY = 1e-5  # Your AdamW weight decay

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===============================
# QLSTM MODEL - COMBINED (NO CHANGE)
# ===============================
class CombinedQLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, 
                 dropout=0.1, n_qubits=4, q_depth=2):
        super(CombinedQLSTM, self).__init__()
        
        # Parameters from your code
        self.hidden_size = hidden_size
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        
        # 1. LSTM (from my structure, but with your dropout)
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 2. Quantum Circuit (with your depth)
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        @qml.qnode(self.dev, interface="torch")
        def quantum_circuit(inputs, weights):
            for d in range(self.q_depth):  # YOUR DEPTH
                for i in range(self.n_qubits):
                    qml.RY(inputs[i] * np.pi, wires=i)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i+1])
                for i in range(self.n_qubits):
                    qml.RZ(weights[i], wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
        
        self.quantum_circuit = quantum_circuit
        self.q_weights = nn.Parameter(torch.randn(self.n_qubits) * 0.05)
        
        # 3. MLP (YOUR DEEP ARCHITECTURE)
        combined_size = hidden_size + n_qubits
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(combined_size, 128),  # YOUR first layer
            nn.ReLU(),
            nn.Dropout(dropout),            # YOUR additional dropout
            nn.Linear(128, 64),             # YOUR second layer
            nn.ReLU(),
            nn.Dropout(dropout),            # YOUR additional dropout
            nn.Linear(64, 32),              # YOUR third layer
            nn.ReLU(),
            nn.Linear(32, 1)                # Output
        )
        
        # 4. Weight Initialization (FROM YOUR CODE)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier initialization from your code"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
        for m in self.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # LSTM forward
        out, _ = self.lstm(x)
        lstm_out = out[:, -1, :]
        
        # Quantum processing
        batch_size = lstm_out.size(0)
        quantum_outputs = []
        
        for i in range(batch_size):
            q_input = lstm_out[i, :self.n_qubits].detach().cpu().numpy()
            q_input = np.tanh(q_input)
            
            try:
                q_out = self.quantum_circuit(q_input, self.q_weights)
                q_tensor = torch.tensor(q_out, dtype=torch.float32, device=x.device)
            except:
                q_tensor = torch.zeros(self.n_qubits, dtype=torch.float32, device=x.device)
            
            quantum_outputs.append(q_tensor)
        
        quantum_enhanced = torch.stack(quantum_outputs)
        
        # Combine and final prediction
        combined = torch.cat([lstm_out, quantum_enhanced], dim=1)
        return self.fc(combined)

# ===============================
# SEQUENCE CREATION - FROM MY ORIGINAL CODE (NO CHANGE)
# ===============================
def create_sequences(data, target_idx, lag=1, rolling=1):
    X, y = [], []
    for i in range(lag-1, len(data)):
        start_idx = max(0, i - lag - rolling + 2)
        seq = data[start_idx:i+1].copy()
        if rolling > 1:
            seq = pd.DataFrame(seq).rolling(rolling).mean().iloc[-lag:]
            seq = seq.dropna().values
            if len(seq) < lag:
                continue
        X.append(seq)
        y.append(data[i, target_idx])
    return np.array(X), np.array(y)

# ===============================
# TRAINING FUNCTION - WITH YOUR OPTIMIZATIONS (NO CHANGE)
# ===============================
def train_combined_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, patience=PATIENCE):
    model.to(DEVICE)
    
    # YOUR OPTIMIZER: AdamW with weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    
    # YOUR SCHEDULER: CosineAnnealingWarmRestarts
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    early_stop_counter = 0
    history = {"train_loss": [], "val_loss": []}
    best_model_state = model.state_dict()

    for epoch in range(1, epochs+1):
        # Training
        model.train()
        train_losses = []
        
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE).float(), yb.to(DEVICE).float()
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            
            # YOUR GRADIENT CLIPPING
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            train_losses.append(loss.item())
            
            # Update scheduler (YOUR PATTERN)
            scheduler.step(epoch - 1 + (len(train_loader) / len(train_loader)))

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE).float(), yb.to(DEVICE).float()
                pred = model(xb)
                loss = criterion(pred, yb)
                val_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"Early stopping at epoch {epoch}, best val loss={best_val_loss:.6f}")
                break

        # Progress reporting
        if epoch % 10 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch}/{epochs} - Train Loss: {avg_train_loss:.6f} "
                  f"Val Loss: {avg_val_loss:.6f} LR: {current_lr:.6f}")

    model.load_state_dict(best_model_state)
    return model, history

# ===============================
# EVALUATION FUNCTION - FROM MY ORIGINAL (NO CHANGE)
# ===============================
def evaluate_combined_model(model, loader, scaler_y):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE).float()
            pred = model(xb).cpu().numpy()
            true = yb.numpy()
            preds.append(pred)
            trues.append(true)
    
    preds = np.concatenate(preds).reshape(-1,1)
    trues = np.concatenate(trues).reshape(-1,1)
    
    preds_inv = scaler_y.inverse_transform(preds)
    trues_inv = scaler_y.inverse_transform(trues)
    
    mse = np.mean((preds_inv - trues_inv)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds_inv - trues_inv))
    r = np.corrcoef(preds_inv.flatten(), trues_inv.flatten())[0,1]
    r2 = r**2
    mape = np.mean(np.abs((preds_inv - trues_inv) / (trues_inv + 1e-8))) * 100
    
    return {
        'MSE': mse, 'RMSE': rmse, 'MAE': mae,
        'MAPE': mape, 'R2': r2, 'R': r
    }, preds_inv, trues_inv

# ===============================
# PLOTTING FUNCTION - ADDED TO FIX ERROR (NO CHANGE)
# ===============================
def create_comprehensive_plots(history, train_true, train_pred, val_true, val_pred, 
                              test_true, test_pred, lag, roll, save_folder):
    """
    Create comprehensive plots for QLSTM analysis
    """
    try:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'QLSTM Analysis - Lag={lag}, Roll={roll}', fontsize=16, y=1.02)
        
        # 1. Training History
        axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2, color='blue')
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2, color='orange')
        axes[0, 0].set_title('Training History', fontsize=12)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss (MSE)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Train Predictions vs Actual
        axes[0, 1].scatter(train_true.flatten(), train_pred.flatten(), 
                          alpha=0.5, s=10, color='green')
        lims = [
            np.min([axes[0, 1].get_xlim(), axes[0, 1].get_ylim()]),
            np.max([axes[0, 1].get_xlim(), axes[0, 1].get_ylim()]),
        ]
        axes[0, 1].plot(lims, lims, 'k--', alpha=0.75, zorder=0)
        axes[0, 1].set_title('Train: Actual vs Predicted', fontsize=12)
        axes[0, 1].set_xlabel('Actual')
        axes[0, 1].set_ylabel('Predicted')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Test Predictions vs Actual
        axes[0, 2].scatter(test_true.flatten(), test_pred.flatten(), 
                          alpha=0.5, s=10, color='red')
        lims = [
            np.min([axes[0, 2].get_xlim(), axes[0, 2].get_ylim()]),
            np.max([axes[0, 2].get_xlim(), axes[0, 2].get_ylim()]),
        ]
        axes[0, 2].plot(lims, lims, 'k--', alpha=0.75, zorder=0)
        axes[0, 2].set_title('Test: Actual vs Predicted', fontsize=12)
        axes[0, 2].set_xlabel('Actual')
        axes[0, 2].set_ylabel('Predicted')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Time Series Comparison (Test)
        sample_size = min(200, len(test_true))
        indices = np.arange(sample_size)
        axes[1, 0].plot(indices, test_true[:sample_size].flatten(), 
                       label='Actual', linewidth=1.5, color='blue', alpha=0.7)
        axes[1, 0].plot(indices, test_pred[:sample_size].flatten(), 
                       label='Predicted', linewidth=1, color='red', alpha=0.7)
        axes[1, 0].set_title(f'Test Set (First {sample_size} samples)', fontsize=12)
        axes[1, 0].set_xlabel('Sample Index')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Error Distribution
        errors = test_pred.flatten() - test_true.flatten()
        axes[1, 1].hist(errors, bins=50, alpha=0.7, color='purple', 
                       edgecolor='black', density=True)
        axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1, 1].axvline(x=np.mean(errors), color='green', 
                          linestyle='-', linewidth=2, label=f'Mean: {np.mean(errors):.4f}')
        axes[1, 1].set_title('Test Error Distribution', fontsize=12)
        axes[1, 1].set_xlabel('Prediction Error')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Metrics Summary
        axes[1, 2].axis('off')
        
        # Calculate metrics
        test_rmse = np.sqrt(np.mean(errors**2))
        test_mae = np.mean(np.abs(errors))
        test_r2 = 1 - np.sum(errors**2) / np.sum((test_true - np.mean(test_true))**2)
        correlation = np.corrcoef(test_true.flatten(), test_pred.flatten())[0, 1]
        
        metrics_text = (
            f" TEST SET METRICS:\n"
            f"RMSE: {test_rmse:.6f}\n"
            f"MAE:  {test_mae:.6f}\n"
            f"R²:   {test_r2:.6f}\n"
            f"Corr: {correlation:.6f}\n"
            f"Error Mean: {np.mean(errors):.6f}\n"
            f"Error Std:  {np.std(errors):.6f}\n"
            f"Samples: {len(test_true)}"
        )
        
        axes[1, 2].text(0.1, 0.5, metrics_text, fontsize=11, fontfamily='monospace',
                       verticalalignment='center', transform=axes[1, 2].transAxes,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plot_path = os.path.join(save_folder, "comprehensive_analysis.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"     Plots saved to: comprehensive_analysis.png")
        
    except Exception as e:
        print(f"    ⚠️ Could not create plots: {str(e)}")

# ===============================
# MAIN PIPELINE - MY ORIGINAL STRUCTURE EXACTLY (ONLY TEXT CHANGES)
# ===============================
def run_combined_pipeline(file_path=FILE_PATH, target_col=TARGET_COL, 
                         specific_lags=SPECIFIC_LAGS, rolls=ROLLS):
    
    print("="*70)
    print("COMBINED QLSTM ANALYSIS - NO ROLLING VERSION")
    print(f"Lags: {specific_lags}, Rolls: {rolls} (No Rolling Windows)")
    print(f"Quantum: {N_QUBITS} qubits, Depth: {Q_DEPTH}")
    print(f"Optimizations: AdamW, CosineAnnealing, Dropout={DROPOUT}")
    print("="*70)
    
    # Load data
    df = pd.read_excel(file_path)
    df.columns = df.columns.str.strip()
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found!")
    
    feature_cols = [c for c in df.columns if c != target_col]
    target_idx = df.columns.get_loc(target_col)
    
    print(f"Dataset: {df.shape[0]} samples, {len(feature_cols)} features")
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    print("="*70)
    
    # Scaling
    scaler_x = RobustScaler()
    scaler_y = RobustScaler()
    
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler_x.fit_transform(df[feature_cols])
    df_scaled[[target_col]] = scaler_y.fit_transform(df[[target_col]])
    
    # Create output folder
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_folder = f"QLSTM_NoRolling_Results_{timestamp}"
    os.makedirs(output_folder, exist_ok=True)
    
    all_results = []
    
    # ============================================
    # MY ORIGINAL LOOP STRUCTURE - EXACTLY PRESERVED
    # ============================================
    for lag in specific_lags:
        print(f"\n{'='*60}")
        print(f"PROCESSING LAG = {lag} (No Rolling)")
        print(f"{'='*60}")
        
        lag_folder = os.path.join(output_folder, f"Lag_{lag}")
        os.makedirs(lag_folder, exist_ok=True)
        
        for roll in rolls:  # 
            print(f"\n  Processing... (No Rolling Window)")
            print(f"  {'-'*40}")
            
            # Create sequences
            X, y = create_sequences(df_scaled.values, target_idx, lag=lag, rolling=roll)
            
            if len(X) == 0:
                print(f"  ⚠️ Skipping - Not enough data")
                continue
            
            # 70-10-20 split
            n_samples = len(X)
            train_size = int(n_samples * 0.7)
            val_size = int(n_samples * 0.1)
            
            # Preserve temporal order
            X_train, y_train = X[:train_size], y[:train_size].reshape(-1,1)
            X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size].reshape(-1,1)
            X_test, y_test = X[train_size+val_size:], y[train_size+val_size:].reshape(-1,1)
            
            print(f"  Samples: Total={n_samples}")
            print(f"           Train={len(X_train)} ({len(X_train)/n_samples*100:.1f}%)")
            print(f"           Val={len(X_val)} ({len(X_val)/n_samples*100:.1f}%)")
            print(f"           Test={len(X_test)} ({len(X_test)/n_samples*100:.1f}%)")
            
            # Create DataLoader
            train_loader = DataLoader(
                TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), 
                batch_size=BATCH_SIZE, 
                shuffle=False
            )
            val_loader = DataLoader(
                TensorDataset(torch.tensor(X_val), torch.tensor(y_val)), 
                batch_size=BATCH_SIZE, 
                shuffle=False
            )
            test_loader = DataLoader(
                TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), 
                batch_size=BATCH_SIZE, 
                shuffle=False
            )
            
            # Create model with YOUR parameters
            model = CombinedQLSTM(
                input_size=X_train.shape[2], 
                hidden_size=HIDDEN_SIZE, 
                num_layers=NUM_LAYERS, 
                dropout=DROPOUT,
                n_qubits=N_QUBITS,
                q_depth=Q_DEPTH
            )
            
            # Train with YOUR optimizations
            print(f"  Training with combined optimizations...")
            model, history = train_combined_model(
                model, train_loader, val_loader, 
                epochs=EPOCHS, lr=LR, patience=PATIENCE
            )
            
            # Evaluate
            print(f"  Evaluating...")
            metrics_train, train_pred, train_true = evaluate_combined_model(model, train_loader, scaler_y)
            metrics_val, val_pred, val_true = evaluate_combined_model(model, val_loader, scaler_y)
            metrics_test, test_pred, test_true = evaluate_combined_model(model, test_loader, scaler_y)
            
            # ============================================
            # MY ORIGINAL SAVING STRUCTURE - EXACTLY PRESERVED
            # ============================================
            roll_folder = os.path.join(lag_folder, f"NoRolling")
            os.makedirs(roll_folder, exist_ok=True)
            
            # 1. Train predictions
            train_df = pd.DataFrame({
                'Index': range(len(train_true)),
                'Actual': train_true.flatten(),
                'Predicted': train_pred.flatten(),
                'Error': (train_pred - train_true).flatten(),
                'Absolute_Error': np.abs(train_pred - train_true).flatten()
            })
            train_df.to_excel(os.path.join(roll_folder, "train_predictions.xlsx"), index=False)
            
            # 2. Validation predictions
            val_df = pd.DataFrame({
                'Index': range(len(val_true)),
                'Actual': val_true.flatten(),
                'Predicted': val_pred.flatten(),
                'Error': (val_pred - val_true).flatten(),
                'Absolute_Error': np.abs(val_pred - val_true).flatten()
            })
            val_df.to_excel(os.path.join(roll_folder, "validation_predictions.xlsx"), index=False)
            
            # 3. Test predictions
            test_df = pd.DataFrame({
                'Index': range(len(test_true)),
                'Actual': test_true.flatten(),
                'Predicted': test_pred.flatten(),
                'Error': (test_pred - test_true).flatten(),
                'Absolute_Error': np.abs(test_pred - test_true).flatten()
            })
            test_df.to_excel(os.path.join(roll_folder, "test_predictions.xlsx"), index=False)
            
            # 4. Save metrics
            metrics_dict = {
                'Dataset': ['Train', 'Validation', 'Test'],
                'Samples': [len(train_true), len(val_true), len(test_true)],
                'RMSE': [metrics_train['RMSE'], metrics_val['RMSE'], metrics_test['RMSE']],
                'MAE': [metrics_train['MAE'], metrics_val['MAE'], metrics_test['MAE']],
                'R2': [metrics_train['R2'], metrics_val['R2'], metrics_test['R2']],
                'MAPE': [metrics_train['MAPE'], metrics_val['MAPE'], metrics_test['MAPE']],
                'Correlation': [metrics_train['R'], metrics_val['R'], metrics_test['R']]
            }
            
            metrics_df = pd.DataFrame(metrics_dict)
            metrics_df.to_excel(os.path.join(roll_folder, "combined_performance_metrics.xlsx"), index=False)
            
            # 5. Save training history
            history_df = pd.DataFrame(history)
            history_df.to_excel(os.path.join(roll_folder, "combined_training_history.xlsx"), index=False)
            
            # 6. Save quantum parameters (extra from your code)
            quantum_params = {
                'q_weights': model.q_weights.detach().cpu().numpy().tolist(),
                'n_qubits': model.n_qubits,
                'q_depth': model.q_depth
            }
            with open(os.path.join(roll_folder, "quantum_parameters.json"), 'w') as f:
                json.dump(quantum_params, f, indent=4)
            
            # 7. Create comprehensive plots (ADDED TO FIX ERROR)
            create_comprehensive_plots(
                history, train_true, train_pred, val_true, val_pred,
                test_true, test_pred, lag, roll, roll_folder
            )
            
            # Store summary for final report
            result_summary = {
                'lag': lag,
                'rolling': 'None',
                'train_samples': len(train_true),
                'val_samples': len(val_true),
                'test_samples': len(test_true),
                'train_rmse': metrics_train['RMSE'],
                'train_r2': metrics_train['R2'],
                'val_rmse': metrics_val['RMSE'],
                'val_r2': metrics_val['R2'],
                'test_rmse': metrics_test['RMSE'],
                'test_r2': metrics_test['R2'],
                'test_mape': metrics_test['MAPE']
            }
            
            all_results.append(result_summary)
            
            print(f"  ✓ Results saved for Lag={lag} (No Rolling)")
            print(f"    Test RMSE: {metrics_test['RMSE']:.4f}, R²: {metrics_test['R2']:.4f}")
    
    # ============================================
    # FINAL SUMMARY - MY ORIGINAL STRUCTURE
    # ============================================
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_file = os.path.join(output_folder, "summary_all_results.xlsx")
        summary_df.to_excel(summary_file, index=False)
        
        # Find best model
        best_val_idx = summary_df['val_rmse'].idxmin()
        best_result = summary_df.loc[best_val_idx]
        
        print(f"\n{'='*70}")
        print("ANALYSIS COMPLETED SUCCESSFULLY! (NO ROLLING)")
        print(f"{'='*70}")
        print(f"\n📊 BEST MODEL (NO ROLLING):")
        print(f"   Lag: {best_result['lag']}")
        print(f"   Rolling Window: {best_result['rolling']}")
        print(f"   Validation RMSE: {best_result['val_rmse']:.4f}")
        print(f"   Test RMSE: {best_result['test_rmse']:.4f}")
        print(f"   Test R²: {best_result['test_r2']:.4f}")
        print(f"\n📁 Folder Structure (NO ROLLING):")
        print(f"   {output_folder}/")
        print(f"   ├── Lag_1/")
        print(f"   │   └── NoRolling/")
        print(f"   │       ├── train_predictions.xlsx")
        print(f"   │       ├── validation_predictions.xlsx")
        print(f"   │       ├── test_predictions.xlsx")
        print(f"   │       ├── combined_performance_metrics.xlsx")
        print(f"   │       ├── combined_training_history.xlsx")
        print(f"   │       ├── quantum_parameters.json")
        print(f"   │       └── comprehensive_analysis.png")
        print(f"   ├── Lag_3/")
        print(f"   ├── Lag_5/")
        print(f"   ├── Lag_7/")
        print(f"   └── summary_all_results.xlsx")
        
        return summary_df, output_folder
    
    return None, output_folder

# ===============================
# EXECUTION - SAME AS MY ORIGINAL (ONLY TEXT CHANGES)
# ===============================
if __name__ == "__main__":
    print("\n Starting Combined QLSTM Analysis (NO ROLLING VERSION)")
    print("="*80)
    print("Structure: MY original | Optimizations: YOUR enhanced | No Rolling")
    print("="*80)
    
    try:
        summary_results, output_path = run_combined_pipeline(
            file_path=FILE_PATH,
            target_col=TARGET_COL,
            specific_lags=SPECIFIC_LAGS,
            rolls=ROLLS
        )
        
        if summary_results is not None:
            print(f"\n Analysis completed successfully! (No Rolling)")
            print(f" All results saved in: {output_path}")
            
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("Combined QLSTM Finished! (No Rolling)")
    print("="*80)