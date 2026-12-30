# Results

Result workbooks from the clean re-run of the pipeline on the released tables (`used-datasets/ksem2026/01_data`).

| Folder | Content |
|---|---|
| `main/` | Main configuration. `Final_Fusion_Summary_Top30.xlsx` ranks the candidate fusion models; the row `LR_Stacking_Top8` is the configuration reported as "Ours". `Fusion_Result_<learner>.xlsx` are the corresponding per-learner fusion tables. |
| `baselines/single_XGBoost/`, `baselines/single_ExtraTrees/` | Single-learner baselines. |
| `baselines/hard_vote/` | Voting fusion baseline (`Fusion_Result_Voting.xlsx`). |
| `baselines/f1_stack/` | F1-oriented stacking baseline (`HGB_Stacking_Top5`). |
| `baselines/lstm_best_model.pth` | Weights of the LSTM + focal-loss baseline. |
| `ablation/w_o_LAcc/`, `ablation/w_o_LS/`, `ablation/w_o_RPI/` | Ablation runs without the LAcc, LS and RPI features. |
| `shap/SHAP_Analysis_base_learners.xlsx` | SHAP values of the base learners. |
| `base_model_params/` | Top-50 hyperparameter tables of the HGB, LightGBM and XGBoost base learners. |

Every `Final_Fusion_Summary_Top30.xlsx` and `Fusion_Result_*.xlsx` holds one row per candidate model:
`Model`, `Optimization_Target`, `Weighted_Score`, `G_Mean`, `ACC`, `AUC`, `F1`, `Precision`, `Recall (Fail Capture)`,
`Specificity (Pass Correct)`, `Balanced_ACC`, `FPR`, `FNR`, `TP`, `FP`, `TN`, `FN`, `Threshold`, the top features and
the model hyperparameters.