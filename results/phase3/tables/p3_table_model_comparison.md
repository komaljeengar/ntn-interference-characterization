| model | best_hyperparameters | accuracy | macro_f1 | acc_low_snr_le_-10 | acc_mid_snr_-8_to_4 | acc_high_snr_ge_6 | train_s | tuning_s | inference_ms_per_frame | inference_incl_features_ms_per_frame | val_macro_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KNN | n_neighbors=7; weights=distance | 0.5582 | 0.553 | 0.2372 | 0.5582 | 0.7994 | 0.008389 | 0.7724 | 0.0209 | 0.2146 | 0.5418 |
| SVM | C=10.0; gamma=scale; kernel=rbf | 0.6895 | 0.6867 | 0.3553 | 0.7285 | 0.9064 | 10.73 | 45.67 | 0.9532 | 1.147 | 0.6908 |
| RF | max_depth=None; min_samples_leaf=1; n_estimators=400 | 0.6996 | 0.6902 | 0.3606 | 0.7544 | 0.9064 | 11.36 | 99.84 | 0.01063 | 0.2044 | 0.6995 |
| XGBoost | max_depth=6; learning_rate=0.05; n_estimators=774 | 0.7091 | 0.7054 | 0.3648 | 0.7621 | 0.9215 | 22.31 | 122.5 | 0.007021 | 0.2008 | 0.7199 |
