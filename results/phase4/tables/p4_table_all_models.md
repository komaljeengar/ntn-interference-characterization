| model | family | accuracy | macro_f1 | acc_low_snr_le_-10 | acc_mid_snr_-8_to_4 | acc_high_snr_ge_6 | val_macro_f1 | train_s | inference_ms_per_frame_end_to_end | model_size | model_size_unit | ece_test | accuracy_mean_std_over_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KNN | classical (84 features) | 0.5582 | 0.553 | 0.2372 | 0.5582 | 0.7994 | 0.5418 | 0.008389 | 0.2146 | 2.357e+06 | stored training values | 0.08314 | - |
| SVM | classical (84 features) | 0.6895 | 0.6867 | 0.3553 | 0.7285 | 0.9064 | 0.6908 | 10.73 | 1.147 | 1.58e+06 | support-vector values | nan | - |
| RF | classical (84 features) | 0.6996 | 0.6902 | 0.3606 | 0.7544 | 0.9064 | 0.6995 | 11.36 | 0.2044 | 3.935e+06 | tree nodes | 0.1358 | - |
| XGBoost | classical (84 features) | 0.7091 | 0.7054 | 0.3648 | 0.7621 | 0.9215 | 0.7199 | 22.31 | 0.2008 | 5.264e+05 | tree nodes | 0.02602 | - |
| CNN | deep (64x64 spectrogram) | 0.6859 | 0.6803 | 0.331 | 0.7346 | 0.9099 | 0.6765 | 143.4 | 0.09616 | 2.416e+05 | trainable parameters | 0.03238 | 67.88 +- 1.06 % (n=3) |
| CNN-LSTM | deep (64x64 spectrogram) | 0.7028 | 0.7051 | 0.3565 | 0.7702 | 0.9041 | 0.7034 | 474.9 | 0.2775 | 1.164e+06 | trainable parameters | 0.02967 | 70.59 +- 0.40 % (n=3) |
