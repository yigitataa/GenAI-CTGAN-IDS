# CTGAN ile Nadir Siber Saldırı Sınıfları İçin Veri Artırımı

Bu proje, CICFlowMeter ile çıkarılmış UNSW-NB15 tabanlı büyük ölçekli ağ trafiği veri setinde çok sınıflı saldırı tespiti yapmayı ve az örnekli saldırı sınıflarını CTGAN ile artırarak model başarımını karşılaştırmayı amaçlar.

Ana araştırma sorusu:

> CTGAN ile yalnızca eğitim verisindeki azınlık saldırı sınıfları artırıldığında, gerçek validation/final-test verisi üzerinde çok sınıflı model başarımı artıyor mu?

## Kısa Özet

- Veri seti: `CICFlowMeter.csv`
- Toplam satır: `3.540.241`
- Toplam kolon: `84`
- Hedef kolon: `Label`
- Problem tipi: çok sınıflı saldırı sınıflandırma
- Ana metrik: `macro F1`
- Deney ortamı: Apple M4 MacBook Air
- En iyi final-test aday: `CTGAN conservative + RandomForest`

Final testte RandomForest:

| Senaryo | Train satırı | Sentetik satır | Accuracy | Balanced Acc. | Macro F1 | Weighted F1 | Eğitim süresi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 2.478.167 | 0 | 0.9860 | 0.7163 | 0.6174 | 0.9875 | 55.7 sn |
| CTGAN conservative | 2.542.460 | 64.293 | 0.9860 | 0.7159 | 0.6567 | 0.9875 | 71.4 sn |
| CTGAN medium | 2.679.460 | 201.293 | 0.9862 | 0.7087 | 0.6507 | 0.9876 | 94.0 sn |

## Repo Yapısı

```text
.
├── data/
│   ├── CICFlowMeter.csv              # Base dataset, Git LFS ile takip edilmeli
│   └── README.md
├── docs/
│   └── figures/                      # Bu çalışmada elde edilen seçili sonuç görselleri
├── scripts/
│   ├── csv_profile_large.py
│   ├── split_train_val_test.py
│   ├── advanced_feature_analysis.py
│   ├── train_ctgan_augment_levels.py
│   ├── benchmark_baseline_vs_ctgan.py
│   ├── benchmark_multiclass_models.py
│   ├── benchmark_advanced_feature_models.py
│   ├── generate_ctgan_visualizations.py
│   └── generate_tsne_distributions.py
├── ctgan_augmentation_config.json
├── run_pipeline.sh
├── requirements.txt
├── .gitattributes
└── .gitignore
```

## Büyük Veri Notu

`CICFlowMeter.csv` yaklaşık 1.8 GB olduğu için normal GitHub yükleme sınırını aşar. Bu nedenle Git LFS kullanılması önerilir.

```bash
git lfs install
git lfs track "data/*.csv"
git add .gitattributes data/CICFlowMeter.csv
```

Bu repoda yalnızca base dataset GitHub'a konacak şekilde düşünülmüştür. Aşağıdaki dosyalar kullanıcı tarafından pipeline çalıştırıldığında yeniden oluşturulur ve `.gitignore` ile ignore edilir:

- `train.csv`
- `val.csv`
- `final_test.csv`
- `advanced_feature_analysis/`
- `ctgan_outputs/`
- `metrics/`
- `visualizations/`

## Kurulum

Python sanal ortamı oluşturmak önerilir:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

CTGAN ve PyTorch kurulumları sistem mimarisine göre zaman alabilir.

## Tek Komutla Çalıştırma

Dataset `data/CICFlowMeter.csv` konumundaysa:

```bash
bash run_pipeline.sh
```

Farklı bir konumdaysa:

```bash
bash run_pipeline.sh /path/to/CICFlowMeter.csv
```

Varsayılan pipeline:

1. Büyük CSV profil çıkarımı yapar.
2. `train.csv`, `val.csv`, `final_test.csv` üretir.
3. Train-only advanced feature analysis çalıştırır.
4. CTGAN conservative ve medium sentetik veri üretir.
5. Validation üzerinde baseline vs CTGAN modellerini karşılaştırır.
6. Final test üzerinde RandomForest karşılaştırması yapar.
7. CTGAN kalite görsellerini üretir.
8. t-SNE dağılım görsellerini üretir.

## Adım Adım Çalıştırma

### 1. CSV Profil Çıkarma

```bash
python3 scripts/csv_profile_large.py data/CICFlowMeter.csv --target Label
```

Bu adım satır sayısını, kolonları, eksik değerleri, veri tiplerini ve sınıf dağılımını çıkarır.

### 2. Temiz Train / Validation / Final Test Bölme

```bash
python3 scripts/split_train_val_test.py data/CICFlowMeter.csv --target Label --overwrite
```

Varsayılan oran:

- Train: `%70`
- Validation: `%15`
- Final test: `%15`

Final test dosyası yalnızca tüm model ve augmentation kararları dondurulduktan sonra kullanılmalıdır.

### 3. Advanced Feature Analysis

```bash
python3 scripts/advanced_feature_analysis.py train.csv \
  --target Label \
  --max-per-class 10000 \
  --tree-estimators 100 \
  --importance-estimators 80 \
  --ablation-estimators 80 \
  --permutation-repeats 2
```

Bu adım aşağıdaki çıktıları üretir:

- `advanced_feature_analysis/global_feature_scores.csv`
- `advanced_feature_analysis/one_vs_rest_importance.csv`
- `advanced_feature_analysis/pairwise_class_importance.csv`
- `advanced_feature_analysis/correlation_groups.csv`
- `advanced_feature_analysis/feature_group_ablation.csv`
- `advanced_feature_analysis/advanced_selected_features.json`

Bu projede seçilen feature sayısı: `27`.

Öne çıkan feature grupları:

- hedef port / servis sinyalleri
- paket uzunluğu istatistikleri
- byte ve packet yön dengesizlikleri
- TCP flag oranları
- rate / hız değişkenleri

![Global feature scores](docs/figures/json_top_feature_scores.png)

### 4. CTGAN ile Sentetik Veri Üretimi

```bash
python3 scripts/train_ctgan_augment_levels.py train.csv \
  --target Label \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --config ctgan_augmentation_config.json \
  --levels conservative,medium \
  --epochs 120 \
  --max-real-per-class 50000
```

Bu adım yalnızca `train.csv` kullanır. `val.csv` ve `final_test.csv` CTGAN eğitimine dahil edilmez.

Üretilen ana çıktılar:

- `ctgan_outputs/conservative/synthetic_conservative.csv`
- `ctgan_outputs/medium/synthetic_medium.csv`
- `ctgan_outputs/ctgan_augmentation_summary.csv`
- `ctgan_outputs/ctgan_distribution_quality.csv`

Test ortamımızdaki üretim özeti:

| Seviye | Sentetik satır | Yorum |
|---|---:|---|
| Conservative | 64.293 | Daha dengeli ve güvenli augmentation |
| Medium | 201.293 | Daha fazla sentetik veri, daha yüksek eğitim maliyeti |

![CTGAN class counts](docs/figures/01_class_counts_conservative.png)

### 5. Validation Benchmark

```bash
python3 scripts/benchmark_baseline_vs_ctgan.py train.csv val.csv \
  --target Label \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --synthetic-levels conservative,medium \
  --models random_forest,extra_trees,hist_gradient_boosting \
  --metrics-out metrics/baseline_vs_ctgan_validation_metrics.json \
  --summary-out metrics/baseline_vs_ctgan_validation_summary.csv
```

Validation sonuçları:

| Senaryo | Model | Accuracy | Balanced Acc. | Macro F1 | Weighted F1 | Süre |
|---|---|---:|---:|---:|---:|---:|
| Baseline | RandomForest | 0.9863 | 0.7249 | 0.6243 | 0.9878 | 52.1 sn |
| Baseline | ExtraTrees | 0.9825 | 0.8067 | 0.5831 | 0.9859 | 42.4 sn |
| Baseline | HistGradientBoosting | 0.9870 | 0.4769 | 0.5071 | 0.9855 | 6.4 sn |
| CTGAN conservative | RandomForest | 0.9863 | 0.7252 | 0.6764 | 0.9878 | 68.1 sn |
| CTGAN conservative | ExtraTrees | 0.9830 | 0.7903 | 0.6539 | 0.9859 | 62.6 sn |
| CTGAN conservative | HistGradientBoosting | 0.9897 | 0.5990 | 0.6558 | 0.9889 | 163.7 sn |
| CTGAN medium | RandomForest | 0.9866 | 0.7145 | 0.6668 | 0.9879 | 100.4 sn |
| CTGAN medium | ExtraTrees | 0.9832 | 0.7864 | 0.6576 | 0.9860 | 75.6 sn |
| CTGAN medium | HistGradientBoosting | 0.9898 | 0.6001 | 0.6514 | 0.9890 | 195.2 sn |

![Baseline model metrics](docs/figures/json_validation_model_metrics.png)

![Validation scenario macro F1](docs/figures/json_validation_scenarios_macro_f1.png)

### 6. Final Test Karşılaştırması

Final test yalnızca kararlar dondurulduktan sonra çalıştırılmalıdır.

```bash
python3 scripts/benchmark_baseline_vs_ctgan.py train.csv final_test.csv \
  --target Label \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --synthetic-levels conservative,medium \
  --models random_forest \
  --metrics-out metrics/final_test_rf_metrics.json \
  --summary-out metrics/final_test_rf_summary.csv
```

Test ortamımızda final test sonucu:

![Final macro F1](docs/figures/final_macro_f1_validation_test.png)

Sınıf bazlı final test F1:

![Final class F1](docs/figures/json_final_class_f1_grouped.png)

CTGAN conservative sonrası sınıf bazlı F1 değişimi:

![Final class delta](docs/figures/final_class_f1_delta.png)

Öne çıkan sınıf bazlı bulgular:

- `Worms`: F1 `0.1942 -> 0.4742`
- `Backdoor`: F1 `0.6483 -> 0.7287`
- `Analysis`: F1 `0.0860 -> 0.1200`
- `DoS`: F1 `0.5102 -> 0.5287`
- `Shellcode`: F1 `0.5900 -> 0.5605`

Shellcode sınıfındaki düşüş, CTGAN'ın her sınıfta otomatik iyileştirme sağlamadığını gösterir. Bu sınıf için ayrı hedef sayı, epoch sayısı veya sınıf özelinde feature seçimi denenebilir.

## Görsel Kalite Kontrolleri

CTGAN çıktıları yalnızca metriklerle değil, görsel kalite kontrolleriyle de değerlendirildi.

Gerçek train dağılımı:

![Real train t-SNE](docs/figures/tsne_real_train_distribution.png)

Conservative CTGAN sonrası gerçek + sentetik dağılım:

![Real plus synthetic t-SNE](docs/figures/tsne_real_plus_synthetic_conservative.png)

Mean z-difference heatmap:

![Mean z-diff](docs/figures/04_mean_zdiff_heatmap_conservative.png)

Spearman correlation difference:

![Correlation difference](docs/figures/03_correlation_difference_conservative.png)

## Eğitim Süresi

Eğitim süreleri Apple M4 MacBook Air üzerinde ölçüldü.

![Training time](docs/figures/json_training_time_validation_final.png)

Özet:

- Final test RandomForest baseline: `55.7 sn`
- Final test RandomForest CTGAN conservative: `71.4 sn`
- Final test RandomForest CTGAN medium: `94.0 sn`
- Validation HistGradientBoosting CTGAN medium: `195.2 sn`

## Önemli Deney Kuralı

Leakage riskini azaltmak için:

1. Feature analysis yalnızca `train.csv` üzerinde yapılır.
2. CTGAN yalnızca `train.csv` üzerinde eğitilir.
3. `val.csv` model ve augmentation kararı için kullanılır.
4. `final_test.csv` yalnızca en son çalıştırılır.

## Sonuç

Bu projede en dengeli sonuç `CTGAN conservative + RandomForest` ile elde edildi. Conservative seviye, medium seviyeye göre daha az sentetik veri üretmesine rağmen final test macro F1 açısından daha iyi sonuç verdi. Bu durum, üretken veri artırmada yalnızca örnek sayısının değil, sentetik örneklerin dağılım kalitesinin de kritik olduğunu göstermektedir.

## Notlar

- `metrics/`, `visualizations/`, `ctgan_outputs/` ve split CSV dosyaları repoda tutulmaz; kullanıcı pipeline ile yeniden üretir.
- `docs/figures/` klasöründeki görseller bu çalışmada elde edilen örnek sonuçları belgelemek için eklenmiştir.
- Büyük CSV dosyası için Git LFS kullanılması önerilir.
