# SDT Ensemble (Soft Decision Tree Ensemble)

## Versiyon Bilgisi

Bu proje **Soft Decision Tree** tabanlı dinamik topluluk (ensemble) modelini içerir.

### Mimari
- **Soft Decision Tree**: Bağlam-duyarlı dinamik ağırlıklandırma
- **Base Models**: 4 eğitilemez istatistiksel model (Naive, Seasonal Naive, Mean, Drift)
- **Context Extractor**: LSTM tabanlı bağlam çıkarıcı

### Performans (M4 Daily)
| Metrik | Değer |
|--------|-------|
| Median SMAPE | 2.97% |
| Mean SMAPE | 3.09% |

### Dosyalar
```
Time/
├── src/models/
│   ├── ensemble_model.py        # PaperCompliantEnsemble
│   ├── soft_decision_tree.py    # Soft Decision Tree
│   ├── base_models.py           # Eğitilemez temel modeller
│   └── context_extractor.py     # Context çıkarıcı
├── scripts/
│   ├── train_paper.py           # Eğitim scripti
│   └── inference_paper.py       # Inference scripti
├── checkpoints/
│   └── best_model.pt      # Eğitilmiş model
└── data/m4/                     # M4 veri seti
```

### Tarih
- Oluşturulma: 2024-11-29
- Güncelleme: 2024-11-30
