# Architektur- und Fortschrittsdiagramm

## Finale Version (Projektabschluss)

**Basis:** Code-Ist-Zustand (`src/`, `tools/`, `configs/`), [results/README.md](../results/README.md) und [Abschlussbericht](../results/final_run_wo_tuning/report/report.md).

Vergleichsstudie: Pose-Winkel-Features → klassisches ML (Random Forest, Logistic Regression, SVM, XGBoost) **vs.** Pose-Sequenzen → TCN. Vier Klassen (`bh_konter`, `bh_topspin`, `vh_counter`, `vh_topspin`). Trainingsfamilien: **A** (nur Kamerawinkel 1) und **B** (Kamerawinkel 1 + 2), je 5 Seeds (Blockrotation des 70/15/15-Splits). Evaluationssets: T1 (Winkel 1), T2 (Winkel 2), U (unbekannter Spieler, 147 Clips).

```mermaid
flowchart TD
    subgraph DATA["Data Layer"]
        RAW[(data/raw)]
        META[(data/metadata<br/>annotations, splits A/B seed0-4)]
        POSES[(data/poses, poses_1080p60)]
        FEATS[(data/processed<br/>features_140.csv)]
    end

    subgraph PREP["1 Data Preparation (src/data_preparation)"]
        CLIP[tischtennis_clips_v2 / clip_improvement<br/>Audio-Peak-Clipping]
        GA[generate_annotations]
        PC[preprocess_clips]
        EP[extract_poses]
    end

    subgraph POSE["2 Pose Estimation (src/pose_estimation)"]
        ABC["PoseEstimator ABC + factory"]
        MP[MediaPipe]
        MM[MMPose]
        YO[YOLOv8]
        VIS[Visualizer]
    end

    subgraph DS["3 Dataset (src/dataset)"]
        AL[AnnotationLoader]
        SPL[DataSplitter]
        SEQ[SequenceLoader / StrokeDataset<br/>temporal_grid, sequence_augmentation]
        QA[data_quality_audit, provenance]
    end

    subgraph FEAT["4 Feature Extraction (src/feature_extraction)"]
        ANG[AngleCalculator + AngleSmoother]
        VEL[VelocityCalculator]
        TRAJ[TrajectoryAnalyzer]
        AGG[TemporalAggregator]
        MIR[Mirror Augmentation]
        PIPE["PoseFeaturePipeline<br/>45 Winkel-Features"]
    end

    subgraph COMPARE["5 Vergleichsstudie"]
        subgraph PATH_A["Pfad A: Features → klassisches ML"]
            RF[Random Forest]
            LR[Logistic Regression]
            SVM[SVM]
            XGB[XGBoost]
        end
        subgraph PATH_B["Pfad B: Sequenzen → TCN"]
            TCN[Temporal Convolutional Network<br/>+ tcn_variants Ablation]
        end
        CVT[cross_validation_tuning<br/>hyperparameter_grids]
    end

    subgraph EVAL["6 Evaluation (src/evaluation, tools/)"]
        MET[metrics, comparison_report]
        SHAP[shap_explainer]
        PLOTS[plots, error analysis, slides]
    end

    subgraph GEN["7 Generalisierung"]
        T1["T1: Winkel 1 (32 Clips/Seed)"]
        T2["T2: Winkel 2 (29 Clips/Seed)"]
        U["U: unbekannter Spieler (147 Clips)"]
    end

    subgraph RES["8 Ergebnisse (results/)"]
        FIN[final_run_wo_tuning A/B seed0-4 + report]
        VAR[run_1080p60, mirror_1080p60, u106, tcn_variants]
    end

    subgraph KL["Forschungshilfe (nicht Teil der ML-Pipeline)"]
        KLAY[knowledge_layer<br/>Source-Wiki für das Paper]
    end

    RAW --> CLIP --> GA --> PC --> EP
    PC --> META
    EP --> POSES
    ABC --> MP & MM & YO
    EP -.nutzt.-> ABC
    META --> AL --> SPL
    POSES --> PIPE
    ANG & VEL & TRAJ --> AGG --> PIPE
    MIR -.optional.-> PIPE
    PIPE --> FEATS
    SPL --> PIPE
    SPL --> SEQ
    POSES --> SEQ
    FEATS --> CVT --> RF & LR & SVM & XGB
    SEQ --> TCN
    RF & LR & SVM & XGB --> MET
    TCN --> MET
    MET --> T1 & T2 & U
    T1 & T2 & U --> FIN
    MET --> SHAP & PLOTS
    FIN --> VAR
    VIS -.Visualisierung.-> POSE

    classDef done fill:#b7e4c7,stroke:#2d6a4f,color:#1b4332,stroke-width:2px
    classDef info fill:#bfdbfe,stroke:#1d4ed8,color:#1e3a8a,stroke-width:2px
    class DATA,PREP,POSE,DS,FEAT,COMPARE,EVAL,GEN,RES done
    class KL info
```

### Status-Matrix (final)

| Modul | Status | Beleg |
| --- | --- | --- |
| Data Preparation | fertig | `src/data_preparation/`, Clip-Verbesserung per Audio-Peaks |
| Pose Estimation | fertig | MediaPipe / MMPose / YOLOv8 + Visualizer |
| Dataset / Splits | fertig | `data/metadata/splits/{A,B}_seed{n}.json`, Qualitäts-Audit, Provenance |
| Feature Extraction | fertig | 45 Winkel-Features, Mirror-Augmentation |
| Pfad A: RF / LR / SVM / XGBoost | fertig | `src/models/*_baseline.py`, Ergebnisse in `results/final_run_wo_tuning/` |
| Pfad B: TCN | fertig | `src/models/tcn.py`, `tools/train_tcn.py`, Varianten in `results/tcn_variants/` |
| Evaluation / Vergleich | fertig | Report mit Mittelwert/SD über 5 Seeds, gepaarte B−A-Differenzen, SHAP (optional) |
| Generalisierung (T2, U) | fertig | Evaluation auf Winkel 2 und unbekanntem Spieler |
| Live-Demo (Flask + UI) | nicht mehr im Repository | `backend/` und `frontend/` existieren nicht mehr |

### Kernergebnisse (macro-F1, Mittel über 5 Seeds)

| Training | Lerner | T1 | T2 | U |
| --- | --- | ---: | ---: | ---: |
| A | Klassisch (pro Seed gewählt) | 0,962 | 0,148 | 0,190 |
| A | TCN | 0,957 | 0,049 | 0,103 |
| B | Klassisch (pro Seed gewählt) | 0,980 | 0,986 | 0,682 |
| B | TCN | 0,898 | 0,860 | 0,336 |

- Klassische Modelle waren in allen Experimenten dem TCN überlegen.
- Der Kamerawinkel-Effekt (B−A auf T2) ist groß (klassisch +0,838, TCN +0,811 macro-F1); der Spielereffekt (U−T2 bei B) ist ebenfalls deutlich negativ (klassisch −0,303, TCN −0,525).
- Einschränkungen: kleine Testsets (32/29 Clips), Seeds sind Blockrotationen derselben Aufnahmen, keine Signifikanzaussage.

### Bekannte Einschränkungen

- Das Label-Set umfasst vier Klassen; das ursprünglich geplante fünfte Schlagtyp-Label (Vorhand-Topspin vs. Unterschnitt) wurde nicht umgesetzt.
- Der Raw-Video-CNN+LSTM-Pfad wurde verworfen.
- Die Angle-1-Feature-Parität gegenüber der früheren Feature-CSV ist nicht verifiziert.

