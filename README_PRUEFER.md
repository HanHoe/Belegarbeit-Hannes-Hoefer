# Orientierung für die Begutachtung

Diese Seite führt durch das Repository und zeigt, wo Projektbeschreibung, Methodik, Ergebnisse und Hinweise zur Reproduktion liegen. Sie ergänzt die technische Haupt-README, ersetzt sie aber nicht.

## Das Projekt in Kürze

Untersucht wird die Klassifikation von vier Tischtennisschlagarten aus Videoclips anhand menschlicher Posen. Aus den Posen werden neun Körperwinkel abgeleitet. Verglichen werden:

- **Klassische Modelle** (u. a. Random Forest, SVM): 45 zusammenfassende Winkel-Features pro Clip.
- **TCN** (Temporal Convolutional Network): zeitliche Sequenzen derselben Winkel.

Die zentrale Versuchsfrage betrifft die Übertragbarkeit zwischen Kameraperspektiven und auf einen unbekannten Spieler:

- **Training A:** bekannte Person, Kamerawinkel 1.
- **Training B:** bekannte Person, Kamerawinkel 1 und 2.
- **T1:** Testclips aus Winkel 1; **T2:** Winkel 2; **U:** unbekannte Person.

Die fünf Seeds sind Blockrotationen derselben Aufnahmen und keine fünf unabhängigen Stichproben.

## Empfohlener Leseweg

1. [README.md](README.md) – Projektüberblick, Pipeline, Einrichtung und Ordnerstruktur.
2. [docs/architecture-diagram.md](docs/architecture-diagram.md) – Architektur, Status und zusammenfassende Ergebnisse.
3. [results/final_run_wo_tuning/report/report.md](results/final_run_wo_tuning/report/report.md) – ausführliche Kennzahlen, gepaarte Unterschiede und Einschränkungen der Hauptergebnisse.
4. [results/README.md](results/README.md) – Aufbau der Ergebnisdateien und Hinweise zur Reproduktion.
5. [docs/guides/data-preprocessing-dataflow.md](docs/guides/data-preprocessing-dataflow.md) – Datenfluss und technische Details von Posen bis Modellinput.

Für Details zu Datensatz und Stichproben siehe [data/README.md](data/README.md), für Einstiegspunkte der Skripte [tools/README.md](tools/README.md) und für den Einsatz von KI-Werkzeugen [docs/process/AI_USAGE.md](docs/process/AI_USAGE.md).

## Wo liegt was?

| Pfad | Inhalt und Zweck |
| --- | --- |
| [src/](src/) | Wiederverwendbare Pipeline: Datenvorbereitung, Posenschätzung, Features, Datensätze, Modelle und Evaluation. |
| [tools/](tools/) | Ausführbare Skripte zum Erstellen von Features und Splits, Trainieren und Auswerten. Jedes Skript bietet `--help`. |
| [data/](data/) | Annotationen, Splits sowie je nach lokaler Bereitstellung Clips, Posen und vorbereitete Features. Rohvideos und Posen sind nicht verlässlich Bestandteil des Git-Repositories. |
| [configs/](configs/) und [config.yaml](config.yaml) | Konfigurationen für Pose-Verarbeitung und TCN-Experimente. |
| [results/](results/) | Gespeicherte Modellartefakte, Einzelmetriken und aggregierte Berichte. Die Ergebnis-README erklärt die unterschiedlichen Läufe. |
| [tests/](tests/) | Automatisierte Tests; ausführbar mit `pytest`. |
| [notebooks/](notebooks/) | Ergänzende Daten-, Pipeline- und Ergebnisübersichten. |
| [docs/](docs/) | Architektur-, Prozess- und technische Dokumentation. |
| [knowledge_layer/](knowledge_layer/) | Forschungs- und Quellenorganisation für die schriftliche Arbeit; nicht Teil der ML-Pipeline. |
| [models/](models/) | Dateien für Posenschätzungsmodelle; Details und optionale Backends stehen in [models/README.md](models/README.md). |

## Zentrale Ergebnisse richtig einordnen

Im Bericht der Hauptergebnisse ist der mittlere Macro-F1 für das klassische Modell unter Training B **0,986 auf T2** und **0,682 auf U**; für die TCN-Variante unter denselben Trainingsbedingungen sind es **0,860 auf T2** und **0,336 auf U**. Unter Training A fällt der klassische Macro-F1 auf T2 auf **0,148**. Die klassischen Modelle werden pro Seed anhand der Validierungsdaten ausgewählt; das ausgewählte Modell ist daher nicht in jedem Seed dasselbe.

Diese Werte sind Mittelwerte über fünf Blockrotationen. T1 und T2 umfassen nur 32 bzw. 29 Clips pro Seed; U enthält im Ergebnisbericht 147 Clips. Die Aufnahmen und Seeds begründen keine Signifikanzbehauptung. Für die vollständigen Kennzahlen und Einschränkungen ist der verlinkte [Ergebnisbericht](results/final_run_wo_tuning/report/report.md) maßgeblich.

**Hinweis zum Datenstand:** [data/README.md](data/README.md) beschreibt 524 annotierte Clips und 106 Clips der unbekannten Person, während der Bericht der Hauptergebnisse U mit 147 Clips ausweist. Das sind unterschiedliche dokumentierte Datenstände bzw. Auswertungsgrundlagen; bei einer Reproduktion daher die Metadaten und Run-Artefakte des konkreten Laufs heranziehen und die Abweichung nicht stillschweigend übergehen.

## Reproduktion und Grenzen

Die Umgebung wurde mit Python 3.12.3 getestet; Installation und Tests sind in der [Haupt-README](README.md) beschrieben. Die Befehle und erwarteten Dateien stehen in [results/README.md](results/README.md). Rohvideos und Pose-Dateien müssen lokal verfügbar sein, um die Pipeline von den Eingabedaten an erneut auszuführen.

Die README zu den Ergebnissen weist darauf hin, dass die ursprünglichen Befehlszeilen des 5-Seed-Hauptlaufs nicht vollständig protokolliert wurden und die Schritte zur Neuerstellung von Splits und Berichten nicht erneut ausgeführt wurden. Ein Reproduktionsversuch ist deshalb nicht in jedem Detail identisch belegbar.

Der aktuelle Projektumfang enthält keine Live-Demo. Die berichteten Ergebnisse beruhen auf Posen und Winkel-Features bzw. Winkel-Sequenzen; ein Raw-Video-CNN+LSTM ist nicht Teil der finalen Pipeline. Alternative Posenschätzungs-Backends und SHAP sind optional und wurden für die berichteten Hauptergebnisse nicht verwendet.
