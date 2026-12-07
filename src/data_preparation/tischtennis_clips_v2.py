"""
Tischtennis Video-Splitter v2
==============================
Erkennt jeden Ballschlag anhand der Audiospur und speichert
jeden Schlag als einzelnen Videoclip.

Verbesserungen gegenüber v1:
  [A] Adaptive Clip-Grenzen: Das Clip-Ende wird dynamisch auf die Mitte
      zum nächsten Schlag begrenzt, damit kein Clip den lauten Peak des
      Folgeschlags enthält (kein "abgehackter" Schlag durch Überlappung).
  [B] Spieler-Klassifikation: Schläge werden abwechselnd Spieler 1 und
      Spieler 2 zugeordnet. Bei einer Pause > RALLY_RESET_GAP (neuer
      Ballwechsel) startet die Zählung neu. Clips werden in separaten
      Unterordnern (spieler_1 / spieler_2) gespeichert.

Benötigte Libraries (einmalig installieren):
    pip install opencv-python librosa scipy moviepy

Außerdem wird ffmpeg benötigt:
    Windows: https://ffmpeg.org/download.html  (in PATH eintragen)
    Mac:     brew install ffmpeg
    Linux:   sudo apt install ffmpeg
"""

import os
import sys
import glob
from moviepy.video.io.VideoFileClip import VideoFileClip
import argparse

from clip_improvement.audio_features import DetectorConfig, extract_audio, detect_peaks
from clip_improvement.integration import IntegrationConfig, assess_proposed_clip
from clip_improvement.quality_rule import RuleThresholds

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURATION – hier anpassen
# ─────────────────────────────────────────────────────────────────────────────

# Projekt-Root relativ zum Skript — so funktioniert das Skript von überall
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Ordner mit den Original-Videos (Standard: {project_root}/data/raw)
INPUT_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'raw')

# Unterstützte Videoformate
VIDEO_EXTENSIONS = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.avi", "*.AVI", "*.mkv")

# Ausgabeordner für die Clips (Trainingsdaten)
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'processed', 'clips_v2')

# ── Clip-Länge ────────────────────────────────────────────────────────────────
# Wie viele Sekunden VOR dem erkannten Schlag soll der Clip starten?
CLIP_BEFORE_HIT = 0.5   # Sekunden

# Maximale Länge NACH dem erkannten Schlag.
# [Option A] Das tatsächliche Ende wird auf min(CLIP_AFTER_HIT, Mitte zum
# nächsten Schlag) begrenzt, um Überlappungen zu vermeiden.
CLIP_AFTER_HIT  = 0.3   # Sekunden

# ── Schlag-Erkennung ──────────────────────────────────────────────────────────
# Empfindlichkeit: Wie laut muss ein Peak im Vergleich zum Median sein?
PEAK_THRESHOLD_FACTOR = 1.0
MIN_RMS = 0.03

# Mindestabstand zwischen zwei Schlägen in Sekunden
MIN_SECONDS_BETWEEN_HITS = 0.25

# ── Spieler-Klassifikation [Option B] ─────────────────────────────────────────
# Pause zwischen zwei Schlägen in Sekunden, ab der ein neuer Ballwechsel
# (Rally) angenommen und die Spieler-Abwechslung zurückgesetzt wird.
RALLY_RESET_GAP = 1.2   # Sekunden

# Erster Spieler, der in jedem Ballwechsel schlägt (1 oder 2).
FIRST_PLAYER = 1

# ── Ausgabe-Format ────────────────────────────────────────────────────────────
OUTPUT_CODEC = "libx264"
OUTPUT_FPS = None        # None = wie Original

CLIP_QUALITY_CONFIG = IntegrationConfig()

# ─────────────────────────────────────────────────────────────────────────────


def find_video_files(folder: str) -> list[str]:
    """Sucht alle unterstützten Videodateien im angegebenen Ordner."""
    files = []
    for ext in VIDEO_EXTENSIONS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(set(files))


def detect_hits(video_path: str) -> list[float]:
    """
    Analysiert die Audiospur eines Videos und gibt eine Liste von
    Zeitstempeln (in Sekunden) zurück, an denen Schläge erkannt wurden.
    """
    print(f"  → Extrahiere Audio temporär …")
    y, sample_rate = extract_audio(video_path)
    detection = detect_peaks(
        y,
        sample_rate,
        DetectorConfig(
            threshold_factor=PEAK_THRESHOLD_FACTOR,
            min_seconds_between_hits=MIN_SECONDS_BETWEEN_HITS,
            min_rms=MIN_RMS,
        ),
    )
    return detection.times[detection.indices].tolist()


def assign_players(hit_times: list[float]) -> list[int]:
    """
    [Option B] Ordnet jedem Schlag einen Spieler (1 oder 2) zu.

    Die Spieler wechseln sich innerhalb eines Ballwechsels ab. Ist die
    Pause zwischen zwei aufeinanderfolgenden Schlägen größer als
    RALLY_RESET_GAP, beginnt ein neuer Ballwechsel und Spieler FIRST_PLAYER
    schlägt wieder zuerst.

    Returns:
        Liste mit Spielernummern (1 oder 2), gleiche Länge wie hit_times.
    """
    if not hit_times:
        return []

    players: list[int] = []
    current_player = FIRST_PLAYER

    for i, t in enumerate(hit_times):
        players.append(current_player)

        # Prüfe, ob der nächste Schlag einen neuen Ballwechsel einleitet
        if i + 1 < len(hit_times):
            gap = hit_times[i + 1] - t
            if gap > RALLY_RESET_GAP:
                # Neuer Ballwechsel → zurück zu FIRST_PLAYER
                current_player = FIRST_PLAYER
            else:
                # Innerhalb des Ballwechsels: Spieler wechseln
                current_player = 2 if current_player == 1 else 1

    return players


def _adaptive_end(hit_t: float, next_hit_t: float | None, duration: float) -> float:
    """
    [Option A] Berechnet das tatsächliche Clip-Ende.

    Das Ende wird auf das Minimum aus CLIP_AFTER_HIT und der Mitte zum
    nächsten Schlag begrenzt, damit der Clip den lauten Peak des nächsten
    Schlags nicht enthält.
    """
    max_end = hit_t + CLIP_AFTER_HIT
    if next_hit_t is not None:
        midpoint = (hit_t + next_hit_t) / 2.0
        max_end = min(max_end, midpoint)
    return min(max_end, duration)


def save_clips(video_path: str, hit_times: list[float], players: list[int], output_folder: str):
    """
    Schneidet für jeden Schlag einen Clip mit adaptiver Grenze aus und
    speichert ihn im spielerspezifischen Unterordner.
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Unterordner für Spieler 1 und 2 anlegen
    folder_p1 = os.path.join(output_folder, "spieler_1")
    folder_p2 = os.path.join(output_folder, "spieler_2")
    os.makedirs(folder_p1, exist_ok=True)
    os.makedirs(folder_p2, exist_ok=True)

    print(f"  → Öffne Video für {len(hit_times)} Clips (adaptiver Schnitt) …")
    with VideoFileClip(video_path) as video:
        duration = video.duration
        fps = video.fps if OUTPUT_FPS is None else OUTPUT_FPS
        quality_audio = extract_audio(video_path) if CLIP_QUALITY_CONFIG.enabled else None

        for i, (hit_t, player) in enumerate(zip(hit_times, players)):
            next_hit = hit_times[i + 1] if i + 1 < len(hit_times) else None

            start = max(0.0, hit_t - CLIP_BEFORE_HIT)
            end   = _adaptive_end(hit_t, next_hit, duration)

            clip_folder = folder_p1 if player == 1 else folder_p2
            clip_name   = f"{video_name}_schlag_{i + 1:03d}_p{player}.mp4"
            clip_path   = os.path.join(clip_folder, clip_name)

            # Mindestlänge sicherstellen (sollte in der Praxis nie nötig sein)
            if end - start < 0.1:
                print(f"     [{i + 1:03d}] Übersprungen — Clip zu kurz ({end - start:.3f}s)")
                continue

            if CLIP_QUALITY_CONFIG.enabled:
                assessment = assess_proposed_clip(
                    video_path, hit_t, start, end, CLIP_QUALITY_CONFIG
                    , audio=quality_audio
                )
                print(f"     [{i + 1:03d}] audio quality: {assessment.reason} {assessment.values}")
                if not assessment.accepted and not CLIP_QUALITY_CONFIG.decision_only:
                    print(f"     [{i + 1:03d}] Übersprungen — Audioqualität abgelehnt")
                    continue

            try:
                clip = video.subclipped(start, end)
                clip.write_videofile(
                    clip_path,
                    codec=OUTPUT_CODEC,
                    fps=fps,
                    audio_codec="aac",
                    logger=None,
                    preset="fast",
                )
                clip_len = end - start
                next_info = f"  (nächster in {next_hit - hit_t:.2f}s)" if next_hit else ""
                print(f"     [{i + 1:03d}] P{player}  {clip_name}  "
                      f"({start:.2f}s – {end:.2f}s, {clip_len:.2f}s lang){next_info}")
            except Exception as e:
                print(f"     [FEHLER] Clip {i + 1} konnte nicht gespeichert werden: {e}")


def process_video(video_path: str, output_folder: str):
    """Verarbeitet ein einzelnes Video komplett."""
    print(f"\n{'─' * 60}")
    print(f"  Video: {os.path.basename(video_path)}")
    print(f"{'─' * 60}")

    hit_times = detect_hits(video_path)

    if not hit_times:
        print("  ⚠  Keine Schläge erkannt. Versuche PEAK_THRESHOLD_FACTOR zu verringern.")
        return

    players = assign_players(hit_times)

    # Zusammenfassung ausgeben
    print(f"  ✓ {len(hit_times)} Schläge erkannt:")
    for i, (t, p) in enumerate(zip(hit_times, players)):
        gap_info = ""
        if i + 1 < len(hit_times):
            gap = hit_times[i + 1] - t
            if gap > RALLY_RESET_GAP:
                gap_info = f"  ← Rally-Reset nach {gap:.2f}s"
        print(f"      [{i + 1:03d}] {t:.2f}s  →  Spieler {p}{gap_info}")

    p1_count = players.count(1)
    p2_count = players.count(2)
    print(f"  Spieler 1: {p1_count} Schläge  |  Spieler 2: {p2_count} Schläge")

    save_clips(video_path, hit_times, players, output_folder)
    print(f"  ✓ Fertig! Clips gespeichert in: {os.path.abspath(output_folder)}")


def main():
    print("=" * 60)
    print("  Tischtennis Video-Splitter v2")
    print("  [A] Adaptive Clip-Grenzen  [B] Spieler-Klassifikation")
    print("=" * 60)
    print(f"  Clip-Länge (max):  -{CLIP_BEFORE_HIT}s / +{CLIP_AFTER_HIT}s um Schlag")
    print(f"  Empfindlichkeit:   Faktor {PEAK_THRESHOLD_FACTOR}")
    print(f"  Rally-Reset ab:    {RALLY_RESET_GAP}s Pause")
    print(f"  Erster Spieler:    Spieler {FIRST_PLAYER}")
    print(f"  Ausgabe:           {os.path.abspath(OUTPUT_FOLDER)}")

    videos = find_video_files(INPUT_FOLDER)

    if not videos:
        print(f"\n  ⚠  Keine Videodateien in '{INPUT_FOLDER}' gefunden.")
        print("     Passe INPUT_FOLDER im Skript an.")
        sys.exit(1)

    print(f"\n  {len(videos)} Video(s) gefunden:")
    for v in videos:
        print(f"    • {os.path.basename(v)}")

    for video_path in videos:
        try:
            process_video(video_path, OUTPUT_FOLDER)
        except Exception as e:
            print(f"\n  [FEHLER] Konnte '{video_path}' nicht verarbeiten: {e}")

    print(f"\n{'=' * 60}")
    print("  Alle Videos verarbeitet. 🏓")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tischtennis Video-Splitter v2 — Adaptiver Schnitt + Spieler-Klassifikation."
    )
    parser.add_argument("-i", "--input-folder", help="Ordner mit Videos (überschreibt INPUT_FOLDER)")
    parser.add_argument("-f", "--input-file", help="Ein einzelnes Video verarbeiten")
    parser.add_argument("-o", "--output-folder", help="Ausgabeordner (überschreibt OUTPUT_FOLDER)")
    parser.add_argument("--before", type=float, help="Sekunden vor Treffer (überschreibt CLIP_BEFORE_HIT)")
    parser.add_argument("--after", type=float, help="Max. Sekunden nach Treffer (überschreibt CLIP_AFTER_HIT)")
    parser.add_argument("--threshold", type=float, help="PEAK_THRESHOLD_FACTOR")
    parser.add_argument("--min-rms", type=float, help="Minimum absolute RMS energy for a detected hit")
    parser.add_argument("--clip-quality", action="store_true", help="Enable audio quality decisions")
    parser.add_argument("--clip-quality-strict", action="store_true", help="Fail when quality audio is unavailable")
    parser.add_argument("--clip-quality-skip", action="store_true", help="Skip clips rejected by quality rules")
    parser.add_argument("--max-primary-offset", type=float, help="Maximum absolute primary peak offset in seconds")
    parser.add_argument("--min-primary-ratio", type=float, help="Minimum primary peak-to-median RMS ratio")
    parser.add_argument("--max-secondary-peaks", type=int, help="Maximum number of secondary peaks")
    parser.add_argument("--reset-gap", type=float, help="Rally-Reset-Schwelle in Sekunden (überschreibt RALLY_RESET_GAP)")
    parser.add_argument("--first-player", type=int, choices=[1, 2],
                        help="Welcher Spieler in einem Ballwechsel zuerst schlägt (1 oder 2)")
    args = parser.parse_args()

    if args.input_folder:
        INPUT_FOLDER = args.input_folder
    if args.output_folder:
        OUTPUT_FOLDER = args.output_folder
    if args.before is not None:
        CLIP_BEFORE_HIT = args.before
    if args.after is not None:
        CLIP_AFTER_HIT = args.after
    if args.threshold is not None:
        PEAK_THRESHOLD_FACTOR = args.threshold
    if args.min_rms is not None:
        MIN_RMS = args.min_rms
    if args.reset_gap is not None:
        RALLY_RESET_GAP = args.reset_gap
    if args.first_player is not None:
        FIRST_PLAYER = args.first_player
    if args.clip_quality or args.clip_quality_strict or args.clip_quality_skip:
        CLIP_QUALITY_CONFIG = IntegrationConfig(
            enabled=True,
            strict=args.clip_quality_strict,
            decision_only=not args.clip_quality_skip,
            thresholds=RuleThresholds(
                max_primary_offset_seconds=args.max_primary_offset,
                min_primary_peak_ratio=args.min_primary_ratio,
                max_secondary_peaks=args.max_secondary_peaks,
            ),
        )

    if args.input_file:
        file_path = (args.input_file if os.path.isabs(args.input_file)
                     else os.path.join(INPUT_FOLDER, args.input_file))
        if not os.path.exists(file_path):
            print(f"  ⚠  Datei nicht gefunden: {file_path}")
            sys.exit(1)
        process_video(file_path, OUTPUT_FOLDER)
    else:
        main()
