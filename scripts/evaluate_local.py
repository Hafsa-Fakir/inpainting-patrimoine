"""Évaluation (src.evaluate) avec l'échantillonnage PixelCNN à cache : faisable sur CPU.

    python scripts/evaluate_local.py [--set eval.max_images=50 paths.results=results/essai]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluate  # noqa: E402
from src.fast_sampling import sample_cached  # noqa: E402
from src.models.pixelcnn import CondGatedPixelCNN  # noqa: E402

if __name__ == "__main__":
    CondGatedPixelCNN.sample = sample_cached
    evaluate.main()
