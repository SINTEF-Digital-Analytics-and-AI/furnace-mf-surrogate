"""Repository paths. The COMSOL data folder defaults to <repo>/data and can be moved with the
environment variable FURNACE_DATA."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(os.environ.get('FURNACE_DATA', os.path.join(ROOT, 'data')))
RESULTS_DIR = os.path.join(ROOT, 'results')
