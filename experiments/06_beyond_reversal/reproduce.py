"""Run from the extracted project root. Results are written in place."""
import os
import sys
import subprocess
import argparse
from pathlib import Path

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--train',action='store_true',help='Retrain all 20 checkpoints first')
    args=a.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sequence=['compare','spectrum','neural_eval','text_spectrum','text_eval','source_eval',
              'reference','summarize','stats','plots','verify','counter']
    if args.train:
        sequence=['model','train_large','train_text']+sequence
    for name in sequence:
        print('Running',name,flush=True)
        subprocess.run([sys.executable,name+'.py'],check=True)
