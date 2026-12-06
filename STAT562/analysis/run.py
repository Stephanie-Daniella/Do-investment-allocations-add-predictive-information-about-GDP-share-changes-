"""Rebuild the report or run the complete STAT562 analysis."""
from pathlib import Path
import os
import sys
import json
import hashlib
import shutil
import warnings

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'analysis'))
from report import read_views,build_report

def verify_inputs(root):
    root=Path(root);meta=json.loads((root/'results/run.json').read_text())
    for entry in meta['inputs']:
        if hashlib.sha256((root/'data'/entry['name']).read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Input changed: '+entry['name'])
    if hashlib.sha256((root/'reference/report.pdf').read_bytes()).hexdigest()!=meta['source_pdf']['sha256']:
        raise ValueError('Reference report changed')

def run_project(root=ROOT,recompute=False,regenerate_figures=True):
    root=Path(root).resolve()
    if recompute:
        from pipeline import execute
        from storage import compact,save_independent_checks
        from checks import validate
        staging=root/'.cache/recompute'
        for directory in ['data','reference']:(staging/directory).mkdir(parents=True,exist_ok=True)
        for name in ['Capital_Expenditures_2006_2026.csv','Final_Dataset.csv']:
            shutil.copyfile(root/'data'/name,staging/'data'/name)
        shutil.copyfile(root/'reference/report.pdf',staging/'reference/report.pdf')
        _,_,meta=execute(staging)
        compact(staging)
        save_independent_checks(staging,validate(staging))
        build_report(staging,regenerate_figures=True)
        backup=root/'.cache/previous_results'
        if backup.exists():
            import datetime
            backup=backup.with_name('previous_results_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        if (root/'results').exists():shutil.move(str(root/'results'),str(backup))
        shutil.copytree(staging/'results',root/'results')
        shutil.copyfile(staging/'START_HERE.html',root/'START_HERE.html')
        shutil.copytree(staging/'.cache/figures',root/'.cache/figures',dirs_exist_ok=True)
        if not meta['pdf_numeric_comparisons_passed']:
            warnings.warn('Some values differ from the report. See results/checks.csv.')
    else:
        verify_inputs(root)
        build_report(root,regenerate_figures=regenerate_figures)
    verify_inputs(root)
    return root/'START_HERE.html'

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute',action='store_true',help='Refit models and all annual games from the original CSVs.')
    parser.add_argument('--check',action='store_true',help='Check source hashes, predictions and game payoffs.')
    args=parser.parse_args()
    if args.check:
        from checks import validate
        print(validate(ROOT).to_string(index=False))
    else:
        print(run_project(recompute=args.recompute))
