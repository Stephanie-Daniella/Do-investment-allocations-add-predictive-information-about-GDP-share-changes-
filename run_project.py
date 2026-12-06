"""One entry point: rebuild the reading view, or recompute from the supplied CSVs."""
from pathlib import Path
import os,sys,json,shutil,contextlib
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/mplconfig'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'code'))
from organize import consolidate,verify_inputs,read_views
from presentation import build_presentation

def run_project(root=ROOT,recompute=False):
    root=Path(root).resolve()
    verify_inputs(root)
    if recompute:
        work=root/'work/recompute';(work/'data').mkdir(parents=True,exist_ok=True)
        provenance=json.loads((root/'appendix/provenance.json').read_text())
        for name in ['Capital_Expenditures_2006_2026.csv','Final_Dataset.csv']:
            shutil.copyfile(root/'data'/name,work/'data'/name)
        result=work/'results';result.mkdir(exist_ok=True)
        for key in ['original_reproduction_metrics','original_reproduction_warnings']:
            if key in provenance:(result/(key+'.json')).write_text(json.dumps(provenance[key],indent=2))
        from run_analysis import run_models
        from game import run_games
        from report_helpers import verify_and_summarize,figures
        log=root/'work/recompute.log';log.parent.mkdir(exist_ok=True)
        with log.open('w') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            run_models(work);run_games(work);verify_and_summarize(work);figures(work)
        (result/'run_status.json').write_text(json.dumps({'status':'completed','inputs_verified':True,'models_rerun':True,'games_rerun':True,'numerical_checks_passed':True,'economic_data_source':'User-supplied CSVs only','synthetic_economic_observations_generated':False},indent=2))
        consolidate(result,root/'appendix')
    verify_inputs(root)
    path=build_presentation(root)
    return path

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute',action='store_true',help='Refit models from actual CSVs; otherwise read the existing verified results.')
    args=parser.parse_args()
    print(run_project(recompute=args.recompute))
