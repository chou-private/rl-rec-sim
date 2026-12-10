"""Run all three real-data analyses without loading B embeddings or DQN."""
import argparse
from pathlib import Path
import torch
import numpy as np
from .data import load_data,save
from .behavior import group_analysis,individual_analysis
from .predict import prediction_analysis
from experiments.yahoo_downstream.core import digest


def main(args):
    torch.set_num_threads(2)
    data=load_data(args.raw,args.em_root,args.smoke)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'config.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
          audit=data['audit'],source_hashes={str(p):digest(p) for p in [*Path(__file__).parent.glob('*.py'),Path('experiments/yahoo_em/data.py'),Path('experiments/yahoo_recording/core.py'),Path('experiments/yahoo_downstream/core.py')]}))
    save(args.output/'pools.json',{k:data['ids'][v].tolist() for k,v in data['pools'].items()})
    group_analysis(data,args.output/'A_groups',args.bootstrap,args.analysis_seed)
    print('Completed A: group associations',flush=True)
    individual_analysis(data,args.output/'B_individual',args.bootstrap,args.posterior_draws,args.strengths,args.analysis_seed)
    print('Completed B: individual enrichment sensitivity',flush=True)
    prediction_analysis(data,args.output/'C_prediction',args)
    print(f'Completed analyses: {args.output}',flush=True)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--em-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--raw',type=Path,default=Path('data/YahooR3/data_raw'))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[2022,2023,2024])
    p.add_argument('--shuffle-seeds',type=int,nargs='+',default=[901,902,903])
    p.add_argument('--strengths',type=float,nargs='+',default=[1.,5.,20.])
    p.add_argument('--prediction-strength',type=float,default=10.)
    for name,default in dict(bootstrap=1000,posterior_draws=500,prediction_epochs=400,patience=40,analysis_seed=20261209).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    a=p.parse_args()
    if min(a.bootstrap,a.posterior_draws,a.prediction_epochs,a.patience)<1 or min(a.strengths)<=0 or not all(np.isfinite(a.strengths)) or not np.isfinite(a.prediction_strength) or a.prediction_strength<=0 or min(a.seeds+a.shuffle_seeds+[a.analysis_seed])<0:
        p.error('Invalid analysis configuration')
    if 5. not in a.strengths:p.error('Include pre-specified primary strength 5')
    for values in (a.seeds,a.shuffle_seeds,a.strengths):
        if len(set(values))!=len(values):p.error('Duplicate seeds or strengths')
    return a


if __name__=='__main__':main(parse_args())
