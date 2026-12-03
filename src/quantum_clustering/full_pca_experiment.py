"""Fixed-data, finite-shot PCA subspace comparison and portable run export."""
from __future__ import annotations
import hashlib, json, platform, subprocess, time, uuid
from pathlib import Path
import numpy as np
import scipy
from .data import load_wdbc
from .preprocessing import fit_scaler
from .pca import fit_pca
from .full_quantum_pca import fit_measured_subspace


def prepare_full_pca(data, scaling):
    """Fit one scaler and transform the entire unlabeled representation population."""
    started = time.perf_counter()
    scaler = fit_scaler(data, method=scaling)
    scaled = scaler.transform(data)
    return scaled, scaler, time.perf_counter() - started


def fit_full_classical_pca(scaled, k):
    """Return the fitted basis, ordered scores and separate fit/transform timings."""
    started = time.perf_counter()
    fitted = fit_pca(scaled, k)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = fitted.transform(scaled)
    return fitted, scores, fit_seconds, time.perf_counter() - started


def fit_full_quantum_pca(scaled, k, config, seed):
    """Measure one full-data subspace with the declared sampling settings."""
    return fit_measured_subspace(scaled, k, m=config['phase_bits'], discovery_shots=config['discovery_shots'],
                                 tomography_shots=config['tomography_shots_per_basis'], seed=seed)


def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run_comparison(config, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=Path(config['data_path'])
    t=time.perf_counter();data,_labels=load_wdbc(path);x,scaler,_=prepare_full_pca(data,config['scaling']);prep=time.perf_counter()-t
    sha=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or None
    status=subprocess.run(['git','status','--porcelain'],capture_output=True,text=True).stdout
    diff=subprocess.run(['git','diff','--binary','HEAD'],capture_output=True).stdout
    tracked={'git_commit':sha,'git_dirty':bool(status),'git_status':status.splitlines(),'tracked_diff_sha256':hashlib.sha256(diff).hexdigest(),'source_sha256':{p:_sha(p) for p in ['src/quantum_clustering/full_quantum_pca.py','src/quantum_clustering/full_pca_experiment.py']}}
    result={'study_id':str(uuid.uuid4()),'configuration':config,'configuration_sha256':hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'memory':{'peak_process_bytes':None,'reason':'not measured'},'record_format':'focused PCA comparison, not v1 run record','dataset_sha256':_sha(path),'code':tracked,'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},'preparation_seconds':prep,'scaler':scaler.to_dict(),'runs':[]}
    centered=x.X-x.X.mean(axis=0);cov=centered.T@centered/(len(centered)-1);tr=np.trace(cov); ii=np.triu_indices(len(centered),1)
    for k in config['components']:
        c, scores, classical_fit, classical_transform = fit_full_classical_pca(x, k)
        V = np.asarray(c.components).T
        cs = scores.X
        distc=np.linalg.norm(cs[:,None,:]-cs[None,:,:],axis=-1)[ii]
        for seed in config['seeds']:
            q = fit_full_quantum_pca(x, k, config, seed)
            row={'run_id':str(uuid.uuid4()),'k':k,'seed':seed,'classical_fit_seconds':classical_fit,'classical_transform_seconds':classical_transform,'classical_pipeline_seconds':prep+classical_fit+classical_transform,'quantum_pipeline_seconds':prep+q['diagnostics']['elapsed_seconds'],'quantum':q,'metrics':None}
            if q['status']=='completed':
                W=np.asarray(q['axis']);qs=np.asarray(q['scores']);angles=np.arccos(np.clip(np.linalg.svd(V.T@W,compute_uv=False),0,1));distq=np.linalg.norm(qs[:,None,:]-qs[None,:,:],axis=-1)[ii]
                row['metrics']={'projector_distance':float(np.linalg.norm(V@V.T-W@W.T)),'principal_angles_radians':angles.tolist(),'classical_captured_variance':float(np.trace(V.T@cov@V)/tr),'quantum_captured_variance':float(np.trace(W.T@cov@W)/tr),'mean_pair_distance_absolute_error':float(np.mean(abs(distc-distq)))}
            result['runs'].append(row)
    result['summary']={str(k):{'attempted':sum(r['k']==k for r in result['runs']),'completed':sum(r['k']==k and r['quantum']['status']=='completed' for r in result['runs']),'failed':sum(r['k']==k and r['quantum']['status']!='completed' for r in result['runs']),'reasons':[r['quantum']['reason'] for r in result['runs'] if r['k']==k and r['quantum']['reason']]} for k in config['components']}
    (output/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
