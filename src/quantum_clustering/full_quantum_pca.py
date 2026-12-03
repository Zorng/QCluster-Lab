"""Finite-shot QPE and Pauli tomography of a measured principal subspace.

The simulator applies a classically constructed unitary to every basis state of a
maximally mixed target. It never uses the covariance eigensystem for selection.
"""
from __future__ import annotations
from itertools import product
from time import perf_counter
import numpy as np
from scipy.linalg import expm
from .preprocessing import _validate

_PAULI = {'I': np.eye(2), 'X': np.array([[0,1],[1,0]]),
          'Y': np.array([[0,-1j],[1j,0]]), 'Z': np.diag([1.,-1.])}
_H = np.array([[1,1],[1,-1]], dtype=complex)/np.sqrt(2)
_ROT = {'X':_H, 'Y':_H @ np.diag([1.,-1j]), 'Z':np.eye(2)}

def _kron(items):
    out = np.array([[1.]], dtype=complex)
    for item in items: out = np.kron(out, item)
    return out

def qpe_operators(rho, m):
    """A_q=(1/2^m) sum_l exp(i*pi*l*rho) exp(-2*pi*i*l*q/2^m)."""
    rho=np.asarray(rho, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or not 2 <= m <= 12:
        raise ValueError('invalid operator or phase bits')
    if not np.isfinite(rho).all() or not np.allclose(rho,rho.conj().T):
        raise ValueError('operator must be finite and Hermitian')
    d=len(rho); N=2**m
    U=expm(1j*np.pi*rho); powers=np.empty((N,d,d),complex);powers[0]=np.eye(d)
    for j in range(1,N): powers[j]=U@powers[j-1]
    return np.fft.fft(powers,axis=0)/N

def peak_windows(counts, k, d, *, min_mass=None, min_separation=8, radius=2):
    """Select k largest measured phase peaks and verify a resolved next peak."""
    n=len(counts); counts=np.asarray(counts); min_mass=.45/d if min_mass is None else min_mass; threshold=counts.sum()*min_mass
    maxima=[]
    for q in range(1,n//2):
        if counts[q]>=counts[q-1] and counts[q]>=counts[q+1] and counts[q]>0:
            mass=int(counts[max(0,q-radius):q+radius+1].sum())
            if mass>=threshold: maxima.append((mass,q))
    selected=[]
    for mass,q in sorted(maxima, key=lambda a:(-a[0],a[1])):
        if all(abs(q-p)>=min_separation for p in selected): selected.append(q)
    selected.sort(reverse=True)
    if len(selected)<k+1: raise ValueError('insufficient resolved phase peaks including boundary')
    chosen=selected[:k]
    for q in selected[:k+1]:
        mass=float(counts[max(0,q-radius):q+radius+1].sum())/counts.sum()
        if mass > 1.5/d: raise ValueError('merged or degenerate phase peak')
    if chosen[-1]-selected[k] < min_separation: raise ValueError('unresolved retained boundary')
    windows=[list(range(q-radius,q+radius+1)) for q in chosen]
    return chosen,selected[k],windows

def reconstruct_tomography(state, nqubits, shots, rng, min_accepted=300, resources=None, partial=None):
    """Sample all Pauli settings and reconstruct state from accepted outcomes."""
    d=2**nqubits;state=np.asarray(state,complex); trace=float(np.trace(state).real)
    if state.shape != (d,d) or trace<=0 or trace>1+1e-8: raise ValueError('invalid postselected state')
    coeff={}; accepted={}; outcomes={}; total=0
    bit_signs=np.array([[(-1)**((v>>(nqubits-1-j))&1) for j in range(nqubits)] for v in range(d)])
    for basis in product('XYZ',repeat=nqubits):
        R=_kron(_ROT[c] for c in basis);probs=np.diag(R@state@R.conj().T).real
        if probs.min() < -1e-9: raise ValueError('negative simulation probability')
        probs=np.maximum(probs,0); probs=probs/probs.sum()*trace
        obs=rng.multinomial(shots,np.r_[max(0.,1-trace),probs]/np.r_[max(0.,1-trace),probs].sum());total+=shots
        if resources is not None:
            resources['tomography_shots']+=shots; resources['tomography_settings']+=1
        n=int(obs[1:].sum());accepted[''.join(basis)]=n;outcomes[''.join(basis)]=obs.tolist()
        if partial is not None: partial['accepted_per_basis']=dict(accepted);partial['tomography_outcomes']=dict(outcomes)
        if n<min_accepted: raise ValueError(f'insufficient accepted tomography shots in {"".join(basis)}')
        for mask in product((0,1),repeat=nqubits):
            key=''.join(b if flag else 'I' for b,flag in zip(basis,mask));sign=np.prod(bit_signs[:,np.array(mask,dtype=bool)],axis=1)
            value=float(obs[1:]@sign/n);entry=coeff.setdefault(key,[0.,0]);entry[0]+=value;entry[1]+=1
    result=np.zeros((d,d),complex)
    for key,(value,count) in coeff.items(): result+=(value/count)*_kron(_PAULI[c] for c in key)/d
    return (result+result.conj().T)/2,accepted,total,outcomes

def fit_measured_subspace(data,k,*,m=12,discovery_shots=1048576,tomography_shots=8192,seed=7):
    start=perf_counter();x=_validate(data);n,d=x.shape
    for name,value,low,high in [('k',k,1,31),('m',m,4,12),('discovery_shots',discovery_shots,1,10000000),('tomography_shots',tomography_shots,1,1000000),('seed',seed,0,2**63-1)]:
        if type(value) is not int or not low<=value<=high: raise ValueError('invalid '+name)
    timing={};stage=perf_counter()
    if n<2 or not 1<=k<d or d>32: raise ValueError('unsupported shape or component count')
    means=x.mean(axis=0);centered=x-means;cov=centered.T@centered/(n-1);tr=float(np.trace(cov))
    if not np.isfinite(cov).all() or tr<=0: raise ValueError('zero or nonfinite variance')
    target=2**int(np.ceil(np.log2(d)));rho=np.zeros((target,target));rho[:d,:d]=cov/tr
    resources={'discovery_shots':0,'tomography_shots':0,'tomography_settings':0,'target_basis_states':target}
    diagnostics={'phase_bits':m,'seed':seed,'retained':k,'padding':target-d,'min_peak_mass_fraction':.45/target,'min_peak_separation_bins':8,'window_radius_bins':2,'heuristics':{'max_physical_correction':.3,'max_imaginary_norm':.2,'min_reconstructed_gap':.01,'min_retained_mass':.6}}
    timing['covariance_seconds']=perf_counter()-stage
    try:
        stage=perf_counter();ops=qpe_operators(rho,m);timing['qpe_operator_simulation_seconds']=perf_counter()-stage;diagnostics['qpe_operator_array_bytes']=int(ops.nbytes);stage=perf_counter()
        phase=np.sum(np.abs(ops)**2,axis=(1,2))/target;phase=np.maximum(phase,0);phase/=phase.sum()
        rng=np.random.default_rng(seed);hist=rng.multinomial(discovery_shots,phase);resources['discovery_shots']=discovery_shots;diagnostics['discovery_histogram']=hist.tolist()
        peaks,boundary,windows=peak_windows(hist,k,target);diagnostics.update({'peaks':peaks,'next_peak':boundary,'windows':windows,'discovery_histogram':hist.tolist()})
        indices=np.array(windows).ravel();A=ops[indices];mixed=np.einsum('qij,qkj->ik',A,A.conj())/target
        diagnostics['postselection_probability']=float(np.trace(mixed).real);timing['discovery_and_postselection_seconds']=perf_counter()-stage;stage=perf_counter()
        measured,accepted,total,outcomes=reconstruct_tomography(mixed,int(np.log2(target)),tomography_shots,rng,resources=resources,partial=diagnostics)
        timing['tomography_seconds']=perf_counter()-stage;stage=perf_counter();diagnostics['accepted_per_basis']=accepted;diagnostics['tomography_outcomes']=outcomes
        # Project noisy linear inversion to a physical density matrix, record correction.
        vals,vecs=np.linalg.eigh(measured);clipped=np.maximum(vals,0)
        if clipped.sum()<=0:raise ValueError('tomography has no positive spectrum')
        physical=(vecs*(clipped/clipped.sum()))@vecs.conj().T
        diagnostics['physical_projection_frobenius']=float(np.linalg.norm(physical-measured))
        diagnostics['imaginary_frobenius']=float(np.linalg.norm(physical.imag))
        if diagnostics['physical_projection_frobenius']>.3 or diagnostics['imaginary_frobenius']>.2:raise ValueError('tomography correction exceeds heuristic tolerance')
        real=(physical.real+physical.real.T)/2
        values,vectors=np.linalg.eigh(real);diagnostics['reconstructed_eigenvalues']=values.tolist()
        diagnostics['retained_mass']=float(values[-k:].sum())
        if diagnostics['retained_mass']<.6:raise ValueError('insufficient reconstructed retained mass')
        if values[-k]-values[-k-1]<.01: raise ValueError('unresolved reconstructed subspace boundary')
        raw=vectors[:,-k:];leak=float(np.linalg.norm(raw[d:,:])**2)
        diagnostics['padding_leakage']=leak
        if leak>.1:raise ValueError('measured subspace has excessive padding leakage')
        if np.linalg.matrix_rank(raw[:d,:])<k:raise ValueError('rank deficient after removing padding')
        subspace,_=np.linalg.qr(raw[:d,:]);scores=centered@subspace;timing['reconstruction_and_projection_seconds']=perf_counter()-stage
        diagnostics['elapsed_seconds']=perf_counter()-start;diagnostics['timing_seconds']=timing
        return {'status':'completed','reason':None,'sample_ids':list(data.sample_ids),'feature_names':list(data.feature_names),'mean':means.tolist(),'axis':subspace.tolist(),'scores':scores.tolist(),'diagnostics':diagnostics,'resources':resources}
    except ValueError as e:
        diagnostics['elapsed_seconds']=perf_counter()-start;diagnostics['timing_seconds']=timing;diagnostics['failed_stage_timing']='not separately captured'
        return {'status':'failed','reason':str(e),'sample_ids':list(data.sample_ids),'feature_names':list(data.feature_names),'axis':None,'scores':None,'diagnostics':diagnostics,'resources':resources}
