import unittest
from itertools import product
import numpy as np
from scipy.linalg import expm
from quantum_clustering.data import FeatureData
from quantum_clustering.full_quantum_pca import qpe_operators, peak_windows, reconstruct_tomography, fit_measured_subspace

class FullQPCATests(unittest.TestCase):
    def test_structured_qpe_matches_explicit_qiskit_circuits(self):
        try:
            from qiskit import QuantumCircuit
            from qiskit.circuit.library import QFTGate, UnitaryGate
            from qiskit.quantum_info import Statevector
        except ImportError:
            self.skipTest('optional qiskit dependency')
        rho=np.array([[.3,.08+.02j,0,0],[.08-.02j,.4,.05,0],[0,.05,.2,.03],[0,0,.03,.1]])
        m=4; A=qpe_operators(rho,m); n=2**m; expected=np.zeros((n,4))
        for initial in range(4):
            c=QuantumCircuit(m+2)
            for j in range(2):
                if initial&(1<<j):c.x(m+j)
            c.h(range(m))
            for j in range(m): c.append(UnitaryGate(expm(1j*np.pi*(2**j)*rho)).control(), [j,m,m+1])
            c.append(QFTGate(m).inverse(),list(range(m)))
            state=Statevector.from_instruction(c); probabilities=state.probabilities()
            for q in range(n):
                for target in range(4):
                    self.assertAlmostEqual(abs(state.data[q+(target<<m)]-A[q,target,initial]),0,places=11)
            for q in range(n):
                for target in range(4):expected[q,target]+=probabilities[q+(target<<m)]/4
        actual=np.sum(np.abs(A)**2,axis=2)/4
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_tomography_known_complex_state(self):
        v=np.array([1,1j])/np.sqrt(2); rho=np.outer(v,v.conj())
        estimated,accepted,total,_=reconstruct_tomography(rho,1,100000,np.random.default_rng(4))
        np.testing.assert_allclose(estimated,rho,atol=.01)
        self.assertEqual(total,300000);self.assertEqual(set(accepted),{'X','Y','Z'})

    def test_two_qubit_entangled_complex_tomography(self):
        v=np.array([1,0,0,1j])/np.sqrt(2);rho=np.outer(v,v.conj())
        estimated,_,_,_=reconstruct_tomography(rho,2,100000,np.random.default_rng(8))
        np.testing.assert_allclose(estimated,rho,atol=.015)

    def test_peak_detection_and_boundary_failure(self):
        h=np.zeros(128,dtype=int);h[45]=3100;h[27]=3200;h[12]=3000;h[46]=100
        peaks,nextpeak,_=peak_windows(h,2,4);self.assertEqual(peaks,[45,27]);self.assertEqual(nextpeak,12)
        with self.assertRaises(ValueError):peak_windows(h,3,4)
        merged=np.zeros(128,dtype=int);merged[45]=6000;merged[27]=3000;merged[12]=3000
        with self.assertRaises(ValueError):peak_windows(merged,2,4)

    def test_degenerate_boundary_and_failure_accounting(self):
        data=FeatureData(tuple(str(i) for i in range(8)),('a','b','c','d'),np.vstack([np.eye(4),-np.eye(4)]))
        result=fit_measured_subspace(data,1,m=10,discovery_shots=100000,tomography_shots=8192)
        self.assertEqual(result['status'],'failed');self.assertIsNone(result['axis'])
        self.assertGreater(result['resources']['discovery_shots'],0)
        from quantum_clustering.full_quantum_pca import reconstruct_tomography
        resources={'tomography_shots':0,'tomography_settings':0};partial={}
        with self.assertRaises(ValueError):reconstruct_tomography(np.eye(2)*.001,1,100,np.random.default_rng(2),resources=resources,partial=partial)
        self.assertEqual(resources['tomography_shots'],100);self.assertEqual(resources['tomography_settings'],1);self.assertIn('X',partial['accepted_per_basis'])

    def test_fit_padding_and_invalid(self):
        # Non-axis fixture with 3 features, requiring a padded target state.
        a=np.array([[3,1,0],[-3,-1,0],[0,2,1],[0,-2,-1],[0,0,1],[0,0,-1]],float)
        data=FeatureData(tuple(map(str,range(6))),('a','b','c'),a)
        r=fit_measured_subspace(data,1,m=9,discovery_shots=100000,tomography_shots=8000,seed=4)
        self.assertEqual(r['status'],'completed',r['reason']);v=np.array(r['axis']);np.testing.assert_allclose(v.T@v,np.eye(1),atol=1e-9)
        self.assertEqual(r['diagnostics']['padding'],1);self.assertEqual(r['sample_ids'],list(data.sample_ids))
        _,_,vh=np.linalg.svd(a-a.mean(axis=0),full_matrices=False);reference=vh[0][:,None]
        self.assertLess(np.linalg.norm(v@v.T-reference@reference.T),.12)
        bad=FeatureData(data.sample_ids,data.feature_names,np.zeros_like(a))
        with self.assertRaises(ValueError):fit_measured_subspace(bad,1)

if __name__=='__main__':unittest.main()
