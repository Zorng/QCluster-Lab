import json
import unittest
from unittest.mock import patch

import numpy as np
from quantum_clustering.data import FeatureData
try:
    from qiskit.quantum_info import Statevector
    from quantum_clustering.quantum_pca import QuantumPCAResult, build_circuit, fit_quantum_pca, representation_run_record
except ImportError:
    Statevector = None


def fixture():
    v=np.array([1.,1.])/np.sqrt(2); w=np.array([1.,-1.])/np.sqrt(2); a=np.array([3.,-2.])
    return FeatureData(('a','b','c','d'), ('x','y'), np.array([a+2*v,a-2*v,a+w,a-w]))


@unittest.skipIf(Statevector is None, 'install the quantum extra for QPE tests')
class QuantumPCATests(unittest.TestCase):
    def test_phase_grid_bit_order_and_controlled_global_phase(self):
        rho=np.diag([.25,.75])
        for initial, q in ((0,2),(1,6)):
            state=Statevector.from_instruction(build_circuit(rho,4,initial,'phase'))
            self.assertAlmostEqual(state.probabilities()[initial*16+q], 1., places=10)
        # Identity evolution's global phase must remain relative when controlled.
        state=Statevector.from_instruction(build_circuit(np.eye(2)/2,4,0,'phase'))
        self.assertAlmostEqual(state.probabilities()[4], 1., places=10)

    def test_measured_reconstruction_and_restore(self):
        data=fixture(); result=fit_quantum_pca(data,seed=42)
        self.assertEqual(result.status,'completed',result.reason)
        self.assertEqual(result.resources,{'circuit_executions':8,'shots':32768})
        self.assertEqual(result.diagnostics['peaks'],[26,102])
        axis=np.asarray(result.fit['axis']); v=np.ones(2)/np.sqrt(2)
        np.testing.assert_allclose(np.outer(axis,axis),np.outer(v,v),atol=.05)
        restored=QuantumPCAResult.from_dict(json.loads(json.dumps(result.to_dict(),allow_nan=False)))
        np.testing.assert_allclose(restored.transform(data).X,result.transform(data).X)
        self.assertEqual(result.transform(data).sample_ids,data.sample_ids)
        self.assertEqual(result.transform(data).feature_names,('PC1',))
        with self.assertRaises(ValueError): result.transform(FeatureData(data.sample_ids,('y','x'),data.X))
        self.assertEqual(fit_quantum_pca(data,seed=42).diagnostics['discovery_histogram'],result.diagnostics['discovery_histogram'])

    def test_rotated_unequal_components_against_classical_reference(self):
        theta=.29; v=np.array([np.cos(theta), np.sin(theta)]); w=np.array([-np.sin(theta), np.cos(theta)])
        a=np.array([4.,-1.]); data=FeatureData(('a','b','c','d'),('x','y'),np.array([a+2*v,a-2*v,a+w,a-w]))
        result=fit_quantum_pca(data,seed=7)
        self.assertEqual(result.status,'completed',result.reason)
        axis=np.asarray(result.fit['axis']); np.testing.assert_allclose(np.outer(axis,axis),np.outer(v,v),atol=.07)
        self.assertEqual(result.transform(data).X.shape,(4,1))
        record=representation_run_record(result,run_id='test',dataset={'id':'synthetic'},code={'commit':None,'dirty':None,'reason':'test'})
        self.assertIsNone(record['outputs']['solver']); self.assertIsNone(record['validity']['valid'])
        self.assertEqual(json.loads(json.dumps(record,allow_nan=False))['resources']['total']['shots'],32768)

    def test_failures_and_no_fallback(self):
        iso=FeatureData(('a','b','c','d'),('x','y'),np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]))
        failure=fit_quantum_pca(iso,seed=1)
        self.assertEqual(failure.status,'failed');self.assertEqual(failure.resources['shots'],8192)
        with self.assertRaises(ValueError): failure.transform(iso)
        zero=FeatureData(('a','b'),('x','y'),np.ones((2,2)))
        z=fit_quantum_pca(zero);self.assertEqual(z.status,'failed');self.assertEqual(z.resources['shots'],0)
        rank1=FeatureData(('a','b','c'),('x','y'),np.array([[1.,1.],[0.,0.],[-1.,-1.]]))
        self.assertEqual(fit_quantum_pca(rank1).status,'failed')  # wrapped phase explicitly unresolved
        near=FeatureData(('a','b','c','d'),('x','y'),np.array([[1.,0.],[-1.,0.],[0.,.999],[0.,-.999]]))
        self.assertEqual(fit_quantum_pca(near).status,'failed')
        with self.assertRaises(ValueError): fit_quantum_pca(fixture(),m=3)
        with self.assertRaises(ValueError): fit_quantum_pca(fixture(),shots_per_setting=8193)
        short=fit_quantum_pca(fixture(),shots_per_setting=100,min_accepted=300)
        self.assertEqual(short.status,'failed');self.assertEqual(short.resources['shots'],100)
        invalid=FeatureData(('a','b'),('x','y'),np.array([[np.nan,1.],[2.,3.]]))
        with self.assertRaises(ValueError): fit_quantum_pca(invalid)
        record=fit_quantum_pca(fixture()).to_dict();record['fit']['axis']=['x','y']
        with self.assertRaises(ValueError): QuantumPCAResult.from_dict(record)

    def test_partial_failure_preserves_consumed_shots(self):
        import quantum_clustering.quantum_pca as qp
        original=qp.build_circuit; calls=0
        def broken(*args):
            nonlocal calls
            calls+=1
            if calls==2: raise RuntimeError('synthetic failure')
            return original(*args)
        with patch.object(qp,'build_circuit',side_effect=broken): result=fit_quantum_pca(fixture())
        self.assertEqual(result.status,'failed');self.assertEqual(result.resources,{'circuit_executions':1,'shots':4096})
        self.assertIsNone(result.fit['axis'])
        self.assertEqual(sum(map(sum,result.diagnostics['partial_joint_histograms']['phase'])),4096)


if __name__=='__main__': unittest.main()
