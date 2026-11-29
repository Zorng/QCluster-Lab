import copy
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np

from quantum_clustering.data import FeatureData
try:
    from quantum_clustering.pca_comparison import compare_axes, compare_pca, summarize
    from quantum_clustering.pca import fit_pca
    from quantum_clustering.quantum_pca import fit_quantum_pca
except ImportError:
    compare_pca = None


def sample():
    theta=.29; v=np.array([np.cos(theta),np.sin(theta)]); w=np.array([-v[1],v[0]]);a=np.array([3.,-2.])
    return FeatureData(('a','b','c','d'),('x','y'),np.array([a+2*v,a-2*v,a+w,a-w]))


@unittest.skipIf(compare_pca is None, 'install quantum extra')
class ComparisonTests(unittest.TestCase):
    def test_smoke_and_sign_invariance(self):
        raw=sample(); result=compare_pca(raw,scaling='range',seeds=[42])
        self.assertEqual(result['summary']['successes'],1)
        self.assertEqual(result['rows'][0]['shots'],32768)
        self.assertEqual(result['rows'][0]['scores']['sample_ids'],list(raw.sample_ids))
        from quantum_clustering.preprocessing import fit_scaler
        scaled=fit_scaler(raw,'range').transform(raw); c=fit_pca(scaled,1); q=fit_quantum_pca(scaled,seed=42)
        first=compare_axes(scaled,c,q); opposite=copy.deepcopy(q); opposite.fit['axis']=[-x for x in opposite.fit['axis']]
        second=compare_axes(scaled,c,opposite)
        for key in ('projector_distance','principal_angle_radians','pair_distance_mean_absolute_error','quantum_captured_variance_ratio'):
            self.assertAlmostEqual(first[key],second[key])
        self.assertLessEqual(first['quantum_captured_variance_ratio'], first['classical_optimal_variance_ratio']+1e-12)

    def test_analytic_metrics_and_failure_accounting(self):
        d=FeatureData(('a','b','c','d'),('x','y'),np.array([[2.,0.],[-2.,0.],[0.,1.],[0.,-1.]]))
        c=fit_pca(d,1); q=fit_quantum_pca(d,seed=42)
        self.assertEqual(q.status, 'completed')
        angle=np.pi/6; measured=copy.deepcopy(q); measured.fit['axis']=[np.cos(angle),np.sin(angle)]
        measured.fit['eigenvalue_estimates']=[8/3+.1, 2/3]
        metric=compare_axes(d,c,measured)
        self.assertAlmostEqual(metric['principal_angle_radians'],angle)
        self.assertAlmostEqual(metric['projector_distance'],np.sqrt(2)*np.sin(angle))
        self.assertAlmostEqual(metric['quantum_captured_variance_ratio'],.8*np.cos(angle)**2+.2*np.sin(angle)**2)
        self.assertAlmostEqual(metric['eigenvalue_absolute_error'],.1)
        pc=c.transform(d).X[:,0]; pq=measured.transform(d).X[:,0]
        expected=np.mean([abs(abs(pc[i]-pc[j])-abs(pq[i]-pq[j])) for i in range(4) for j in range(i+1,4)])
        self.assertAlmostEqual(metric['pair_distance_mean_absolute_error'],expected)
        bad=replace(q,status='failed',reason='synthetic failure',fit={**q.fit,'axis':None},resources={'shots':100,'circuit_executions':2})
        with patch('quantum_clustering.pca_comparison.fit_quantum_pca',return_value=bad):
            outcome=compare_pca(d,scaling='range',seeds=[1,2])
        self.assertEqual(outcome['summary']['failures'],2)
        self.assertEqual([row['shots'] for row in outcome['rows']],[100,100])
        self.assertTrue(all(row['scores'] is None for row in outcome['rows']))
        self.assertIsNone(outcome['summary']['metrics']['projector_distance']['mean'])
        with self.assertRaises(ValueError): compare_axes(d,fit_pca(d,2),q)

    def test_alignment_failure_and_summary(self):
        d=sample(); c=fit_pca(d,1); q=fit_quantum_pca(d)
        with self.assertRaises(ValueError): compare_axes(FeatureData(('b','a','c','d'),d.feature_names,d.X),c,q)
        with self.assertRaises(ValueError): compare_axes(FeatureData(d.sample_ids,('y','x'),d.X),c,q)
        s=summarize([{'status':'failed'},{'status':'unresolved'}])
        self.assertEqual((s['successes'],s['failures'],s['unresolved']),(0,1,1))
        self.assertIsNone(s['metrics']['projector_distance']['mean'])

    def test_degenerate_boundary_suppresses_axis_metrics(self):
        d=FeatureData(('a','b','c','d'),('x','y'),np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]))
        with self.assertWarns(UserWarning): c=fit_pca(d,1)
        q=fit_quantum_pca(sample()); q.fit['fit_sample_ids']=list(d.sample_ids)
        result=compare_axes(d,c,q)
        self.assertEqual(result['status'],'unresolved');self.assertNotIn('projector_distance',result)


if __name__=='__main__': unittest.main()
