"""Fast offline checks. Run with python -B -m unittest -v test_interfaces."""
import unittest
import numpy as np
from couplings import kerr_couplings as k
from couplings import pair_basis as p
from couplings import product_test as nr

class Tables(unittest.TestCase):
    def test_spherical_normalization_and_orders(self):
        self.assertAlmostEqual(k.coupling("z",.692085).value,.398327+.089992j,places=5)
        self.assertAlmostEqual(k.coupling("R66_220x440",.6864).value,.532797-.0051272j)
        self.assertLess(abs(k.coupling("Z66_000",0).value-(.0403443-.0065340j)),1e-7)
        self.assertEqual(k.coupling("Z76_000",0).value,0j)

    def test_bounds_and_errors(self):
        for ch in k.channels():
            nodes=k.spins(ch)
            for x in (nodes[0]-1e-8,nodes[-1]+1e-8,float("nan")):
                with self.assertRaises(ValueError):
                    k.coupling(ch,x)
            if len(nodes)>1:
                a,b=nodes[:2]
                v=k.coupling(ch,(a+b)/2)
                self.assertAlmostEqual(v.value,(k.coupling(ch,a).value+k.coupling(ch,b).value)/2)
                self.assertIn("interpolated",v.status)
            for x in nodes:
                e=k.coupling(ch,x).absolute_error
                self.assertTrue(e is None or e>=0)

class Pair(unittest.TestCase):
    def test_split_and_switched_response(self):
        t=np.arange(0.,40.,.25)
        _,w=p.frequencies(.7)
        delta=p.detuning(.7)
        self.assertAlmostEqual(abs(delta)/-w.imag,.047452,places=5)
        B,C=.4-.2j,.18+.03j
        b,k0=p.dress(B,C,delta)
        np.testing.assert_allclose(p.split(b,k0,delta),[B,C])
        u,v=p.regular_basis(t,w,delta)
        np.testing.assert_allclose(b*u+k0*v,B*u+C*np.exp(-1j*(w+delta)*t),atol=2e-15)
        for d in (0,1.e-19-1.e-20j):
            u,v=p.regular_basis(t,w,d)
            np.testing.assert_allclose(v,t*u,rtol=2e-15)
        with self.assertRaises(ValueError):p.split(b,k0,0)
        with self.assertRaises(ValueError):p.detuning(1.1)
        _,wt=p.frequencies(.99995)
        self.assertAlmostEqual(abs(p.detuning(.99995))/-wt.imag,6.14876e-6,places=10)

class Product(unittest.TestCase):
    def test_injected_complex_product(self):
        truth,r=nr.synthetic_example()
        self.assertEqual(r.samples.size,21)
        self.assertEqual(r.overtone_depths,(3,4,5))
        np.testing.assert_allclose(r.samples,truth,atol=2e-8,rtol=0)
        np.testing.assert_allclose(r.coefficient,truth,atol=1e-9)
        np.testing.assert_allclose(r.modulus_68,abs(truth),atol=2e-8)
        np.testing.assert_allclose(r.phase_68_deg,np.angle(truth,deg=True),atol=2e-5)

    def test_invalid_inputs(self):
        for t,mass,spin in [(np.arange(50),1.,.6864),(np.arange(95),-1.,.6864),(np.arange(95),1.,.2)]:
            with self.assertRaises(ValueError):nr.product_test(t,{},mass,spin)
if __name__=="__main__":
    unittest.main()
