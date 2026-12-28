import unittest
import numpy as np
from fastapi.testclient import TestClient
from app import app, A, simulate, models
client=TestClient(app)
class Tests(unittest.TestCase):
    def test_offset(self):
        for j in [1,10,100]:
            d=client.get(f'/demo/{j}').json()
            np.testing.assert_allclose(np.add(d['positions']['Strongest'],d['offset']),d['positions']['Relative'])
    def test_no_label(self):
        d=client.post('/predict',json={'dbm':[-80,-90,-100,-103]}).json()
        self.assertNotIn('actual',d)
        self.assertEqual(d['serving'],'A')
    def test_input(self):
        self.assertEqual(client.post('/predict',json={'dbm':[1]}).status_code,422)
        self.assertEqual(client.get('/demo/101').status_code,422)
    def test_split(self):
        s,p,f=simulate(A)
        self.assertEqual(len(set(map(tuple,np.c_[p//880,f]))),25)
        np.testing.assert_allclose(models[0]['mu'],s[f!=0].mean(0))
    def test_noise(self):
        a,b=[client.get('/demo/1?noise='+n).json() for n in ['0','10']]
        self.assertEqual(a['actual'],b['actual'])
        self.assertNotEqual(a['dbm'],b['dbm'])
