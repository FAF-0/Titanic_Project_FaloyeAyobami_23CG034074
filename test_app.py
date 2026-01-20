import unittest
import sys
import os

# Add parent dir to path to import app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import app

class BasicTests(unittest.TestCase):

    def setUp(self):
        app.testing = True
        self.app = app.test_client()

    def test_home_page(self):
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Titanic Survival Prediction', response.data)

    def test_prediction(self):
        # Test Case: 1st class, Female, 29, 0, 50.0 (Likely to survive)
        data = {
            'pclass': 1,
            'sex': 'female',
            'age': 29,
            'sibsp': 0,
            'fare': 50.0
        }
        response = self.app.post('/predict', data=data)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Prediction:', response.data)

if __name__ == "__main__":
    unittest.main()
