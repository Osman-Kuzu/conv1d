import unittest
import conv1d as m

class T(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(m.conv1d([1.0, 2.0, 3.0], [1.0, 1.0]), [3.0, 5.0])

    def test_too_wide(self):
        with self.assertRaises(ValueError):
            m.conv1d([1.0], [1.0, 1.0])


    def test_stride(self):
        self.assertEqual(m.conv1d([1.0, 2.0, 3.0, 4.0], [1.0, 1.0], stride=2), [3.0, 7.0])

if __name__ == "__main__":
    unittest.main()
