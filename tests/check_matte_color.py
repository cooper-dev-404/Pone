"""在本地抠图虚拟环境内运行，不需要 ONNX 权重。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.matte_color import generate, refine_alpha  # noqa: E402


class ColorRefinement(unittest.TestCase):
    def setUp(self):
        self.rgb = np.empty((160, 200, 3), dtype=np.uint8)
        self.rgb[:, :100] = [200, 135, 75]
        self.rgb[:, 100:] = [95, 130, 200]
        self.image = Image.fromarray(self.rgb)
        self.mask = np.zeros((160, 200), dtype=np.uint8)
        self.mask[:, :100] = 255
        self.mask[60:100, 60:140] = 100
        self.mask[10:40, 99:101] = 100

    def test_restore_and_suppress_with_identical_initial_alpha(self):
        result = np.asarray(refine_alpha(self.image, Image.fromarray(self.mask)))
        self.assertGreaterEqual(result[80, 80], 192)
        self.assertLessEqual(result[80, 120], 40)
        self.assertTrue(np.array_equal(result[24], self.mask[24]))
        self.assertTrue(np.array_equal(result >= 32, self.mask >= 32))
        fixed = (self.mask < 32) | (self.mask >= 224)
        self.assertTrue(np.array_equal(result[fixed], self.mask[fixed]))

    def test_no_color_evidence_or_missing_seeds(self):
        mask = Image.fromarray(self.mask)
        self.assertIsNone(refine_alpha(Image.new('RGB', mask.size, 'black'), mask))
        for alpha in (100, 255, 0):
            self.assertIsNone(refine_alpha(self.image, Image.new('L', mask.size, alpha)))

    def test_new_file_preserves_colors_and_skips_existing_transparency(self):
        with TemporaryDirectory() as folder:
            source, base, output = [Path(folder) / f'{name}.png' for name in ('source', 'base', 'output')]
            candidate = Image.new('RGBA', self.image.size, 'black')
            candidate.putalpha(Image.fromarray(self.mask))
            candidate.save(base)
            candidate.save(source)
            generate(source, base, output)
            self.assertFalse(output.exists())
            Image.new('RGB', (20, 30)).save(source)
            generate(source, base, output)
            self.assertFalse(output.exists())
            self.image.save(source)
            before = (source.read_bytes(), base.read_bytes())
            generate(source, base, output)
            with Image.open(output) as result:
                self.assertTrue(np.array_equal(np.asarray(result.convert('RGB')), self.rgb))
                self.assertGreaterEqual(result.getpixel((80, 80))[3], 192)
            self.assertEqual(before, (source.read_bytes(), base.read_bytes()))


if __name__ == '__main__':
    unittest.main()
