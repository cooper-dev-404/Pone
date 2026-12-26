"""独立进程运行本地 IS-Net。编辑器进程不需要导入 ONNX Runtime。"""
from pathlib import Path
import sys


def predict(weights: Path, source: Path, output: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(weights), options, providers=['CPUExecutionProvider'])
    with Image.open(source) as original:
        image = original.convert('RGB')
    rgb = np.asarray(image.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    tensor = (rgb / 255.0 - 0.5).transpose(2, 0, 1)[None]
    mask = session.run(['output_image'], {'input_image': tensor})[0][0, 0]
    if not np.isfinite(mask).all() or mask.max() - mask.min() < 0.1:
        raise ValueError('未获得有效前景概率。')
    alpha = Image.fromarray(np.rint(mask.clip(0, 1) * 255).astype(np.uint8))
    image.putalpha(alpha.resize(image.size, Image.Resampling.LANCZOS))
    image.save(output)


if __name__ == '__main__':
    predict(*(Path(arg) for arg in sys.argv[1:]))
