"""Persistent, local-only inference worker. One UTF-8 JSON object per line."""

import base64
import contextlib
import json
import os
from pathlib import Path
import sys
import traceback

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_VERBOSE"] = "False"
os.environ["YOLO_CONFIG_DIR"] = str(root / "artifacts")
os.environ["OMP_NUM_THREADS"] = "3"


def serve(out):
    import cv2 as cv
    import numpy as np
    from cuemaster_vision.photo_v3 import PhotoModels, rectified_jpeg

    cv.setNumThreads(2)
    # The API verifies all three checksums before starting this process.
    engine = PhotoModels(Path(sys.argv[1]), detector=sys.argv[2])
    for line in sys.stdin:
        try:
            req = json.loads(line)
            binary = base64.b64decode(req["image"].split(",", 1)[1], validate=True)
            image = cv.imdecode(np.frombuffer(binary, np.uint8), cv.IMREAD_COLOR)
            if image is None:
                raise ValueError("图片解码失败")
            corners = req.get("corners")
            points = [[p["x"], p["y"]] for p in corners] if corners else None
            response = engine.predict(image, points, req.get("rotation"))
            if response["corners"]:
                quad = [[p["x"], p["y"]] for p in response["corners"]]
                try:
                    jpeg = rectified_jpeg(image, quad, response["rotation"])
                    response["rectifiedImage"] = (
                        "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
                    )
                except (cv.error, ValueError):
                    response["warnings"].append("实拍底图生成失败，可继续调整球位。")
        except ValueError:
            response = {"invalid": "无法解析照片或角点，请按顺时针顺序重新标定。"}
        except Exception:
            traceback.print_exc()
            response = {"failed": True}
        print(json.dumps(response, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        serve(output)
