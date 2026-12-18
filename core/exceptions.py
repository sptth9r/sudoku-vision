"""携带面向用户失败原因的领域异常。"""


class SudokuVisionError(RuntimeError):
    """预期管线失败的异常基类。"""


class ImageReadError(SudokuVisionError):
    """输入图像无法安全解码时抛出。"""


class ImageWriteError(SudokuVisionError):
    """中间图像无法编码或保存时抛出。"""


class BoardNotFoundError(SudokuVisionError):
    """没有候选棋盘通过几何验证时抛出。"""


class GridNotFoundError(SudokuVisionError):
    """无法得到可靠的 10×10 边界几何结构时抛出。"""


class RecognitionError(SudokuVisionError):
    """配置的识别器或其模板不可用时抛出。"""

