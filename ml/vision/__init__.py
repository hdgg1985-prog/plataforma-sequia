"""Rama OPCIONAL de visión: explicabilidad de modelos de imagen (Grad-CAM++, atención real, máscaras).

Requiere PyTorch (``requirements-vision.txt``). La aplicación tabular funciona sin esta rama. Los mapas
sólo se calculan para modelos diferenciables registrados y firmados por el servidor; los modelos
tabulares (LR, SVM, RF, XGBoost, LightGBM, stacking) NO admiten Grad-CAM++ ni mapas de atención.
"""


def torch_available() -> tuple[bool, str]:
    try:
        import torch
        return True, torch.__version__
    except Exception as e:  # noqa: BLE001
        return False, f"PyTorch no instalado ({type(e).__name__})"
