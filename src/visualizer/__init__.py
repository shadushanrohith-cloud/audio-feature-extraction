import importlib
import pkgutil

from . import styles as _styles_pkg
from .styles.base import Style

# import every file in styles/ so the classes get registered
for _m in pkgutil.iter_modules(_styles_pkg.__path__):
    importlib.import_module(f"{_styles_pkg.__name__}.{_m.name}")


def get_styles():
    """{style_name: StyleClass} for every style found in styles/"""
    return {cls.name: cls for cls in Style.__subclasses__()}