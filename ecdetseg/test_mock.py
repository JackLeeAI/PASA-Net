import sys
from unittest.mock import MagicMock
import importlib.metadata

importlib.metadata.version = lambda x: '0.15.2'

class MockModule(MagicMock):
    @classmethod
    def __getattr__(cls, name):
        return MagicMock()

class MockImporter:
    def find_spec(self, fullname, path, target=None):
        if any(fullname.startswith(x) for x in ['torch', 'torchvision', 'PIL', 'pycocotools', 'scipy']):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        mod = MockModule(spec.name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        pass

sys.meta_path.insert(0, MockImporter())

from engine.core.yaml_config import YAMLConfig

cfg = YAMLConfig('configs/ecdet/ecdet_osdafsd_3_shot.yml')

try:
    cfg.build_dataloader('train_dataloader')
    print("SUCCESS")
except Exception as e:
    import traceback
    traceback.print_exc()
