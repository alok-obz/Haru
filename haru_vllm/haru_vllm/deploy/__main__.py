"""Print the path of a bundled deploy config: ``python -m haru_vllm.deploy [haru | haru_122b | haru_122b_nvfp4]``."""

import sys
from importlib import resources

print(resources.files("haru_vllm") / "deploy" / f"{sys.argv[1] if len(sys.argv) > 1 else 'haru'}.yaml")
