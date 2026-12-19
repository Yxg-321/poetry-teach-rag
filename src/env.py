"""极简 .env 加载器（纯标准库，不引入 python-dotenv）。

用法：
    from src.env import load_env
    load_env()                      # 默认读取项目根目录下的 .env

规则：
- 每行 `KEY=VALUE`；`#` 开头为注释；允许 `export KEY=VALUE`；
- 值可用单/双引号包裹，双引号内支持 \\n \\t \\r \\\\ \\" 转义；
- 非引号值的行尾 ` # 注释` 会被去掉；
- 已存在的环境变量默认不覆盖（shell 里显式设置的优先于 .env）；
- 文件不存在时静默跳过，不影响离线抽取模式运行；
- 可用环境变量 POETRY_ENV_FILE 指定其他路径。
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_path():
    return os.environ.get("POETRY_ENV_FILE") or os.path.join(ROOT, ".env")


def parse_env_file(path):
    """解析 .env 文件，返回 dict（不写入环境变量）。"""
    values = {}
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not key or not key.replace("_", "a").isalnum():
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                quote = value[0]
                value = value[1:-1]
                if quote == '"':
                    value = (
                        value.replace("\\n", "\n")
                        .replace("\\t", "\t")
                        .replace("\\r", "\r")
                        .replace('\\"', '"')
                        .replace("\\\\", "\\")
                    )
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            values[key] = value
    return values


def load_env(path=None, override=False):
    """加载 .env 到 os.environ；返回实际写入的键名列表。"""
    path = path or default_path()
    if not os.path.exists(path):
        return []
    loaded = []
    for key, value in parse_env_file(path).items():
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
